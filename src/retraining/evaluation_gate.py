"""
Evaluation gate: decides whether a shadow model replaces the Production model.

Thresholds come from src/config.py (env vars, see the DAG's run_evaluation_gate).
The promotion cooldown is read from the retraining_decisions table (last 'promote').

PHILOSOPHY: Rejection = Success
"""

import pandas as pd
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def last_promotion_time_from_db() -> Optional[datetime]:
    """Default cooldown source: time of the last 'promote' decision in PostgreSQL."""
    from src.storage.repositories import RetrainingDecisionsRepository

    return RetrainingDecisionsRepository().get_last_promotion_time()


class EvaluationGate:
    """
    Multi-criteria evaluation gate.

    The promotion cooldown is enforced here and nowhere else: ModelPromoter trusts the
    gate's decision.

    Gates, in evaluation order (ALL must pass; the first failure rejects):
    1. Sufficient samples (absolute count of evaluation rows)
    2. Sufficient positives (defaults among the evaluation rows)
    3. Minimum label coverage (%)
    4. Promotion cooldown (days since the last promotion)
    5. Primary metric improvement (ROC-AUC, relative %)
    6. Calibration maintained (Brier score)
    7. No segment regression (ROC-AUC per age band)

    WHY ROC-AUC, NOT F1: with a ~7% default rate, F1 depends heavily on the decision
    threshold, while ROC-AUC is threshold-independent; Gate 6 (Brier) covers calibration.
    F1 is still computed and reported, for information only.

    """

    def __init__(
        self,
        min_auc_improvement_pct: float = 2.0,
        max_brier_degradation: float = 0.01,
        max_segment_regression_pct: float = 5.0,
        min_samples_for_decision: int = 200,
        min_positives: int = 20,
        min_coverage_pct: float = 30.0,
        promotion_cooldown_days: int = 7,
        last_promotion_time_provider: Optional[Callable[[], Optional[datetime]]] = None,
    ):
        """
        Initialize gate with thresholds.

        Args:
            min_auc_improvement_pct: Min ROC-AUC improvement (%, relative)
            max_brier_degradation: Max Brier increase
            max_segment_regression_pct: Max ROC-AUC drop in any segment (%, relative)
            min_samples_for_decision: Min absolute samples
            min_positives: Min positive labels (defaults) among the evaluation rows
            min_coverage_pct: Min % of predictions with labels
            promotion_cooldown_days: Min days between promotions (0 = no cooldown)
            last_promotion_time_provider: Returns the last promotion time (or None);
                defaults to the retraining_decisions table
        """
        self.min_auc_improvement_pct = min_auc_improvement_pct
        self.max_brier_degradation = max_brier_degradation
        self.max_segment_regression_pct = max_segment_regression_pct
        self.min_samples_for_decision = min_samples_for_decision
        self.min_positives = min_positives
        self.min_coverage_pct = min_coverage_pct
        self.promotion_cooldown_days = promotion_cooldown_days
        self.last_promotion_time_provider = (
            last_promotion_time_provider or last_promotion_time_from_db
        )

        logger.info("=" * 80)
        logger.info("Evaluation Gate Initialized")
        logger.info("=" * 80)
        logger.info(f"  Min samples: {min_samples_for_decision}")
        logger.info(f"  Min positives: {min_positives}")
        logger.info(f"  Min coverage: {min_coverage_pct}%")
        logger.info(f"  Promotion cooldown: {promotion_cooldown_days} days")
        logger.info(f"  Min ROC-AUC improvement: {min_auc_improvement_pct}%")
        logger.info(f"  Max Brier degradation: {max_brier_degradation}")
        logger.info(f"  Max segment regression: {max_segment_regression_pct}%")
        logger.info("=" * 80)

    def evaluate(
        self,
        production_metrics: Dict,
        shadow_metrics: Dict,
        comparison: Dict,
        coverage_stats: Dict = None,  # None fails closed while coverage gating is on
    ) -> Tuple[bool, Dict]:
        """
        Run all evaluation gates.

        Args:
            production_metrics: Production model metrics
            shadow_metrics: Shadow model metrics
            comparison: Comparison results
            coverage_stats: Label coverage statistics

        Returns:
            (should_promote, decision_details)
        """
        logger.info("\n" + "=" * 80)
        logger.info("RUNNING EVALUATION GATE")
        logger.info("=" * 80)

        decision: Dict[str, Any] = {
            "timestamp": pd.Timestamp.now().isoformat(),
            "gate_results": {},
            "final_decision": False,
            "reason": [],
        }

        # Fail closed: coverage gating is on but no coverage data was supplied
        if self.min_coverage_pct > 0 and coverage_stats is None:
            error_msg = (
                f"Coverage gating enabled (min={self.min_coverage_pct}%) "
                "but coverage_stats not provided. FAILING CLOSED."
            )
            logger.error(f"🚨 {error_msg}")
            decision["reason"].append(error_msg)
            decision["final_decision"] = False
            decision["gate_results"]["coverage_validation"] = {
                "passed": False,
                "error": "coverage_stats_missing",
            }
            decision["failed_gate"] = "coverage_stats_missing"
            return False, decision

        # Gate 1: Sufficient samples
        num_samples = shadow_metrics.get("num_samples", 0)
        gate1_pass = num_samples >= self.min_samples_for_decision

        decision["gate_results"]["sufficient_samples"] = {
            "passed": gate1_pass,
            "num_samples": num_samples,
            "min_required": self.min_samples_for_decision,
        }

        logger.info("\n[Gate 1] Sufficient Samples")
        logger.info(f"  Samples: {num_samples} (min: {self.min_samples_for_decision})")
        logger.info(f"  Result: {'✅ PASS' if gate1_pass else '❌ FAIL'}")

        if not gate1_pass:
            decision["reason"].append(
                f"Insufficient samples: {num_samples} < {self.min_samples_for_decision}"
            )
            decision["final_decision"] = False
            self._log_rejection(decision, "insufficient_samples")
            return False, decision

        # Gate 2: Sufficient positives (both models are replayed on the same rows, so the
        # shadow model's confusion matrix gives the number of defaults in the window)
        cm = shadow_metrics.get("confusion_matrix") or {}
        positives = int(cm.get("true_positives", 0)) + int(cm.get("false_negatives", 0))
        gate2_pass = positives >= self.min_positives

        decision["gate_results"]["sufficient_positives"] = {
            "passed": gate2_pass,
            "positives": positives,
            "min_required": self.min_positives,
        }

        logger.info("\n[Gate 2] Sufficient Positives")
        logger.info(f"  Positives: {positives} (min: {self.min_positives})")
        logger.info(f"  Result: {'✅ PASS' if gate2_pass else '❌ FAIL'}")

        if not gate2_pass:
            decision["reason"].append(
                f"Insufficient positives in evaluation window: {positives} < {self.min_positives}"
            )
            decision["final_decision"] = False
            self._log_rejection(decision, "insufficient_positives")
            return False, decision

        # Gate 3: Label coverage
        if coverage_stats:
            if "coverage_pct" in coverage_stats and coverage_stats["coverage_pct"] is not None:
                coverage_pct = float(coverage_stats["coverage_pct"])
            elif (
                "label_coverage_pct" in coverage_stats
                and coverage_stats["label_coverage_pct"] is not None
            ):
                coverage_pct = float(coverage_stats["label_coverage_pct"])
            elif "coverage_rate" in coverage_stats and coverage_stats["coverage_rate"] is not None:
                coverage_pct = float(coverage_stats["coverage_rate"]) * 100.0
            else:
                coverage_pct = 0.0

            gate3_pass = coverage_pct >= self.min_coverage_pct

            decision["gate_results"]["minimum_coverage"] = {
                "passed": gate3_pass,
                "coverage_pct": coverage_pct,
                "min_required_pct": self.min_coverage_pct,
            }

            logger.info("\n[Gate 3] Minimum Coverage")
            logger.info(f"  Coverage: {coverage_pct:.1f}% (min: {self.min_coverage_pct}%)")
            logger.info(f"  Result: {'✅ PASS' if gate3_pass else '❌ FAIL'}")

            if not gate3_pass:
                decision["reason"].append(
                    f"Insufficient label coverage: {coverage_pct:.1f}% < {self.min_coverage_pct}%"
                )
                decision["final_decision"] = False
                self._log_rejection(decision, "insufficient_coverage")
                return False, decision

        # Gate 4: Promotion cooldown
        gate4_pass, cooldown_msg = self._check_promotion_cooldown()

        decision["gate_results"]["promotion_cooldown"] = {
            "passed": gate4_pass,
            "message": cooldown_msg,
            "cooldown_days": self.promotion_cooldown_days,
        }

        logger.info("\n[Gate 4] Promotion Cooldown")
        logger.info(f"  {cooldown_msg}")
        logger.info(f"  Result: {'✅ PASS' if gate4_pass else '❌ FAIL'}")

        if not gate4_pass:
            decision["reason"].append(cooldown_msg)
            decision["final_decision"] = False
            self._log_rejection(decision, "promotion_cooldown")
            return False, decision

        # Gate 5: Primary metric improvement (ROC-AUC; F1 reported for information only)
        auc_improvement_pct = comparison.get("roc_auc_improvement_pct", 0)
        f1_improvement_pct = comparison.get("f1_improvement_pct")
        gate5_pass = auc_improvement_pct >= self.min_auc_improvement_pct

        decision["gate_results"]["metric_improvement"] = {
            "passed": gate5_pass,
            "metric": "roc_auc",
            "roc_auc_improvement_pct": auc_improvement_pct,
            "threshold": self.min_auc_improvement_pct,
            "f1_improvement_pct_informational": f1_improvement_pct,
        }

        logger.info("\n[Gate 5] Metric Improvement (ROC-AUC)")
        logger.info(
            f"  ROC-AUC improvement: {auc_improvement_pct:.2f}% "
            f"(min: {self.min_auc_improvement_pct}%)"
        )
        if f1_improvement_pct is not None:
            logger.info(f"  F1 improvement (informational): {f1_improvement_pct:.2f}%")
        logger.info(f"  Result: {'✅ PASS' if gate5_pass else '❌ FAIL'}")

        if not gate5_pass:
            decision["reason"].append(
                f"Insufficient ROC-AUC improvement: {auc_improvement_pct:.2f}% "
                f"< {self.min_auc_improvement_pct}%"
            )
            decision["final_decision"] = False
            self._log_rejection(decision, "insufficient_improvement")
            return False, decision

        # Gate 6: Calibration maintained
        brier_change = comparison.get("brier_change", float("inf"))
        gate6_pass = brier_change <= self.max_brier_degradation

        decision["gate_results"]["calibration_maintained"] = {
            "passed": gate6_pass,
            "brier_change": brier_change,
            "threshold": self.max_brier_degradation,
        }

        logger.info("\n[Gate 6] Calibration Maintained")
        logger.info(f"  Brier change: {brier_change:.4f} (max: {self.max_brier_degradation})")
        logger.info(f"  Result: {'✅ PASS' if gate6_pass else '❌ FAIL'}")

        if not gate6_pass:
            decision["reason"].append(
                f"Calibration degraded: Brier change {brier_change:.4f} > {self.max_brier_degradation}"
            )
            decision["final_decision"] = False
            self._log_rejection(decision, "calibration_degraded")
            return False, decision

        # Gate 7: No segment regression
        gate7_pass, segment_issues = self._check_segment_regression(
            production_metrics.get("segment_performance", {}),
            shadow_metrics.get("segment_performance", {}),
        )

        decision["gate_results"]["no_segment_regression"] = {
            "passed": gate7_pass,
            "issues": segment_issues,
            "max_regression_pct": self.max_segment_regression_pct,
        }

        logger.info("\n[Gate 7] No Segment Regression (ROC-AUC per segment)")
        logger.info(f"  Issues found: {len(segment_issues)}")
        logger.info(f"  Result: {'✅ PASS' if gate7_pass else '❌ FAIL'}")

        if not gate7_pass:
            decision["reason"].append(f"Segment regression: {segment_issues}")
            decision["final_decision"] = False
            self._log_rejection(decision, "segment_regression")
            return False, decision

        # All gates passed
        logger.info("\n" + "=" * 80)
        logger.info("🎉 ALL GATES PASSED")
        logger.info("=" * 80)

        decision["final_decision"] = True
        decision["reason"] = [
            f"All gates passed. ROC-AUC improved {auc_improvement_pct:.2f}%, "
            f"calibration maintained (Brier: {brier_change:+.4f}), "
            f"no segment regression."
        ]

        logger.info("  Decision: PROMOTE")
        logger.info(f"  Reason: {decision['reason'][0]}")

        return True, decision

    def _check_promotion_cooldown(self) -> Tuple[bool, str]:
        """
        Check if enough time passed since last promotion.

        Returns:
            (cooldown_ok, message)
        """
        if self.promotion_cooldown_days <= 0:
            return True, "Cooldown disabled (PROMOTION_COOLDOWN_DAYS=0)"

        try:
            last_promotion_time = self.last_promotion_time_provider()
        except Exception as e:
            # Fail closed: without the decision log we cannot prove the cooldown passed
            logger.error(f"Could not read the last promotion time: {e}")
            return False, f"Cooldown check failed: could not read the last promotion time ({e})"

        if last_promotion_time is None:
            return True, "No previous promotions found"

        last_promotion = pd.Timestamp(last_promotion_time)
        if last_promotion.tzinfo is not None:
            last_promotion = last_promotion.tz_convert(None)  # naive UTC, like the DB rows

        days_since = (pd.Timestamp.now() - last_promotion).days

        if days_since < self.promotion_cooldown_days:
            days_remaining = self.promotion_cooldown_days - days_since
            return False, (
                f"Cooldown active: last promotion {days_since} days ago, "
                f"need {days_remaining} more days"
            )

        return True, f"Cooldown satisfied: {days_since} days since last promotion"

    def _check_segment_regression(
        self, prod_segments: Dict, shadow_segments: Dict
    ) -> Tuple[bool, List[str]]:
        """
        Check per-segment ROC-AUC (relative drop larger than max_segment_regression_pct).

        A segment present for production but missing for the shadow model is logged as
        insufficient shadow data and does not block promotion.
        """
        if not prod_segments or not shadow_segments:
            return True, []

        issues = []
        missing_segments = []

        for feature, prod_feature_segments in prod_segments.items():
            shadow_feature_segments = shadow_segments.get(feature, {})

            for segment, prod_metrics in prod_feature_segments.items():
                shadow_metrics = shadow_feature_segments.get(segment, {})

                # Segment missing for the shadow model: logged, not blocking
                if not shadow_metrics:
                    missing_segments.append(f"{feature}={segment}")
                    logger.warning(
                        f"⚠️ Segment exists in production but not in shadow: "
                        f"{feature}={segment} (insufficient shadow data)"
                    )
                    continue

                # Check regression for segments that exist in both
                prod_auc = prod_metrics.get("roc_auc")
                shadow_auc = shadow_metrics.get("roc_auc")

                if prod_auc and shadow_auc is not None:
                    regression_pct = ((shadow_auc - prod_auc) / prod_auc) * 100

                    if regression_pct < -self.max_segment_regression_pct:
                        issues.append(
                            f"{feature}={segment}: ROC-AUC dropped {abs(regression_pct):.1f}% "
                            f"({prod_auc:.3f} -> {shadow_auc:.3f})"
                        )

        if missing_segments:
            logger.warning(
                f"⚠️ {len(missing_segments)} segment(s) missing in shadow: {missing_segments}"
            )

        return len(issues) == 0, issues

    def _log_rejection(self, decision: Dict, reason_code: str):
        """
        Record the failed gate and log the rejection.

        A rejection is not a failure: it is the gate keeping an inadequate model out of
        production.
        """
        # Recorded as retraining_decisions.failed_gate
        decision["failed_gate"] = reason_code

        logger.info("\n" + "=" * 80)
        logger.info("✅ REJECTION = SUCCESSFUL GATE OPERATION")
        logger.info("=" * 80)
        logger.info(f"  Reason code: {reason_code}")
        logger.info(f"  Details: {decision['reason']}")
        logger.info("  System prevented deployment of inadequate model.")
        logger.info("  This is EXPECTED and CORRECT behavior.")
        logger.info("=" * 80)
