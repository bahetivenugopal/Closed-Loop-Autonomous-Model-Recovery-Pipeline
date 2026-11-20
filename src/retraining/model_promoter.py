"""
Model promoter: applies the evaluation gate's decision in the MLflow registry.

Promotes a shadow model to Production (archiving the previous one) or archives a rejected
one, writes a promoted model's drift baseline, mirrors every change in the model_versions
table and keeps a JSON record of each decision. It does not check the promotion cooldown:
EvaluationGate enforces it before anything reaches this class.
"""

import mlflow
from mlflow.tracking import MlflowClient
from datetime import datetime
from typing import Dict, Optional
import logging
import json
from pathlib import Path
from src.config import settings
from src.storage.repositories import ModelVersionsRepository

logger = logging.getLogger(__name__)


class ModelPromoter:
    """
    Promote, reject or roll back model versions (MLflow registry + model_versions table).
    """

    def __init__(
        self,
        model_name: str = "credit-risk-model",
        mlflow_tracking_uri: str = None,
        decisions_path: str = "/app/monitoring/retraining/decisions",
        reference_root: str = "/app/monitoring/reference",
    ):
        self.model_name = model_name
        self.decisions_path = Path(decisions_path)
        self.decisions_path.mkdir(parents=True, exist_ok=True)
        self.reference_root = Path(reference_root)

        mlflow.set_tracking_uri(mlflow_tracking_uri or settings.MLFLOW_TRACKING_URI)
        self.client = MlflowClient()

    def _run_trained_at(self, run_id: str) -> Optional[str]:
        """Start time of the training run (ISO string), or None if MLflow cannot tell."""
        try:
            start_ms = self.client.get_run(run_id).info.start_time
            return datetime.fromtimestamp(start_ms / 1000).isoformat() if start_ms else None
        except Exception as e:
            logger.warning(f"Could not read the start time of run {run_id}: {e}")
            return None

    def write_reference_baseline(self, run_id: str, version) -> Optional[str]:
        """
        Write monitoring/reference/model_v{N}/ from the run's reference artifact.

        Same layout as scripts/bootstrap_reference.py (reference_data.csv +
        reference_metadata.json with an integrity hash), so the monitoring job verifies
        and uses it as soon as version N is in Production.

        Returns:
            The baseline directory
        """
        import shutil
        import tempfile

        import pandas as pd

        from scripts.bootstrap_reference import compute_reference_hash
        from src.retraining.shadow_trainer import REFERENCE_ARTIFACT_PATH

        target = self.reference_root / f"model_v{version}"
        with tempfile.TemporaryDirectory() as tmpdir:
            downloaded = self.client.download_artifacts(run_id, REFERENCE_ARTIFACT_PATH, tmpdir)
            reference = pd.read_csv(downloaded)

            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(downloaded, target / "reference_data.csv")

        # Hash what verify_reference_integrity will read back from the file
        reference = pd.read_csv(target / "reference_data.csv")
        metadata = {
            "created_at": datetime.now().isoformat(),
            "source": "shadow_evaluation_window",
            "num_samples": len(reference),
            "num_features": len(reference.columns),
            "reference_hash": compute_reference_hash(reference),
            "purpose": "frozen_baseline_for_drift_detection",
            "mutation_policy": "NEVER - reference is immutable",
            "features": reference.columns.tolist(),
            "model_version": int(version),
            "training_run_id": run_id,
        }
        with open(target / "reference_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"✅ Reference baseline for v{version}: {target} ({len(reference)} rows)")
        return str(target)

    def promote_to_production(
        self,
        shadow_run_id: str,
        evaluation_decision: Dict,
        promoted_by: str = "system",
        decision_id: Optional[str] = None,
    ) -> Dict:
        """
        Promote shadow model to production.

        Args:
            shadow_run_id: MLflow run of the shadow model
            evaluation_decision: Gate decision (its "metrics" are the shadow replay metrics)
            promoted_by: Actor recorded in the audit file
            decision_id: retraining_decisions row of the gate decision (model lineage)
        """
        try:
            # Get shadow version
            shadow_versions = self.client.search_model_versions(
                f"name='{self.model_name}' and run_id='{shadow_run_id}'"
            )

            if not shadow_versions:
                raise ValueError(f"No model version for run {shadow_run_id}")

            shadow_version = shadow_versions[0].version

            # Archive current production
            prod_versions = self.client.get_latest_versions(self.model_name, stages=["Production"])

            archived_version = None
            if prod_versions:
                old_prod = prod_versions[0]
                archived_version = old_prod.version

                self.client.transition_model_version_stage(
                    name=self.model_name,
                    version=archived_version,
                    stage="Archived",
                    archive_existing_versions=False,
                )

                logger.info(f"Archived production v{archived_version}")

            # Promote shadow
            self.client.transition_model_version_stage(
                name=self.model_name,
                version=shadow_version,
                stage="Production",
                archive_existing_versions=False,
            )

            logger.info("=" * 80)
            logger.info(f"✅ PROMOTED: Shadow v{shadow_version} → Production")
            logger.info("=" * 80)

            # Monitoring compares future traffic with this model's own baseline.
            # Non-critical: a failure is logged and the promotion stands.
            reference_dir = None
            try:
                reference_dir = self.write_reference_baseline(shadow_run_id, shadow_version)
            except Exception as e:
                logger.error(
                    f"Could not write the reference baseline for v{shadow_version} "
                    f"(monitoring keeps using the base reference): {e}"
                )

            # Record
            promotion_record = {
                "timestamp": datetime.now().isoformat(),
                "action": "promote",
                "shadow_run_id": shadow_run_id,
                "shadow_version": shadow_version,
                "previous_production_version": archived_version,
                "promoted_by": promoted_by,
                "reference_baseline": reference_dir,
                "evaluation_decision": evaluation_decision,
            }

            self._save_decision_record(promotion_record)

            # Mirror the promotion in the model_versions table
            try:
                model_repo = ModelVersionsRepository()
                # Only one Production row is allowed per model (one_production_model index)
                model_repo.archive_production_version(self.model_name)
                model_repo.insert_or_update(
                    model_name=self.model_name,
                    version=int(shadow_version),
                    stage="Production",
                    training_context={
                        "trained_at": self._run_trained_at(shadow_run_id),
                        "promoted_at": datetime.now().isoformat(),
                        "training_run_id": shadow_run_id,
                        "trigger_reason": (evaluation_decision.get("trigger_context") or {}).get(
                            "trigger_reason"
                        ),
                    },
                    metrics=evaluation_decision.get("metrics", {}),
                    decision_id=decision_id,
                )
                logger.info("✅ Model version written to database")
            except Exception as e:
                logger.warning(f"Failed to write model version to database (non-critical): {e}")

            return {
                "success": True,
                "new_production_version": shadow_version,
                "archived_version": archived_version,
                "record": promotion_record,
            }

        except Exception as e:
            logger.error(f"Promotion failed: {e}")

            failure_record = {
                "timestamp": datetime.now().isoformat(),
                "action": "promote_failed",
                "shadow_run_id": shadow_run_id,
                "error": str(e),
            }

            self._save_decision_record(failure_record)

            return {"success": False, "error": str(e)}

    def reject_shadow_model(
        self,
        shadow_run_id: str,
        evaluation_decision: Dict,
        rejected_by: str = "system",
        decision_id: Optional[str] = None,
    ) -> Dict:
        """
        Reject shadow model: archive its version and record the decision.

        A rejection is a successful outcome: the gate kept an inadequate model out of
        production.
        """
        try:
            shadow_versions = self.client.search_model_versions(
                f"name='{self.model_name}' and run_id='{shadow_run_id}'"
            )

            if shadow_versions:
                shadow_version = shadow_versions[0].version

                self.client.transition_model_version_stage(
                    name=self.model_name,
                    version=shadow_version,
                    stage="Archived",
                    archive_existing_versions=False,
                )

                logger.info("=" * 80)
                logger.info(f"✅ REJECTION SUCCESSFUL: v{shadow_version} archived")
                logger.info("  Gate correctly prevented inadequate deployment")
                logger.info("  This is EXPECTED and CORRECT system behavior")
                logger.info("=" * 80)

            rejection_record = {
                "timestamp": datetime.now().isoformat(),
                "action": "reject",
                "shadow_run_id": shadow_run_id,
                "shadow_version": shadow_versions[0].version if shadow_versions else None,
                "rejected_by": rejected_by,
                "evaluation_decision": evaluation_decision,
                "outcome": "successful_rejection",
            }

            self._save_decision_record(rejection_record)

            # Record the rejected version in the model_versions table
            if shadow_versions:
                try:
                    model_repo = ModelVersionsRepository()
                    eval_metrics = evaluation_decision.get("metrics", {})
                    trigger_context = evaluation_decision.get("trigger_context") or {}
                    trigger_reason = trigger_context.get("trigger_reason", "rejected")

                    model_repo.insert_or_update(
                        model_name=self.model_name,
                        version=int(shadow_versions[0].version),
                        stage="Archived",
                        training_context={
                            "trained_at": self._run_trained_at(shadow_run_id),
                            "archived_at": datetime.now().isoformat(),
                            "training_run_id": shadow_run_id,
                            "trigger_reason": trigger_reason,
                        },
                        metrics=eval_metrics,
                        decision_id=decision_id,
                    )
                    logger.info("✅ Rejected model version written to database")
                except Exception as e:
                    logger.warning(f"Failed to write rejected model version to database: {e}")

            return {"success": True, "action": "rejected", "record": rejection_record}

        except Exception as e:
            logger.error(f"Rejection handling failed: {e}")
            return {"success": False, "error": str(e)}

    def rollback_to_version(self, version: str) -> Dict:
        """Put an earlier version back into Production (the current one is archived)."""
        try:
            prod_versions = self.client.get_latest_versions(self.model_name, stages=["Production"])

            if prod_versions:
                self.client.transition_model_version_stage(
                    name=self.model_name, version=prod_versions[0].version, stage="Archived"
                )

            self.client.transition_model_version_stage(
                name=self.model_name, version=version, stage="Production"
            )

            logger.warning(f"⚠️ ROLLBACK: Restored v{version} to Production")

            # Keep the model_versions table in step with the registry
            try:
                model_repo = ModelVersionsRepository()
                model_repo.archive_production_version(self.model_name)
                model_repo.insert_or_update(
                    model_name=self.model_name,
                    version=int(version),
                    stage="Production",
                    training_context={"promoted_at": datetime.now().isoformat()},
                )
                logger.info("✅ Rollback written to database")
            except Exception as e:
                logger.warning(f"Failed to write rollback to database (non-critical): {e}")

            rollback_record = {
                "timestamp": datetime.now().isoformat(),
                "action": "rollback",
                "restored_version": version,
                "rolled_back_from": prod_versions[0].version if prod_versions else None,
            }

            self._save_decision_record(rollback_record)

            return {"success": True, "restored_version": version, "record": rollback_record}

        except Exception as e:
            logger.error(f"Rollback failed: {e}")
            return {"success": False, "error": str(e)}

    def _save_decision_record(self, record: Dict):
        """Save decision for audit trail."""
        timestamp = record.get("timestamp", datetime.now().isoformat())
        filename = f"decision_{timestamp.replace(':', '-').replace('.', '-')}.json"

        filepath = self.decisions_path / filename

        with open(filepath, "w") as f:
            json.dump(record, f, indent=2)

        logger.info(f"Decision recorded: {filepath}")
