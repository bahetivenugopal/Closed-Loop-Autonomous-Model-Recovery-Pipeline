"""
End-to-end scenario: watch the self-healing loop detect drift, retrain, gate, promote and
settle. One command; every step explains what happens and which page to open.

Run inside the API container, from the project folder on the host:

    docker compose exec api python scripts/scenarios/run_scenario.py
        interactive: waits for Enter after steps 1-5 (use PowerShell or another real terminal)
    docker compose exec -T api python scripts/scenarios/run_scenario.py --no-pause
        non-interactive: runs straight through

Options:
    --scenario downturn|covariate|population  kind of drift (default downturn: severe
                           economic downturn, traffic generator phase 3)
    --baseline-samples N   clean requests in step 1 (default 400)
    --drift-samples N      drifted requests in step 2 (default 3000: enough labelled rows in
                           the evaluation window for the gate's sample and default minimums)
    --coverage PCT         share of requests that receive a ground-truth label (default 50)
    --seed N               reproducible traffic (default 42, the tested demo seed)
    --no-pause             do not wait for Enter between steps
    --timeout-minutes N    stop waiting for the retraining run after N minutes (default 10)

Steps:
    0 Preflight   API ready, MLflow, Airflow API and DAG, Production model, no active run
    1 Baseline    clean traffic -> monitoring: no drift
    2 Drift       drifted traffic -> monitoring: drift detected -> retraining triggered
    3 Retraining  the Airflow DAG run, task by task
    4 Decision    the evaluation gate, gate by gate; the API switches to the new model
    5 Settled     more drifted traffic -> monitoring against the new model's baseline
    6 Summary     before/after table, decisions, report files, links, audit totals

While it runs, the background monitoring loop is paused (monitoring/.scenario_lock) so
it cannot react to half-sent traffic; the scenario runs the monitoring job itself.

Exit codes: 0 completed (promoted or rejected), 1 error or timeout, 2 the system is not
in a state where the scenario can run (preflight), 3 drift did not trigger retraining.
"""

import argparse
import json
import logging
import random
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
for extra_path in (ROOT, ROOT / "scripts", Path(__file__).resolve().parent):
    if str(extra_path) not in sys.path:
        sys.path.append(str(extra_path))

# The scenario prints its own story; keep library logs and deprecation warnings quiet.
# (basicConfig must run before the project modules, which configure INFO logging.)
logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
warnings.filterwarnings("ignore")

import requests  # noqa: E402

from src.config import settings  # noqa: E402
from src.orchestration import retraining_trigger as airflow  # noqa: E402

API_URL = "http://localhost:8000"
SCENARIOS = ("downturn", "covariate", "population")
EXIT_OK, EXIT_ERROR, EXIT_PREFLIGHT, EXIT_NOT_TRIGGERED = 0, 1, 2, 3
POLL_SECONDS = 5

# Links as seen from the host machine
LINKS = {
    "api_docs": "http://localhost:8000/docs",
    "mlflow_models": "http://localhost:5000/#/models/credit-risk-model",
    "airflow_grid": "http://localhost:8081/dags/retraining_pipeline/grid",
    "pgadmin": "http://localhost:5050",
}

# --scenario covariate: feature shifts (kind, feature, amount, story); printed as defined
COVARIATE_SHIFTS: List[Tuple[str, str, float, str]] = [
    ("scale", "MonthlyIncome", 1.5, "economic boom: incomes rise"),
    ("shift", "age", 5, "population ageing"),
    ("scale", "RevolvingUtilizationOfUnsecuredLines", 5.3, "much heavier use of credit lines"),
    ("shift", "NumberOfOpenCreditLinesAndLoans", 10, "easier access to credit"),
    ("scale", "DebtRatio", 2.5, "higher debt burden"),
]
# --scenario population: share of defaulters in the traffic (dataset: ~7%)
POPULATION_DEFAULT_RATE = 0.20

DAG_TASKS = {
    "check_retraining_needed": "enough labelled data? records the trigger",
    "train_shadow_model": "trains a candidate ('shadow') model on recent labelled traffic",
    "evaluate_models_replay": "replays Production and shadow on the same evaluation rows",
    "run_evaluation_gate": "7 gates decide: promote or reject",
    "promote_shadow_model": "shadow becomes Production, new drift baseline written",
    "reject_shadow_model": "shadow archived, Production unchanged",
    "skip_retraining": "nothing to train on",
}
DONE_STATES = {"success", "skipped", "failed", "upstream_failed", "removed"}

GATE_ROWS = [
    ("sufficient_samples", "Sufficient samples"),
    ("sufficient_positives", "Sufficient defaults (positives)"),
    ("minimum_coverage", "Label coverage"),
    ("promotion_cooldown", "Promotion cooldown"),
    ("metric_improvement", "ROC-AUC improvement"),
    ("calibration_maintained", "Calibration (Brier score)"),
    ("no_segment_regression", "No age-band regression"),
]


# ============================================================
# Pure helpers (unit-tested)
# ============================================================


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end self-healing scenario (run inside the API container)."
    )
    parser.add_argument("--scenario", choices=SCENARIOS, default="downturn")
    parser.add_argument("--baseline-samples", type=int, default=400)
    parser.add_argument("--drift-samples", type=int, default=3000)
    parser.add_argument("--coverage", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pause", action="store_true")
    parser.add_argument("--timeout-minutes", type=float, default=10.0)
    args = parser.parse_args(argv)
    if args.baseline_samples < 1 or args.drift_samples < 1:
        parser.error("sample counts must be positive")
    if not 0 < args.coverage <= 100:
        parser.error("--coverage must be in (0, 100]")
    if args.timeout_minutes <= 0:
        parser.error("--timeout-minutes must be positive")
    return args


def host_path(path: Optional[str]) -> str:
    """Container path (/app/...) as a path relative to the project folder on the host."""
    if not path:
        return "-"
    relative = path[len("/app/") :] if path.startswith("/app/") else path
    return relative.replace("/", "\\")


def explain_no_trigger(trigger: Dict[str, Any]) -> List[str]:
    """Plain-language reason why drift did not trigger retraining, with what to do."""
    reason = str(trigger.get("reason", ""))
    if reason.startswith(airflow.REASON_DISABLED):
        return [
            "Automatic retraining is switched off (DRIFT_AUTO_RETRAIN=false).",
            "Set DRIFT_AUTO_RETRAIN=true in .env, run 'docker compose up -d', then run again.",
        ]
    if reason.startswith(airflow.REASON_BELOW_THRESHOLD):
        return [
            f"Too few features drifted: {reason}.",
            "Use more drift traffic (--drift-samples) or a stronger --scenario (downturn).",
        ]
    if reason.startswith(airflow.REASON_DEBOUNCED):
        return [
            f"Retraining was already triggered recently: {reason}.",
            "Wait until DRIFT_TRIGGER_DEBOUNCE_MINUTES has passed, or reset to a fresh state "
            "(GETTING_STARTED.md, 'Stop, restart, reset').",
        ]
    if reason.startswith(airflow.REASON_ACTIVE_RUN):
        return [
            f"A retraining run is already in progress: {reason}.",
            f"Let it finish ({LINKS['airflow_grid']}), then run the scenario again.",
        ]
    if reason.startswith(airflow.REASON_ERROR):
        return [
            f"The Airflow API call failed: {reason}.",
            "Check that airflow-webserver is healthy ('docker compose ps') and that "
            "AIRFLOW_USERNAME/AIRFLOW_PASSWORD in .env match the Airflow login.",
        ]
    return [f"Retraining was not triggered: {reason or 'unknown reason'}."]


def _fmt(value: Optional[float], digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def format_gate_table(evaluation: Dict[str, Any]) -> List[str]:
    """
    Gate-by-gate lines from a gate decision (ModelPromoter's audit record
    "evaluation_decision": gate_results, metrics, production_metrics, comparison).
    """
    results = evaluation.get("gate_results") or {}
    prod = evaluation.get("production_metrics") or {}
    shadow = evaluation.get("metrics") or {}
    prod_auc = (prod.get("primary_metrics") or {}).get("roc_auc")
    shadow_auc = (shadow.get("primary_metrics") or {}).get("roc_auc")
    prod_brier = (prod.get("calibration_metrics") or {}).get("brier_score")
    shadow_brier = (shadow.get("calibration_metrics") or {}).get("brier_score")

    lines = [f"  {'#':<2} {'Gate':<32} {'Result':<12} {'Value':<34} Required"]
    for number, (key, label) in enumerate(GATE_ROWS, start=1):
        gate = results.get(key)
        if gate is None:
            lines.append(f"  {number:<2} {label:<32} {'not reached':<12}")
            continue
        status = "PASS" if gate.get("passed") else "FAIL"
        value, required = "", ""
        if key == "sufficient_samples":
            value = f"{gate.get('num_samples')} evaluation rows"
            required = f">= {gate.get('min_required')}"
        elif key == "sufficient_positives":
            value = f"{gate.get('positives')} defaults"
            required = f">= {gate.get('min_required')}"
        elif key == "minimum_coverage":
            value = f"{gate.get('coverage_pct', 0):.1f} % labelled"
            required = f">= {gate.get('min_required_pct')} %"
        elif key == "promotion_cooldown":
            message = str(gate.get("message", ""))
            value = (
                "disabled"
                if message.startswith("Cooldown disabled")
                else message.replace("Cooldown satisfied: ", "").replace("Cooldown active: ", "")
            )[:34]
            required = f"{gate.get('cooldown_days', '?')} days between promotions"
        elif key == "metric_improvement":
            value = (
                f"{_fmt(prod_auc)} -> {_fmt(shadow_auc)} "
                f"({gate.get('roc_auc_improvement_pct', 0):+.1f} %)"
            )
            required = f">= +{gate.get('threshold')} %"
        elif key == "calibration_maintained":
            value = (
                f"{_fmt(prod_brier)} -> {_fmt(shadow_brier)} ({gate.get('brier_change', 0):+.4f})"
            )
            required = f"change <= +{gate.get('threshold')}"
        elif key == "no_segment_regression":
            issues = gate.get("issues") or []
            bands = len((shadow.get("segment_performance") or {}).get("age", {}))
            value = f"{len(issues)} issue(s), {bands} band(s) judged"
            required = f"drop <= {gate.get('max_regression_pct', 5.0)} %"
        lines.append(f"  {number:<2} {label:<32} {status:<12} {value:<34} {required}")
    return lines


def drift_lines(result: Dict[str, Any]) -> List[str]:
    """Key numbers of a monitoring run."""
    if result.get("status") == "insufficient_data":
        return [
            f"Not enough predictions to analyse: {result.get('num_predictions')}/"
            f"{result.get('min_required')} served by v{result.get('production_model_version')}."
        ]
    drift = result.get("drift_metrics") or {}
    drifted = drift.get("drifted_features") or []
    lines = [
        f"Compared {result.get('num_predictions')} predictions of Production "
        f"v{result.get('production_model_version')} with reference '{result.get('reference_version')}'.",
        f"Drifted features: {drift.get('num_drifted_features', 0)}/10 "
        f"(share {drift.get('feature_drift_ratio', 0):.2f}; retraining trigger at "
        f">= {settings.DRIFT_TRIGGER_THRESHOLD:.2f})",
        f"Dataset drift (half or more of the features): "
        f"{'YES' if drift.get('dataset_drift_detected') else 'no'}",
    ]
    if drifted:
        lines.append("  " + ", ".join(drifted))
    return lines


# ============================================================
# Output
# ============================================================


def say(text: str = "") -> None:
    print(text, flush=True)


def banner(step: int, title: str, explanation: List[str]) -> None:
    say()
    say("=" * 78)
    say(f" STEP {step}  {title}")
    say("=" * 78)
    for line in explanation:
        say(f"  {line}")
    say()


def look_here(*targets: str) -> None:
    for target in targets:
        say(f"  Look here: {target}")


def pause(args: argparse.Namespace) -> None:
    if args.no_pause:
        return
    try:
        input("\n  >> Open the link(s) above, then press Enter to continue... ")
    except EOFError:  # no terminal attached (e.g. 'exec -T'): continue without pausing
        args.no_pause = True


class ScenarioStop(Exception):
    """Ends the scenario early with an exit code (the message was already printed)."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


# ============================================================
# Building blocks
# ============================================================


def api_get(path: str, timeout: float = 10) -> requests.Response:
    return requests.get(f"{API_URL}{path}", timeout=timeout)


def production_model_info() -> Dict[str, Any]:
    """Production version from the registry with its ROC-AUC, threshold and origin."""
    import mlflow

    from src.analytics.decision_threshold import get_decision_threshold

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    versions = client.get_latest_versions(settings.MODEL_NAME, stages=["Production"])
    if not versions:
        return {}
    version = versions[0]
    run = client.get_run(version.run_id)
    metrics = run.data.metrics
    return {
        "version": str(version.version),
        "run_id": version.run_id,
        "roc_auc": metrics.get("test_roc_auc", metrics.get("diagnostic_roc_auc")),
        "threshold": get_decision_threshold(version.run_id, client),
        "initial": run.data.params.get("model_type") != "shadow",
    }


def keep_paused(args: argparse.Namespace) -> None:
    """(Re)write the pause lock, so a long pause at a prompt cannot let it expire."""
    from src.orchestration.monitoring_pause import pause_background_monitoring

    pause_background_monitoring(int(args.timeout_minutes) + 20)


def send_scenario_traffic(kind: str, num: int, coverage: float, seed: int) -> Dict[str, Any]:
    """
    Send labelled traffic: "clean", or one of SCENARIOS. Returns num_sent, num_labels,
    positive_rate (share the model flagged) and model_versions.
    """
    from generate_fake_predictions import generate

    say(f"  Sending {num} requests (roughly {max(1, round(num * 0.04))} s)...")

    if kind in ("clean", "downturn"):
        summary = generate(
            num_samples=num,
            coverage=coverage,
            drift_phase=0 if kind == "clean" else 3,
            delay=0,
            seed=seed,
        )
        return summary

    from generate_fake_predictions import load_dataset

    from src.simulation.data_simulator import DataSimulator
    from src.simulation.drift_injector import DriftInjector
    from src.storage.label_store import get_label_store

    data = load_dataset().sample(n=num, random_state=seed)
    injector = DriftInjector(random_seed=seed)
    if kind == "covariate":
        for shift, feature, amount, story in COVARIATE_SHIFTS:
            if shift == "scale":
                data = injector.inject_covariate_shift_scaling(data, feature, amount, story)
            else:
                data = injector.inject_covariate_shift_location(data, feature, amount, story)
    else:
        data = injector.inject_population_shift(
            data,
            target_column="SeriousDlqin2yrs",
            new_positive_ratio=POPULATION_DEFAULT_RATE,
            reason="recession: more borrowers default",
        )

    stats = DataSimulator(api_url=f"{API_URL}/predict", delay_seconds=0).simulate_traffic(
        data, log_progress_every=10**9
    )
    pairs = stats["labelled_predictions"]
    chosen = random.Random(seed).sample(pairs, int(len(pairs) * coverage / 100))
    store = get_label_store()
    for prediction_id, true_label in chosen:
        store.store_label(
            prediction_id=prediction_id, true_label=true_label, label_source=f"scenario_{kind}"
        )
    return {
        "num_sent": stats["successful_predictions"],
        "num_failed": stats["failed_predictions"],
        "num_labels": len(chosen),
        "seed": seed,
        "positive_rate": stats["positive_rate"],
        "model_versions": stats["model_versions"],
    }


def traffic_line(summary: Dict[str, Any]) -> str:
    return (
        f"Sent {summary['num_sent']} requests ({summary.get('num_failed', 0)} failed), "
        f"stored {summary['num_labels']} labels; served by v{', v'.join(summary['model_versions'])}, "
        f"which flagged {summary['positive_rate']:.1%} as likely defaults."
    )


def monitor() -> Dict[str, Any]:
    from src.monitoring.monitoring_job import run_monitoring_job

    return run_monitoring_job(24, html_reports="always")


def decisions_since(start: datetime) -> List[Dict[str, Any]]:
    from src.storage.repositories import RetrainingDecisionsRepository

    rows = RetrainingDecisionsRepository().get_history(limit=50)
    return sorted((r for r in rows if r["timestamp"] >= start), key=lambda r: r["timestamp"])


def audit_record(start: datetime, shadow_version) -> Optional[Dict[str, Any]]:
    """ModelPromoter's JSON audit record of this run's promote/reject decision."""
    folder = Path("/app/monitoring/retraining/decisions")
    candidates = sorted(folder.glob("decision_*.json"), key=lambda p: p.stat().st_mtime)
    for path in reversed(candidates):
        if datetime.fromtimestamp(path.stat().st_mtime) < start:
            break
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(record.get("shadow_version")) == str(shadow_version):
            record["_path"] = str(path)
            return record
    return None


# ============================================================
# Steps
# ============================================================


def step0_preflight(args: argparse.Namespace) -> Dict[str, Any]:
    banner(
        0,
        "Preflight",
        [
            "Checks that every part of the loop is up: the prediction API, the MLflow model",
            "registry, Airflow (which runs the retraining) and the current Production model.",
        ],
    )
    problems: List[str] = []
    warnings_: List[str] = []

    try:
        ready = api_get("/ready")
        if ready.status_code != 200:
            problems.append(f"API not ready: {ready.text[:120]}")
        else:
            say("  [ok] Prediction API ready (model loaded, PostgreSQL reachable)")
    except Exception as e:
        problems.append(f"API not reachable at {API_URL}: {e}")

    production: Dict[str, Any] = {}
    try:
        production = production_model_info()
        if not production:
            problems.append("No model in Production: train the initial model first.")
        else:
            say(
                f"  [ok] MLflow: Production model v{production['version']} "
                f"(ROC-AUC {_fmt(production['roc_auc'])}, decision threshold "
                f"{production['threshold']:.2f})"
            )
            if not production["initial"]:
                warnings_.append(
                    f"Production v{production['version']} is already a retrained model. The "
                    "story works best from the initial model: a model adapted to drift may be "
                    "rejected, and clean traffic can look 'drifted' to it. For a clean demo, "
                    "reset first (GETTING_STARTED.md, 'Stop, restart, reset')."
                )
    except Exception as e:
        problems.append(f"MLflow not reachable at {settings.MLFLOW_TRACKING_URI}: {e}")

    try:
        dag = airflow.get_dag()
        if dag.get("is_paused"):
            problems.append(
                "The retraining DAG is paused; unpause it: "
                "docker exec airflow-scheduler airflow dags unpause retraining_pipeline"
            )
        active = airflow.list_active_runs()
        if active:
            problems.append(
                "A retraining run is already active ("
                + ", ".join(str(r.get("dag_run_id")) for r in active)
                + f"); wait for it to finish: {LINKS['airflow_grid']}"
            )
        if not dag.get("is_paused") and not active:
            say("  [ok] Airflow API reachable; DAG retraining_pipeline unpaused, no active run")
    except Exception as e:
        problems.append(
            f"Airflow API not usable at {settings.AIRFLOW_API_URL} ({e}). Is airflow-webserver "
            "healthy, and do AIRFLOW_USERNAME/AIRFLOW_PASSWORD in .env match the login?"
        )

    if not settings.DRIFT_AUTO_RETRAIN:
        warnings_.append("DRIFT_AUTO_RETRAIN=false: step 2 will detect drift but not retrain.")

    try:
        from src.storage.repositories import (
            MonitoringMetricsRepository,
            RetrainingDecisionsRepository,
        )

        if MonitoringMetricsRepository().triggered_within(settings.DRIFT_TRIGGER_DEBOUNCE_MINUTES):
            warnings_.append(
                f"Retraining was triggered within the last {settings.DRIFT_TRIGGER_DEBOUNCE_MINUTES} "
                "min, so step 2's trigger will be debounced. Wait, or reset to a fresh state."
            )
        cooldown = settings.PROMOTION_COOLDOWN_DAYS
        last = RetrainingDecisionsRepository().get_last_promotion_time()
        if cooldown > 0 and last is not None:
            days = (datetime.now() - last).days
            if days < cooldown:
                warnings_.append(
                    f"Promotion cooldown active (last promotion {days} day(s) ago, cooldown "
                    f"{cooldown} days): the gate will reject. Set PROMOTION_COOLDOWN_DAYS=0 in "
                    ".env and run 'docker compose up -d' for repeated demos."
                )
    except Exception as e:
        problems.append(f"MLOps database not usable: {e}")

    for warning in warnings_:
        say(f"  [!] {warning}")
    if problems:
        say()
        for problem in problems:
            say(f"  [X] {problem}")
        say("\n  Preflight failed; nothing was sent. Fix the items above and run again.")
        raise ScenarioStop(EXIT_PREFLIGHT)
    return production


def step1_baseline(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    keep_paused(args)
    banner(
        1,
        "Baseline: normal traffic",
        [
            f"Sends {args.baseline_samples} ordinary loan applications to the API. Each one is",
            "scored and logged; ground-truth outcomes ('labels') are stored for "
            f"{args.coverage:.0f}% of them.",
            "The monitoring job then compares recent traffic with the data the Production",
            "model was trained on (its reference baseline). Expected: no drift.",
        ],
    )
    summary = send_scenario_traffic("clean", args.baseline_samples, args.coverage, args.seed)
    state["traffic"]["baseline"] = summary
    say(f"  {traffic_line(summary)}")
    result = monitor()
    state["monitoring"]["baseline"] = result
    for line in drift_lines(result):
        say(f"  {line}")

    trigger = result.get("retraining_trigger") or {}
    if trigger.get("triggered"):
        say(
            "\n  [X] Clean traffic already triggered retraining: the system is not in its "
            "initial state.\n      Reset to a fresh state (GETTING_STARTED.md) and run again."
        )
        raise ScenarioStop(EXIT_PREFLIGHT)
    say()
    look_here(
        f"drift report (open in a browser): {host_path(result.get('drift_report_ref'))}",
        f"API docs, try POST /predict: {LINKS['api_docs']}",
    )
    pause(args)


def step2_drift(args: argparse.Namespace, state: Dict[str, Any]) -> Dict[str, Any]:
    keep_paused(args)
    stories = {
        "downturn": [
            "Simulates a severe economic downturn: incomes collapse, debt and credit-line use",
            "jump and late payments pile up (traffic generator phase 3).",
        ],
        "covariate": ["Shifts the borrower population:"]
        + [
            f"  {feature} {'x' if kind == 'scale' else '+'}{amount} ({story})"
            for kind, feature, amount, story in COVARIATE_SHIFTS
        ],
        "population": [
            "Simulates a recession through the borrowers themselves: "
            f"{POPULATION_DEFAULT_RATE:.0%} of applicants",
            "will default instead of ~7%, so their profiles look riskier.",
        ],
    }
    banner(
        2,
        f"Drift: '{args.scenario}' scenario",
        stories[args.scenario]
        + [
            f"Sends {args.drift_samples} such applications (labels for {args.coverage:.0f}%), then "
            "runs monitoring.",
            "Expected: drift detected, and monitoring itself starts the retraining pipeline.",
        ],
    )
    summary = send_scenario_traffic(args.scenario, args.drift_samples, args.coverage, args.seed + 1)
    state["traffic"]["drift"] = summary
    say(f"  {traffic_line(summary)}")
    result = monitor()
    state["monitoring"]["drift"] = result
    for line in drift_lines(result):
        say(f"  {line}")

    trigger = result.get("retraining_trigger") or {}
    say()
    if not trigger.get("triggered"):
        for line in explain_no_trigger(trigger):
            say(f"  [!] {line}")
        if args.scenario == "population" and str(trigger.get("reason", "")).startswith(
            airflow.REASON_BELOW_THRESHOLD
        ):
            say(
                "  [!] A population shift changes WHO defaults more than what applicants look\n"
                "      like, so input-feature monitoring may not see it. Labels still reveal it:\n"
                "      the weekly scheduled run, or a manual trigger in Airflow, retrains on them."
            )
        say("\n  The scenario stops here: there is no retraining run to follow.")
        raise ScenarioStop(EXIT_NOT_TRIGGERED)

    say(f"  [ok] Retraining triggered automatically: Airflow DAG run {trigger['dag_run_id']}")
    say()
    look_here(f"drift report: {host_path(result.get('drift_report_ref'))}")
    pause(args)
    return trigger


def step3_retraining(args: argparse.Namespace, dag_run_id: str) -> Dict[str, Any]:
    banner(
        3,
        "Retraining pipeline (Airflow)",
        [
            "Airflow runs the retraining DAG: check the labelled data, train a candidate",
            "('shadow') model, replay both models on the same recent rows, run the gate.",
            "Task results appear as they finish (about 1-2 minutes).",
        ],
    )
    look_here(f"{LINKS['airflow_grid']} (login: AIRFLOW_USERNAME / AIRFLOW_PASSWORD in .env)")
    say()
    deadline = time.monotonic() + args.timeout_minutes * 60
    reported: set = set()
    while True:
        run = airflow.get_dag_run(dag_run_id)
        tasks = airflow.get_task_instances(dag_run_id)
        order = list(DAG_TASKS)
        for task in sorted(
            tasks, key=lambda t: order.index(t["task_id"]) if t.get("task_id") in order else 99
        ):
            task_id, task_state = task.get("task_id"), task.get("state")
            if task_state in DONE_STATES and task_id not in reported:
                reported.add(task_id)
                meaning = (
                    "(branch not taken)" if task_state == "skipped" else DAG_TASKS.get(task_id, "")
                )
                say(f"  {task_id:<26} {task_state:<10} {meaning}")
        if run.get("state") in ("success", "failed"):
            break
        if time.monotonic() > deadline:
            say(
                f"\n  [X] Timed out after {args.timeout_minutes:g} min; the run is still "
                f"'{run.get('state')}'. Follow it here: {LINKS['airflow_grid']}"
            )
            raise ScenarioStop(EXIT_ERROR)
        time.sleep(POLL_SECONDS)

    say()
    if run.get("state") == "failed":
        say(
            "  [X] The DAG run failed. Open the failed task's log in the Airflow grid "
            f"({LINKS['airflow_grid']})."
        )
        raise ScenarioStop(EXIT_ERROR)
    say(f"  [ok] DAG run {dag_run_id}: {run.get('state')}")
    pause(args)
    return run


def wait_for_api_version(version: str) -> Optional[Dict[str, Any]]:
    """Poll /model/info until the API serves `version` (refresh interval + margin)."""
    deadline = time.monotonic() + settings.MODEL_REFRESH_SECONDS + 15
    while time.monotonic() < deadline:
        try:
            info = api_get("/model/info").json()
            if str(info.get("model_version")) == str(version):
                return info
        except Exception:
            pass
        time.sleep(2)
    return None


def step4_decision(args: argparse.Namespace, state: Dict[str, Any]) -> Dict[str, Any]:
    banner(
        4,
        "Decision: the evaluation gate",
        [
            "The gate compares the shadow model with Production on the same recent rows.",
            "Every gate must pass; the first failure rejects (a rejection protects production).",
        ],
    )
    rows = decisions_since(state["start"])
    final = next((r for r in reversed(rows) if r["action"] in ("promote", "reject", "skip")), None)
    if final is None:
        say("  [X] No decision was recorded for this run (see the DAG logs in Airflow).")
        raise ScenarioStop(EXIT_ERROR)

    state["final_decision"] = final
    record = audit_record(state["start"], final["shadow_model_version"])
    state["audit"] = record
    evaluation = (record or {}).get("evaluation_decision") or {}

    if final["action"] == "skip":
        say(f"  Training was skipped: {final['reason']}")
        say("  Not enough labelled rows reached the evaluation window; try more --drift-samples.")
        return final

    if evaluation.get("gate_results"):
        for line in format_gate_table(evaluation):
            say(line)
    say()
    say(f"  Decision: {final['action'].upper()}  ({final['reason']})")
    say()

    if final["action"] == "promote":
        version = str(final["shadow_model_version"])
        say(
            f"  Waiting for the API to switch to v{version} (checks every {settings.MODEL_REFRESH_SECONDS} s)..."
        )
        info = wait_for_api_version(version)
        if info is None:
            say(f"  [X] The API did not switch to v{version} in time.")
            raise ScenarioStop(EXIT_ERROR)
        state["new_model"] = info
        say(
            f"  [ok] The API now serves v{info['model_version']} "
            f"(decision threshold {info.get('decision_threshold')}) - no restart needed."
        )
    else:
        say(
            f"  The gate rejected the shadow model (failed gate: {final['failed_gate']}). That is"
            " the gate\n  doing its job: Production stays unchanged. Step 5 is skipped."
        )
    say()
    look_here(f"model versions and stages: {LINKS['mlflow_models']}")
    if record:
        look_here(f"gate audit record: {host_path(record.get('_path'))}")
    pause(args)
    return final


def step5_settled(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    keep_paused(args)
    settle_samples = max(300, settings.MONITORING_MIN_SAMPLES + 100)
    new_version = state["new_model"]["model_version"]
    banner(
        5,
        "Settled: the loop closes",
        [
            f"Sends {settle_samples} more applications of the same drifted kind; the new model",
            f"v{new_version} scores them. Monitoring now compares them with v{new_version}'s own baseline",
            "(the recent traffic it was validated on). Expected: no drift, no new retraining.",
        ],
    )
    summary = send_scenario_traffic(args.scenario, settle_samples, args.coverage, args.seed + 2)
    state["traffic"]["settle"] = summary
    say(f"  {traffic_line(summary)}")
    result = monitor()
    state["monitoring"]["settle"] = result
    for line in drift_lines(result):
        say(f"  {line}")
    drift = result.get("drift_metrics") or {}
    settled = (
        result.get("status") == "success"
        and not drift.get("dataset_drift_detected")
        and drift.get("feature_drift_ratio", 1.0) < settings.DRIFT_TRIGGER_THRESHOLD
    )
    state["settled"] = settled
    say()
    if settled:
        say("  [ok] SETTLED: the new model's world matches today's traffic; no retraining needed.")
    else:
        trigger = result.get("retraining_trigger") or {}
        follow_up = (
            f"monitoring started another retraining run ({trigger.get('dag_run_id')})"
            if trigger.get("triggered")
            else f"retraining trigger: {trigger.get('reason')}"
        )
        say(f"  [!] Not settled: drift is still reported against the new baseline; {follow_up}.")
    say()
    look_here(f"drift report: {host_path(result.get('drift_report_ref'))}")
    pause(args)


def step6_summary(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    banner(6, "Summary", [f"Scenario '{args.scenario}', seed {args.seed}."])
    evaluation = (state.get("audit") or {}).get("evaluation_decision") or {}
    prod = evaluation.get("production_metrics") or {}
    shadow = evaluation.get("metrics") or {}
    before = state.get("production") or {}
    final = state.get("final_decision") or {}
    promoted = final.get("action") == "promote"
    after_label = (
        f"v{final.get('shadow_model_version')}" if final.get("shadow_model_version") else "-"
    )

    def metric(metrics: Dict[str, Any], group: str, name: str) -> str:
        return _fmt((metrics.get(group) or {}).get(name))

    drift_rate = state["traffic"].get("drift", {}).get("positive_rate")
    settle_rate = state["traffic"].get("settle", {}).get("positive_rate")
    rows = [
        ("", f"Before (v{before.get('version', '?')})", f"Candidate ({after_label})"),
        (
            "ROC-AUC on the evaluation rows",
            metric(prod, "primary_metrics", "roc_auc"),
            metric(shadow, "primary_metrics", "roc_auc"),
        ),
        (
            "Brier score (lower is better)",
            metric(prod, "calibration_metrics", "brier_score"),
            metric(shadow, "calibration_metrics", "brier_score"),
        ),
        (
            "Decision threshold",
            _fmt(prod.get("decision_threshold", before.get("threshold")), 2),
            _fmt(shadow.get("decision_threshold"), 2),
        ),
        (
            "Flagged as default (drift traffic)",
            "-" if drift_rate is None else f"{drift_rate:.1%}",
            "-" if settle_rate is None else f"{settle_rate:.1%} (step 5)",
        ),
    ]
    for label, left, right in rows:
        say(f"  {label:<36} {left:<18} {right}")
    say()
    outcome = "PROMOTED" if promoted else (final.get("action") or "?").upper()
    if promoted:
        outcome += ", settled" if state.get("settled") else ", NOT settled"
    say(f"  Outcome: {outcome}")
    say()
    say("  Decisions recorded during this run (retraining_decisions table):")
    for row in decisions_since(state["start"]):
        gate = f", failed gate {row['failed_gate']}" if row.get("failed_gate") else ""
        say(
            f"    {row['timestamp']:%H:%M:%S}  {row['action']:<8} trigger={row['trigger_reason']}{gate}"
        )
    say()
    say("  Drift reports written (open the .html files in a browser):")
    for step, result in state["monitoring"].items():
        say(f"    {step:<9} {host_path(result.get('drift_report_ref'))}")
    say()
    say("  Links:")
    for name, url in LINKS.items():
        say(f"    {name:<14} {url}")
    say(f"\n  Total time: {(time.monotonic() - state['t0']) / 60:.1f} min")
    say()

    import evaluation_audit

    logging.getLogger("evaluation_audit").setLevel(logging.INFO)
    if not logging.getLogger("evaluation_audit").handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("  %(message)s"))
        logging.getLogger("evaluation_audit").addHandler(handler)
        logging.getLogger("evaluation_audit").propagate = False
    evaluation_audit.main()


def run(args: argparse.Namespace) -> int:
    from src.orchestration.monitoring_pause import resume_background_monitoring

    state: Dict[str, Any] = {
        "start": datetime.now(),
        "t0": time.monotonic(),
        "traffic": {},
        "monitoring": {},
    }
    say("Self-healing MLOps pipeline - end-to-end scenario")
    say(
        f"(scenario '{args.scenario}', seed {args.seed}; {'no pauses' if args.no_pause else 'press Enter after each step'})"
    )

    try:
        state["production"] = step0_preflight(args)
        # Background monitoring must not react to half-sent traffic while the scenario runs
        # (each step renews the lock; see keep_paused)
        step1_baseline(args, state)
        trigger = step2_drift(args, state)
        step3_retraining(args, trigger["dag_run_id"])
        final = step4_decision(args, state)
        if final["action"] == "promote":
            step5_settled(args, state)
        step6_summary(args, state)
        return EXIT_OK
    except ScenarioStop as stop:
        return stop.code
    except KeyboardInterrupt:
        say("\n  Interrupted.")
        return EXIT_ERROR
    except Exception as e:
        logging.getLogger(__name__).exception("Scenario failed")
        say(f"\n  [X] Scenario failed: {e}")
        return EXIT_ERROR
    finally:
        resume_background_monitoring()


def main(argv: Optional[List[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
