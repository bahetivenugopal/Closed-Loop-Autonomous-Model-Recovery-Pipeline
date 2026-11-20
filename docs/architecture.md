# Architecture

A credit-risk model (scikit-learn random forest on Kaggle's "Give Me Some Credit", 10 numeric
features, ~7% defaults) wrapped in a closed loop that notices when incoming data changes,
retrains, decides whether the new model is really better, and switches to it without a restart.

## The loop

```mermaid
flowchart LR
    U[Loan applications] -->|POST /predict| API[FastAPI service<br/>Production model]
    API -->|prediction + features| PG[(PostgreSQL<br/>predictions, labels)]
    L[Ground-truth labels<br/>POST /labels] --> PG
    MON[Monitoring job<br/>every 5 min] -->|last 24 h, current version| PG
    MON -->|compare| REF[(Reference baseline<br/>of the Production version)]
    MON -->|drift share >= 30%| TRIG[Retraining trigger<br/>Airflow REST API]
    TRIG --> DAG[Airflow DAG<br/>retraining_pipeline]
    DAG -->|train + replay| GATE{Evaluation gate<br/>7 checks}
    GATE -->|pass| PROMO[Promote in MLflow<br/>+ write new baseline]
    GATE -->|fail| REJ[Reject: shadow archived]
    PROMO -->|registry check every 30 s| API
    PROMO --> REF
```

1. **Serve.** `src/api_mlflow.py` serves the MLflow model in stage `Production`. Each prediction is
   stored with its full feature vector (JSONB), the serving model version and a timestamp. The 0/1
   answer uses the model's own decision threshold (see [evaluation_gates.md](evaluation_gates.md)).
   The API looks for a new Production version at most every `MODEL_REFRESH_SECONDS` and reloads
   it in place.
2. **Monitor.** `src/orchestration/scheduler.py` runs `src/monitoring/monitoring_job.py` every
   `MONITORING_INTERVAL` seconds. It takes the last 24 hours of predictions **served by the current
   Production version** and compares them, feature by feature, with **that version's reference
   baseline** using Evidently. Results go to `monitoring_metrics` and to a JSON summary (plus an
   HTML report when drift is found) in `monitoring/reports/drift_reports/`.
3. **Trigger.** `src/orchestration/retraining_trigger.py` starts the Airflow DAG through its REST
   API when at least `DRIFT_TRIGGER_THRESHOLD` of the features drift, unless switched off
   (`DRIFT_AUTO_RETRAIN`), debounced (one trigger per `DRIFT_TRIGGER_DEBOUNCE_MINUTES`) or a run
   is already active. The run is recorded with `trigger_reason='drift_alert'`. The DAG also runs
   weekly (`scheduled`) and on demand (`manual`).
4. **Retrain.** The DAG `retraining_pipeline` checks there are enough labels, trains a *shadow*
   model on the oldest 70% of labelled traffic, and replays the Production and shadow models on the
   newest 30% (identical rows).
5. **Decide.** `EvaluationGate` applies seven checks; the first failure rejects. Every decision is
   stored in `retraining_decisions`.
6. **Promote and settle.** On a pass, `ModelPromoter` moves the shadow model to Production and
   writes its reference baseline to `monitoring/reference/model_v<N>/`. From then on monitoring
   compares new traffic with the data the new model was validated on, so drift stops being
   reported once the model is adapted: the loop settles instead of retraining again.

## Retraining DAG

```mermaid
flowchart TD
    A[check_retraining_needed<br/>>= 200 labels, >= 30% coverage] -->|no| S[skip_retraining]
    A -->|yes| B[train_shadow_model<br/>temporal 70/30 split]
    B -->|too few labelled eval rows| X[skip recorded<br/>remaining tasks skipped]
    B --> C[evaluate_models_replay<br/>both models, same rows]
    C --> D{run_evaluation_gate}
    D -->|all 7 pass| P[promote_shadow_model<br/>+ new baseline]
    D -->|any fails| R[reject_shadow_model]
```

* One run at a time (`max_active_runs=1`); later triggers queue.
* `check_retraining_needed` records `train` or `skip`; the gate records `promote` or `reject`.
  Each row stores the trigger reason, the Production and shadow versions, label coverage and the
  drift context. `model_versions` links each new version to its decision (`decision_id`).
* Failures that are about data (not enough labelled rows) end the run as `success` with the
  remaining tasks skipped; real errors fail the task (no retries: they would fail the same way).

## Why the baseline belongs to the model version

A drift check needs a reference: "different from what?" The initial model's reference is a frozen
sample of its training data (`monitoring/reference/reference_data.csv`, tracked, hash-verified in
CI). After a promotion that reference is wrong: the new model was built for the drifted data, and
comparing today's traffic with the old distribution would report drift forever and keep
retraining. So each promoted model gets its own baseline: the rows of its evaluation window, the
newest labelled traffic it was proven on. (Its training window is not used: it is the oldest 70% of
the data and, right after a drift, still holds pre-drift rows, so new traffic would keep looking
"drifted" against it.)

## Storage

| What | Where |
|---|---|
| Predictions (features as JSONB), labels, monitoring rows, retraining decisions, model lineage | PostgreSQL `mlops` database ([database.md](database.md)) |
| Model runs, metrics, versions, stages, artifacts (incl. each shadow's reference rows) | MLflow (`./mlflow`: SQLite registry + artifact files) |
| Reference baselines | `monitoring/reference/` (base) and `monitoring/reference/model_v<N>/` |
| Drift summaries and reports | `monitoring/reports/drift_reports/` (newest 50 kept) |
| Decision audit records (JSON, incl. every gate's numbers) | `monitoring/retraining/decisions/` |

## Design decisions

* **Predictions keep their features.** Storing the full feature vector makes it possible to replay
  past traffic against any model, which is how the gate compares models on identical rows.
* **Labels arrive later.** Ground truth is joined by `prediction_id` whenever it arrives; only
  labelled rows are used for training and evaluation.
* **Shadow first, then a gate.** A new model never serves traffic before it has beaten the current
  one on the same data. A rejection is a normal, successful outcome.
* **The trigger starts work; the gate decides.** Drift is a reason to look, not proof that a new
  model is better.
* **Configuration in one place.** Every threshold is an environment variable read by
  `src/config.py` (see the README's configuration table).

## Simulation and its limits

Traffic comes from `scripts/generate_fake_predictions.py` and the scenario script: rows of the
Kaggle dataset, sent through the real API, with drift injected into the features (phase 1–3 of the
generator, or the scenario's covariate/population shifts) and the row's own outcome stored as its
label for a share of requests.

**Limitation:** feature drift is injected on top of each row while the row keeps its original
outcome. The drift is therefore mostly noise with respect to the label, so a retrained model wins
partly by learning to rely less on the distorted features rather than by learning a new real
relationship. The loop (detect → retrain → gate → promote → settle) is demonstrated faithfully; the
size of the improvement is not evidence about real economic drift. The `population` scenario
changes the share of defaulters instead, which feature monitoring barely sees: in real systems
that is caught through labels (scheduled retraining), not drift detection.

## Deployment

Everything runs on one machine with Docker Compose (8 services, see
[TECHSTACK.md](TECHSTACK.md)). For more load, the first steps would be a PostgreSQL backend for
MLflow (SQLite is the concurrency limit), object storage for artifacts and a message queue for
prediction logging.
