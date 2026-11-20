# Evaluation Gate

The **evaluation gate** decides whether a freshly trained shadow model replaces the Production
model. It runs inside the retraining DAG (`run_evaluation_gate`) on the results of the replay
evaluation: both models scored the **same** evaluation rows (the newest 30% of labelled traffic).

All seven gates must pass. They run in order and the first failure rejects the shadow model.
**A rejection is a success:** the gate kept an inadequate model out of production.

Source: [`src/retraining/evaluation_gate.py`](../src/retraining/evaluation_gate.py); the replay
metrics come from [`src/analytics/model_evaluator.py`](../src/analytics/model_evaluator.py).

## The gates

| # | Gate | Passes when | Env var (default) | `failed_gate` |
|---|---|---|---|---|
| 1 | Sufficient samples | evaluation rows ≥ minimum | `GATE_MIN_SAMPLES` (200) | `insufficient_samples` |
| 2 | Sufficient positives | defaults among the evaluation rows ≥ minimum | `GATE_MIN_POSITIVES` (20) | `insufficient_positives` |
| 3 | Label coverage | labelled share of all predictions ≥ minimum | `MIN_LABEL_COVERAGE_PCT` (30) | `insufficient_coverage` |
| 4 | Promotion cooldown | days since the last promotion ≥ minimum | `PROMOTION_COOLDOWN_DAYS` (7; `0` = off) | `promotion_cooldown` |
| 5 | ROC-AUC improvement | (shadow − production) / production ≥ minimum | `GATE_MIN_AUC_IMPROVEMENT_PCT` (2.0 %) | `insufficient_improvement` |
| 6 | Calibration | shadow Brier − production Brier ≤ maximum | `GATE_MAX_BRIER_DEGRADATION` (0.01) | `calibration_degraded` |
| 7 | No segment regression | no age band loses more than the maximum ROC-AUC (relative) | `GATE_MAX_SEGMENT_REGRESSION_PCT` (5 %) | `segment_regression` |

Before gate 1 the gate also **fails closed** when coverage checking is on but no coverage data was
supplied (`coverage_stats_missing`). If the DAG itself throws while running the gate, the shadow
model is rejected with `gate_error`.

The thresholds are read from the environment by `src/config.py` and passed to the Airflow services
by `docker-compose.yml`. Change them in `.env`, then `docker compose up -d`.

### 1–2. Enough evidence

ROC-AUC computed on a few hundred rows with a handful of defaults is noise: with a ~7% default
rate, 200 rows hold about 14 defaults, and a 2% "gain" can then appear by chance. Gate 2 therefore
counts the actual defaults (true positives + false negatives of the replay, identical for both
models because they scored the same rows).

### 3. Label coverage

Labels arrive late and not for every prediction. Below 30% coverage the labelled rows are
considered too selective to trust. The DAG's own pre-check (`check_retraining_needed`) uses the
**same** value, so the DAG never trains a model that the gate must then reject for coverage.

### 4. Promotion cooldown

Prevents promotion churn and gives monitoring time to judge a freshly promoted model. The last
promotion time comes from the database (`retraining_decisions`, latest `action = 'promote'`). With
`PROMOTION_COOLDOWN_DAYS=0` the gate always passes; the project's local `.env` uses that so the demo
can be repeated. If the history cannot be read, the gate fails closed.

`EvaluationGate` is the only place the cooldown is enforced; `ModelPromoter` trusts its decision.

### 5. ROC-AUC improvement (the promotion metric)

```python
roc_auc_improvement_pct = (shadow_auc - production_auc) / production_auc * 100
```

ROC-AUC measures how well a model **ranks** borrowers by risk, independent of any cut-off (Gini =
2·AUC − 1 is the usual credit-scoring form). Parity is not enough; a real gain is required. F1 is
still computed and stored (`f1_improvement_pct`) for information only: with ~7% defaults it depends
heavily on the cut-off and is unstable.

### 6. Calibration

```python
brier_change = shadow_brier - production_brier   # lower Brier is better
```

A model can rank better but give worse probabilities. Because credit decisions use the probability,
calibration is checked separately. Reference: 0.05 excellent, 0.10 good, 0.25 ≈ random.

### 7. No segment regression (age bands)

The evaluation rows are split into age bands `<30`, `30-45`, `45-60`, `60+`, and ROC-AUC is
computed per band for both models. A band is only judged when it has **at least 30 rows and at
least 10 rows of each class**: with 3–5 defaults in a band, its ROC-AUC swings by ±0.1 on noise
alone, and the gate would reject good models at random. Bands below that are skipped and logged.
This stops a model from improving on average by getting worse for one group.

## Decision threshold (not a gate)

Every trained model stores the probability cut-off that maximises F1 on its own held-out rows
(MLflow run param `decision_threshold`; candidates 0.05–0.95, ties go to the lower value; 0.5 if a
model has none stored). The API answers `prediction = 1` when
`probability >= decision_threshold`, and the replay uses each model's own threshold for its 0/1
predictions. Without it, a 0.5 cut-off on a 7% default rate flags almost nobody. The gate's
decision does not depend on it: gates 5–7 use probabilities.

## First deployment

If no model is in Production there is nothing to compare against: the DAG promotes without the
gate. In this project the initial model is promoted by `src/train_model_mlflow.py` instead.

## What gets recorded

* **`retraining_decisions`** (PostgreSQL): one row per decision with `action`, `trigger_reason`,
  `failed_gate`, `reason`, `auc_improvement_pct`, `brier_change`, `labeled_samples`,
  `coverage_pct` and the shadow and Production versions. See [database.md](database.md).
* **`model_versions`**: the shadow version with its ROC-AUC, Brier, sample count, training time and
  the id of the decision (`decision_id`).
* **`monitoring/retraining/decisions/decision_<timestamp>.json`**: the full gate result (every
  gate's numbers, both models' replay metrics), written by `ModelPromoter`. The scenario script
  reads it to print the gate table.

```sql
SELECT timestamp, trigger_reason, action, failed_gate, auc_improvement_pct, brier_change, reason
FROM retraining_decisions
WHERE action IN ('promote', 'reject')
ORDER BY timestamp DESC
LIMIT 5;
```

## FAQ

| Question | Answer |
|---|---|
| Does drift alone promote a model? | No. Drift (≥ 30% of features) triggers a retraining run; only the gate can promote. |
| Why ROC-AUC, not F1? | Ranking quality does not depend on a cut-off; F1 on a 7% class is unstable. Gate 6 covers probabilities. |
| Why 30% coverage and 20 defaults? | Below that the evaluation set is too small or too selective to trust. |
| Why a cooldown? | Production stability; set `PROMOTION_COOLDOWN_DAYS=0` only for demos. |
| Can I make the gate stricter? | Yes: raise the env vars above (e.g. `GATE_MIN_AUC_IMPROVEMENT_PCT=5`). |
