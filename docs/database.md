# Database

PostgreSQL 13 holds everything the loop records. Source of truth:
[`scripts/db/schema.sql`](../scripts/db/schema.sql). Postgres runs it automatically when the
database volume is first created, and the API re-applies it on every start, so every statement is
idempotent (`CREATE ... IF NOT EXISTS`, `CREATE OR REPLACE VIEW`).

| | |
|---|---|
| Compose service / container | `postgres-mlops` / `mlops-postgres` |
| Database | `mlops` (`MLOPS_DB_NAME`) |
| Port | `5432` inside the Docker network, `5433` on the host |
| Credentials | `POSTGRES_USER` / `POSTGRES_PASSWORD` from `.env` (applied only when the volume is created) |

A second instance (`postgres`, container `airflow-postgres`) holds Airflow's own metadata.

```text
From a container:  postgresql://<POSTGRES_USER>:<POSTGRES_PASSWORD>@postgres-mlops:5432/mlops
From the host:     postgresql://<POSTGRES_USER>:<POSTGRES_PASSWORD>@localhost:5433/mlops
```

## Tables

### `predictions`

Every request the API served, with the full feature vector, so any model can be replayed on it.

| Column | Type | Notes |
|---|---|---|
| `prediction_id` | TEXT PK | `pred_<YYYYmmdd>_<HHMMSS>_<µs>`, returned to the caller |
| `timestamp` | TIMESTAMPTZ | When it was served |
| `model_version` | TEXT | Version that answered (monitoring analyses one version at a time) |
| `prediction` | INT (0/1) | At that model's decision threshold |
| `probability` | FLOAT (0–1) | Probability of default |
| `application_date` | TIMESTAMPTZ | Business date; drives the DAG's temporal train/eval split (= request time here) |
| `features` | JSONB | The 10 input features |
| `request_id` | TEXT | `X-Request-ID` of the call |

### `labels`

Ground truth, one row per prediction (`prediction_id` PK, FK with `ON DELETE CASCADE`):
`true_label` (0/1), `label_timestamp`, `label_source` (`manual`, `simulation`, ...),
`days_delayed`. Upserts are idempotent.

### `monitoring_metrics`

One row per monitoring run that had enough data: `timestamp`, `lookback_hours`,
`num_predictions`, proxy metrics (`positive_rate`, `probability_mean`, `probability_std`,
`entropy`), drift results (`dataset_drift_detected`, `feature_drift_ratio`,
`num_drifted_features`), `drift_summary_ref` (path of the JSON summary) and
**`retraining_triggered`** (BOOLEAN): whether this run started the retraining DAG. The trigger's
debounce looks for the last `true` here.

### `retraining_decisions`

Every decision, including the ones that did nothing.

| Column | Notes |
|---|---|
| `id` | UUID PK |
| `timestamp` | Unique |
| `trigger_reason` | `scheduled`, `manual` or `drift_alert` |
| `action` | `train`, `skip` (both from the data check or an aborted training), `promote`, `reject` (from the gate) |
| `failed_gate`, `reason` | Why (see [evaluation_gates.md](evaluation_gates.md)) |
| `shadow_model_version`, `production_model_version` | The candidate and the model it was compared with |
| `auc_improvement_pct` | Gate 5, the promotion metric |
| `brier_change`, `f1_improvement_pct` | Gate 6; F1 is informational |
| `labeled_samples`, `coverage_pct` | Label data at decision time |
| `feature_drift_ratio`, `num_drifted_features`, `dataset_drift_detected`, `drifted_features` | Drift context |
| `drift_summary_ref` | Drift summary that triggered the run (drift alerts) |

### `model_versions`

Model lineage mirrored from the MLflow registry: `model_name` + `version` (PK), `stage`,
`trained_at`, `promoted_at`, `archived_at`, `trigger_reason`, `training_run_id`, `f1_score`,
`brier_score`, **`roc_auc`**, `num_samples` (rows behind the metrics), `decision_id` (FK to the
`retraining_decisions` row that promoted or rejected it). A partial unique index
(`one_production_model`) makes the database refuse two Production rows for one model.

## Views

| View | Gives |
|---|---|
| `v_labeled_predictions` | `predictions` ⨝ `labels`: the training/evaluation data |
| `v_recent_monitoring` | Last 100 monitoring runs |
| `v_decision_history` | All decisions, newest first |
| `v_model_timeline` | Model versions with their `roc_auc` and the decision that produced them (`action`, `drift_at_training`) |

## Queries

Run them in pgAdmin (http://localhost:5050, server `postgres-mlops`, port `5432`) or with psql in
the container (Git Bash):

```bash
docker exec mlops-postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT action, count(*) FROM retraining_decisions GROUP BY action"'
```

```sql
-- Decisions, newest first
SELECT timestamp, trigger_reason, action, failed_gate, shadow_model_version, production_model_version
FROM v_decision_history LIMIT 10;

-- Model lineage
SELECT version, stage, action, roc_auc, trained_at, promoted_at FROM v_model_timeline;

-- Monitoring runs that triggered retraining
SELECT timestamp, num_predictions, feature_drift_ratio, num_drifted_features
FROM monitoring_metrics WHERE retraining_triggered ORDER BY timestamp DESC LIMIT 10;

-- Recent drift signal
SELECT timestamp, num_predictions, feature_drift_ratio, dataset_drift_detected
FROM monitoring_metrics ORDER BY timestamp DESC LIMIT 10;

-- Label coverage
SELECT COUNT(l.prediction_id)::float / NULLIF(COUNT(p.prediction_id), 0) AS coverage
FROM predictions p LEFT JOIN labels l USING (prediction_id);

-- Share flagged and actual default rate per serving model (labelled rows)
SELECT model_version, AVG(prediction)::numeric(5,3) AS flagged, AVG(true_label)::numeric(5,3) AS defaulted, COUNT(*) AS n
FROM v_labeled_predictions GROUP BY model_version ORDER BY model_version;

-- One feature out of the JSONB column
SELECT prediction_id, (features->>'MonthlyIncome')::float AS monthly_income
FROM predictions ORDER BY timestamp DESC LIMIT 5;
```

## Backup

```bash
docker exec mlops-postgres sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' > mlops_backup.sql
```

`predictions` grows fastest (one JSONB row per request). `docker compose down -v` deletes the
volume and with it all of the above.
