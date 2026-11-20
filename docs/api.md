# API Reference

Source of truth: [`src/api_mlflow.py`](../src/api_mlflow.py) (FastAPI, Pydantic models).

Base URL `http://localhost:8000` · interactive docs (Swagger UI) at `http://localhost:8000/docs`.

## Request correlation

Every response carries an `X-Request-ID` header: the one you sent, or a generated
`req_<12 hex>`. It is stored with the prediction, so a log line, a database row and a client call
can be matched.

## Which model answers

The API serves the MLflow model `credit-risk-model` in stage `Production`, loading that exact
version and its decision threshold together. Before answering `/predict` or `/model/info` it asks
the registry for the current Production version **at most every `MODEL_REFRESH_SECONDS`**
(default 30). When the version changed (a promotion or rollback) it reloads in place; no restart.

---

### `GET /`

```json
{ "service": "Credit Risk Prediction API", "version": "3.1.0", "status": "healthy", "model_version": "2" }
```

### `GET /health`

Liveness: always `200`; read `status` (`healthy` / `unhealthy`) and `model_loaded`.

```json
{ "status": "healthy", "model_loaded": true, "model_version": "2", "model_stage": "Production", "message": null }
```

### `GET /ready`

Readiness: `200` only when a model is loaded **and** PostgreSQL answers (`SELECT 1`). Predictions
are stored only in PostgreSQL, so without it the API reports not ready instead of answering
requests it cannot log.

```json
{
  "status": "ready", "ready": true, "model_loaded": true, "model_version": "2",
  "model_stage": "Production", "storage_accessible": true,
  "checks": { "model_loaded": true, "storage_accessible": true },
  "message": "Service is ready to serve predictions"
}
```

`503` otherwise, with the reason in `detail`, e.g.
`"Service not ready: Prediction storage (PostgreSQL) is not accessible"`.

### `GET /model/info`

The model being served, from the registry.

```json
{
  "model_name": "credit-risk-model",
  "model_version": "2",
  "model_stage": "Production",
  "decision_threshold": 0.16,
  "model_uri": "models:/credit-risk-model/2",
  "run_id": "5cf382ecb82447f6acf5b47235f6952f",
  "creation_timestamp": 1795110233305,
  "last_updated_timestamp": 1795110271682
}
```

`decision_threshold` is the probability cut-off stored with that model (0.5 if a model has none
stored); see [evaluation_gates.md](evaluation_gates.md#decision-threshold-not-a-gate).
`503` when no model is loaded.

### `POST /predict`

All 10 features are required (any key order). Validation: `age` 18–120, `MonthlyIncome` ≥ 0, every
count ≥ 0; violations return `422` naming the field.

```json
{
  "RevolvingUtilizationOfUnsecuredLines": 0.766127, "age": 45,
  "NumberOfTime30_59DaysPastDueNotWorse": 2, "DebtRatio": 0.802982, "MonthlyIncome": 9120.0,
  "NumberOfOpenCreditLinesAndLoans": 13, "NumberOfTimes90DaysLate": 0,
  "NumberRealEstateLoansOrLines": 6, "NumberOfTime60_89DaysPastDueNotWorse": 0,
  "NumberOfDependents": 2
}
```

```json
{
  "prediction": 1,
  "probability": 0.342,
  "model_version": "2",
  "prediction_id": "pred_20261119_154513_460387",
  "timestamp": "2026-11-19T15:45:13.464086",
  "request_id": "req_fe0e2929b078"
}
```

* `probability`: probability of default; `prediction`: `1` when `probability >= decision_threshold`.
* Keep `prediction_id`: ground truth is submitted against it (`POST /labels`).
* A request takes about 50 ms on a laptop.

Status codes: `200` · `422` invalid input · `500` prediction failed (generic message, no internals)
· `503` model not loaded. There is no batch endpoint; the traffic generator loops over this one.

### `POST /labels`

Ground truth for an earlier prediction (idempotent: re-sending updates the row).

```json
{ "prediction_id": "pred_20261119_154513_460387", "true_label": 1, "label_source": "manual" }
```

`label_source` (default `manual`) and `prediction_timestamp` are optional. Response:
`{"status": "success", "prediction_id": "...", "true_label": 1, "message": "Label recorded successfully"}`.
Status codes: `200` · `422` · `500`.

### `GET /monitoring/stats`

Quick summary of logged predictions (the monitoring job does the real drift analysis).

| `status` | When |
|---|---|
| `ok` | Predictions in the last 30 days: `total_predictions` plus `recent_100` (count, `positive_rate`, probability mean/std of the newest 100) |
| `no_recent_predictions` | Predictions exist but none in the last 30 days; `total_predictions` given |
| `no_predictions` | Nothing logged yet |

```json
{
  "status": "ok",
  "total_predictions": 8147,
  "recent_100": { "count": 100, "positive_rate": 0.19, "probability_mean": 0.076, "probability_std": 0.082 },
  "note": "For detailed monitoring, see monitoring job results"
}
```

---

## Errors

Bodies are generic: stack traces, paths and credentials are logged server-side only.
`422` lists the invalid fields; `500` says `Prediction failed` / `Failed to record label`; `503`
says `Model not loaded` or names the failed readiness check.

## Not included

No authentication or rate limiting (local project); CORS origins come from `ALLOWED_ORIGINS`
(default `*`). Served by Uvicorn, one worker.
