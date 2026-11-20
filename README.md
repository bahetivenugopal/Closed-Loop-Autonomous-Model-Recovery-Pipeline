# Self-Healing MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)
![MLflow](https://img.shields.io/badge/MLflow-2.9.2-0194E2?logo=mlflow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103.2-009688?logo=fastapi)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-13-336791?logo=postgresql)
[![CI](https://github.com/bahetivenugopal/Closed-Loop-Autonomous-Model-Recovery-Pipeline/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/bahetivenugopal/Closed-Loop-Autonomous-Model-Recovery-Pipeline/actions/workflows/ci-cd.yml)

A credit-risk model that looks after itself. A FastAPI service scores loan applications with a
scikit-learn model from the MLflow registry and logs every request to PostgreSQL. A monitoring job
compares recent traffic with the data the current model was built for (Evidently). When the data
drifts, it starts an Airflow pipeline that trains a candidate model, replays both models on the
same recent traffic, and lets a seven-check evaluation gate decide. A better model is promoted and
served without a restart; a worse one is rejected. Everything runs locally with Docker Compose.

## Architecture

<img width="1920" height="1080" alt="Self-Healing MLOps Pipeline architecture" src="https://github.com/user-attachments/assets/ed99e993-d58e-4e58-94d7-632d5d592858" />

The loop: **serve → monitor → drift → retrain → gate → promote → settle**.

* **Serve:** `/predict` answers with the Production model and its own decision threshold, and
  stores the prediction with its features; ground-truth labels arrive later (`/labels`).
* **Monitor:** every 5 minutes the last 24 hours of predictions of the Production version are
  compared feature by feature with that version's reference baseline.
* **Trigger:** when 30% or more of the features drift, monitoring starts the retraining DAG through
  the Airflow REST API (debounced; weekly and manual runs exist too).
* **Retrain and gate:** a shadow model is trained on older labelled traffic and replayed against
  Production on the newest rows; it must pass all 7 gates (samples, defaults, coverage, cooldown,
  ROC-AUC +2%, calibration, age bands).
* **Promote and settle:** the winner becomes Production, gets its own reference baseline, and
  monitoring stops reporting drift for the traffic it was adapted to.

Details: [docs/architecture.md](docs/architecture.md) · [docs/evaluation_gates.md](docs/evaluation_gates.md)

## Get started

Follow **[GETTING_STARTED.md](GETTING_STARTED.md)** (Windows, PowerShell, about 15 minutes the
first time). In short, with Docker Desktop running and `.env` created:

```powershell
docker compose up -d --build postgres postgres-mlops mlflow
docker compose run --rm api python -m src.train_model_mlflow
docker compose up -d --build
docker compose ps
docker compose exec api python scripts/scenarios/run_scenario.py
```

The last command is the end-to-end demo: it sends normal traffic, then a simulated economic
downturn, and narrates the detection, retraining, gate decision, promotion and settling, with the
page to open at each step.

## Services and ports

| Service | URL | Login |
|---|---|---|
| Prediction API (`api`) | http://localhost:8000/docs | — |
| MLflow (`mlflow`) | http://localhost:5000 | — |
| Airflow (`airflow-webserver`, `airflow-scheduler`) | http://localhost:8081 | `AIRFLOW_USERNAME` / `AIRFLOW_PASSWORD` |
| pgAdmin (`pgadmin`) | http://localhost:5050 | `PGADMIN_EMAIL` / `PGADMIN_PASSWORD` |
| MLOps PostgreSQL (`postgres-mlops`) | localhost:5433 | `POSTGRES_USER` / `POSTGRES_PASSWORD` |
| Monitoring loop (`monitoring-job`), Airflow DB (`postgres`) | internal | — |

Container names differ from service names (`docker exec mlops-api ...` vs
`docker compose exec api ...`); see [docs/troubleshooting.md](docs/troubleshooting.md).

## Configuration

All settings are environment variables read by [`src/config.py`](src/config.py); `.env` holds them
and `docker-compose.yml` passes them to the services. Template: [`.env.example`](.env.example).

**Required in `.env`** (no defaults): `POSTGRES_USER`, `POSTGRES_PASSWORD`, `AIRFLOW_DB_USER`,
`AIRFLOW_DB_PASSWORD`, `AIRFLOW_USERNAME`, `AIRFLOW_PASSWORD`, `AIRFLOW_EMAIL`,
`AIRFLOW_SECRET_KEY`, `AIRFLOW_FERNET_KEY`, `PGADMIN_EMAIL`, `PGADMIN_PASSWORD`; plus the values
that must stay as in the template: `POSTGRES_HOST=postgres-mlops`, `POSTGRES_PORT=5432`,
`MLOPS_DB_NAME=mlops`, `AIRFLOW_DB_NAME=airflow`, `MLFLOW_TRACKING_URI=http://mlflow:5000`.

**Tunable** (defaults apply when unset):

| Variable | Default | Effect |
|---|---|---|
| `MONITORING_INTERVAL` | 300 | Seconds between monitoring runs |
| `MONITORING_LOOKBACK` | 24 | Hours of predictions per run |
| `MONITORING_MIN_SAMPLES` | 200 | Predictions needed before drift is analysed |
| `DRIFT_HTML_REPORTS` | `on_drift` | HTML report: `always`, `on_drift` or `never` (JSON summary always) |
| `DRIFT_REPORT_RETENTION` | 50 | Newest drift summaries (and reports) kept |
| `DRIFT_AUTO_RETRAIN` | `true` | Drift starts the retraining DAG |
| `DRIFT_TRIGGER_THRESHOLD` | 0.3 | Share of drifted features that triggers retraining |
| `DRIFT_TRIGGER_DEBOUNCE_MINUTES` | 60 | Minimum gap between automatic triggers |
| `AIRFLOW_API_URL` | `http://airflow-webserver:8080/api/v1` | Airflow REST API (inside Docker) |
| `MIN_LABELED_SAMPLES` | 200 | Labelled predictions needed to train |
| `MIN_LABEL_COVERAGE_PCT` | 30 | Label coverage needed to train, and gate 3 |
| `GATE_MIN_SAMPLES` | 200 | Gate 1: evaluation rows |
| `GATE_MIN_POSITIVES` | 20 | Gate 2: defaults among the evaluation rows |
| `PROMOTION_COOLDOWN_DAYS` | 7 (`.env`: 0) | Gate 4: days between promotions; 0 disables |
| `GATE_MIN_AUC_IMPROVEMENT_PCT` | 2.0 | Gate 5: relative ROC-AUC gain |
| `GATE_MAX_BRIER_DEGRADATION` | 0.01 | Gate 6: allowed Brier increase |
| `GATE_MAX_SEGMENT_REGRESSION_PCT` | 5.0 | Gate 7: allowed ROC-AUC drop per age band |
| `MODEL_REFRESH_SECONDS` | 30 | How often the API checks for a new Production model |
| `ALLOWED_ORIGINS` | `*` | CORS origins of the API |
| `AIRFLOW_WEBSERVER_HOST_PORT` | 8081 | Host port of the Airflow UI |
| `DATA_PATH` | `/app/data/cs-training.csv` | Dataset for training and traffic |

After editing `.env`, apply it with `docker compose up -d`.

## Testing

Tests run on the host and mock every external service. Host Python 3.10 or 3.12 works; the
containers bring their own Python 3.10, which they need for Airflow 2.7.3. Keep the virtual
environment at `.venv` in the project root (a deeper path breaks scikit-learn's DLL loading
on Windows) and never install `requirements-airflow.txt` on the host.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/ -q
black --check src/ tests/
flake8
mypy src/
```

The same checks run in CI ([`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml)), followed
by image builds and a staging smoke test.

## Project layout

```text
src/                  application code
  api_mlflow.py         prediction API
  train_model_mlflow.py initial model
  config.py             all settings
  monitoring/           monitoring job (drift for the Production version)
  orchestration/        monitoring loop, drift -> retraining trigger, scenario pause switch
  retraining/           shadow trainer, evaluation gate, promoter
  analytics/            Evidently drift detection, replay evaluator, decision threshold
  storage/              PostgreSQL repositories
  simulation/           traffic and drift injection for scenarios
airflow/dags/         retraining_pipeline DAG
scripts/              traffic generator, reference baseline tool, schema.sql, scenarios/
tests/                unit and integration tests
monitoring/           reference baselines, drift reports, decision audit files
data/cs-training.csv  Kaggle "Give Me Some Credit" dataset
```

## Documentation

| Document | Contents |
|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | Step-by-step: start, demo, explore, reset |
| [docs/architecture.md](docs/architecture.md) | How the loop works, design decisions, simulation limits |
| [docs/evaluation_gates.md](docs/evaluation_gates.md) | The 7 gates and the decision threshold |
| [docs/api.md](docs/api.md) | Endpoints |
| [docs/database.md](docs/database.md) | Tables, views, queries |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Problems, fixes and operations |
| [docs/TECHSTACK.md](docs/TECHSTACK.md) | Versions of everything |

Dataset: [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) (Kaggle).
