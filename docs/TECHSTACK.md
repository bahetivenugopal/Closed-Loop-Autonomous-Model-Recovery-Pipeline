# Tech Stack

Versions are the pins in `requirements.txt`, `requirements-airflow.txt`, `requirements-dev.txt`,
the Dockerfiles and `docker-compose.yml`. For how the pieces work together see
[architecture.md](architecture.md).

## Runtime

| Area | Technology | Version | Used for |
|---|---|---|---|
| Language | Python | 3.10 in all containers (`python:3.10-slim`, `apache/airflow:2.7.3-python3.10`); host 3.10 or 3.12 for tests | Everything |
| Data | pandas · NumPy · SciPy | 2.2.0 · 1.26.0 · 1.11.4 | Data handling, statistics |
| Model | scikit-learn (`RandomForestClassifier`) | 1.4.0 | Credit-risk classifier |
| Model registry & tracking | MLflow | 2.9.2 (client and `ghcr.io/mlflow/mlflow:v2.9.2` server, SQLite backend) | Runs, metrics, versions, stages, artifacts |
| Model files | joblib | 1.3.2 | Model serialisation (via MLflow) |
| API | FastAPI · Uvicorn · Pydantic | 0.103.2 · 0.23.2 · 1.10.13 | Prediction API and validation |
| HTTP | requests · httpx | 2.31.0 · 0.24.1 | Traffic generator, Airflow REST calls · API test client |
| Drift detection | Evidently | 0.4.15 | Per-feature drift tests and HTML reports |
| Charts in reports | Plotly | 5.18.0 | Evidently report rendering |
| Orchestration | Apache Airflow (+ docker provider) | 2.7.3 (+ 3.8.0), `LocalExecutor` | Retraining DAG |
| Monitoring loop | `src/orchestration/scheduler.py` | — | Drift check every `MONITORING_INTERVAL` seconds |
| Database | PostgreSQL (`postgres:13`) | 13 | Predictions, labels, metrics, decisions, model lineage; a second instance for Airflow |
| DB driver · toolkit | psycopg2-binary · SQLAlchemy | 2.9.9 · 1.4.51 | Connection pool and queries |
| Config | `src/config.py` (+ python-dotenv 1.0.0) | — | All settings from environment variables |
| Telemetry libs | opentelemetry-api/-sdk/-proto | 1.27.0 | Pinned for MLflow/Airflow compatibility |
| Build tooling | setuptools | 69.5.1 | `pkg_resources` for MLflow on Python 3.12 hosts |
| Database UI | pgAdmin (`dpage/pgadmin4`) | latest | Browsing the MLOps database |

## Testing & quality (`requirements-dev.txt`)

| Tool | Version | Used for |
|---|---|---|
| pytest · pytest-cov · pytest-mock · pytest-timeout | 7.4.3 · 4.1.0 · 3.12.0 · 2.1.0 | Unit and integration tests (all external services mocked) |
| Pandera (+ multimethod < 1.10) | 0.17.2 | Dataset contract tests |
| Black · Flake8 · mypy | 23.11.0 · 6.1.0 · 1.7.1 | Formatting, linting (`.flake8`), type checks (`pyproject.toml`) |
| pre-commit | 3.5.0 (hooks: pre-commit-hooks v4.5.0, black 23.11.0, flake8 6.1.0, mypy v1.7.1) | Checks before each commit |
| types-requests · pandas-stubs | 2.31.0 · 2.1.1.230928 | Type stubs for mypy |

## Containers (`docker-compose.yml`, 8 services)

| Service | Image | Port | Role |
|---|---|---|---|
| `postgres` | `postgres:13` | — | Airflow metadata |
| `postgres-mlops` | `postgres:13` | 5433 | MLOps database (`scripts/db/schema.sql`) |
| `mlflow` | `ghcr.io/mlflow/mlflow:v2.9.2` | 5000 | Tracking server and registry (`./mlflow`) |
| `airflow-webserver` | built from `Dockerfile.airflow` | 8081 | Airflow UI and REST API |
| `airflow-scheduler` | built from `Dockerfile.airflow` | — | Runs the retraining DAG |
| `api` | built from `Dockerfile` | 8000 | FastAPI prediction service; also runs the scenario script |
| `monitoring-job` | built from `Dockerfile.monitoring` | — | Monitoring loop and drift trigger |
| `pgadmin` | `dpage/pgadmin4` | 5050 | Database UI |

Named volumes: `postgres-db-volume`, `postgres-mlops-volume`. Bind mounts:
`./src`, `./scripts`, `./monitoring`, `./mlflow`, `./data` and `./airflow/dags` (each service
mounts what it needs), so code edits take effect after a `docker compose restart <service>` without
an image rebuild. Changing a requirements file needs `docker compose build`.

## CI (`.github/workflows/ci-cd.yml`)

Six jobs, each after the previous one succeeds: lint & type check (Black, Flake8, mypy) → unit
tests with coverage → integration tests → model validation (feature schema, reference baseline
integrity) → image builds with a Trivy scan → staging deployment with `/health`, `/ready` and
`/predict` smoke tests (per-run generated keys, tear-down after every run).
