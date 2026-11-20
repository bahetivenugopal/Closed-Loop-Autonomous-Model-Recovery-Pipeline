# Troubleshooting & Operations

Common problems, in roughly the order you are likely to meet them, then day-to-day operations.
Commands run from the project folder; Docker Desktop must be running. Where a command differs
between shells it is shown for **Git Bash**; [GETTING_STARTED.md](../GETTING_STARTED.md) has the
PowerShell versions of the everyday commands.

---

## Names: services vs containers

`docker compose ...` takes the **service** name; `docker exec` and `docker logs` take the
**container** name. Mixing them up causes most "no such service/container" errors.

| Service (`docker compose`) | Container (`docker exec` / `docker logs`) | Host port |
|---|---|---|
| `postgres` | `airflow-postgres` | — |
| `postgres-mlops` | `mlops-postgres` | 5433 |
| `mlflow` | `mlflow-server` | 5000 |
| `airflow-webserver` | `airflow-webserver` | **8081** (not 8080) |
| `airflow-scheduler` | `airflow-scheduler` | — |
| `api` | `mlops-api` | 8000 |
| `monitoring-job` | `mlops-monitoring-job` | — |
| `pgadmin` | `pgadmin` | 5050 |

---

## Docker

### `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine`

The engine is not running. Docker Desktop does not start on its own: launch it from the Start menu
and wait until `docker info --format '{{.ServerVersion}}'` prints a version. (Optional: Docker
Desktop → Settings → General → "Start Docker Desktop when you sign in".) Containers restart by
themselves once the engine is up.

### `docker: command not found` although Docker Desktop is installed

Docker Desktop installs per user and adds its CLI to the user PATH; terminals opened before the
install do not see it. Open a new terminal.

### A build or pull fails with a network error

Typical messages: `http: server gave HTTP response to HTTPS client`, `short read ... unexpected
EOF`, pip `SSLError ... TLSV1_ALERT_DECODE_ERROR` and pip `ReadTimeoutError`. They come from a
temporary network or Docker Desktop proxy problem: **run the same command again** before
debugging. The Airflow image is the slow one (several minutes).

### `exec /bin/sh: exec format error` on an image of the right architecture

The image data is corrupt, usually because Docker's virtual disk on C: ran full while layers were
written. Free space on C: (Docker keeps all images in `%LOCALAPPDATA%\Docker\wsl\disk`), remove the
image (`docker rmi -f <image>`) and build or pull it again.

---

## Setup

### `docker compose up` warns "variable is not set"

`.env` is missing or incomplete. `.env.example` holds placeholders, not values: copy it and fill it
in as described in [GETTING_STARTED.md](../GETTING_STARTED.md#2-before-you-start-once).

### Airflow containers restart over and over

Almost always an invalid `AIRFLOW_FERNET_KEY`. It must be 32 random bytes, url-safe base64:

```bash
python -c "import base64,os;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"
```

### I changed `POSTGRES_USER` / `POSTGRES_PASSWORD` and now nothing connects

Those values are used only **when the database volume is first created**. Changing them later makes
the services present credentials the database does not know. Put the old values back, or reset
everything (see [Reset](#reset-to-a-fresh-state)).

### Port already in use

The stack needs **5000, 5050, 5433, 8000, 8081** on the host. Stop whatever holds the port, or
change the left-hand side of that port mapping in `docker-compose.yml`.

---

## API

### `/health` says `model_loaded: false`, `/ready` returns 503

There is no model in the MLflow `Production` stage. Train the initial model:

```bash
docker compose run --rm api python -m src.train_model_mlflow
```

### `/ready` returns 503 "Prediction storage (PostgreSQL) is not accessible"

The MLOps database is down or restarting. Predictions are stored only in PostgreSQL, so the API
reports "not ready" rather than answer requests it cannot log. Check `docker compose ps` and
`docker logs mlops-postgres`; it recovers on its own once the database is back.

### `/health` returns 200 while the body says `unhealthy`

Intended: `/health` is a liveness probe and always answers 200. Use `/ready` for a pass/fail.

### `curl` fails in PowerShell

In Windows PowerShell `curl` is an alias for `Invoke-WebRequest`, which rejects `-X` and `-d`. Use
`curl.exe`, `Invoke-RestMethod` (see the guide), or Git Bash.

### 422 Unprocessable Entity on `/predict`

All 10 features are required; `age` must be 18–120, `MonthlyIncome` and every count must be ≥ 0.
The response names the field.

### A promotion happened but the API still reports the old version

The API checks the registry at most every `MODEL_REFRESH_SECONDS` (default 30) and only when a
request arrives (`/predict` or `/model/info`). Call `/model/info` again after 30 s.

---

## Monitoring

### Monitoring logs `insufficient_data (n/200)`

A drift check needs at least `MONITORING_MIN_SAMPLES` (200) predictions in the last
`MONITORING_LOOKBACK` hours (24) **served by the current Production version**. Right after a
promotion the count starts again from 0. Send traffic:

```bash
docker compose exec -T api python scripts/generate_fake_predictions.py --num-samples 400 --coverage 50 --drift-phase 0 --delay 0
```

### Run a monitoring check now instead of waiting 5 minutes

```bash
docker compose exec -T monitoring-job python -c "from src.monitoring.monitoring_job import run_monitoring_job as r; res=r(24); print(res.get('status'), res.get('drift_metrics'), res.get('retraining_trigger'))"
```

### There is a drift summary but no HTML report

By default (`DRIFT_HTML_REPORTS=on_drift`) the 3.7 MB Evidently HTML report is written only when
dataset drift is detected; the small JSON summary is always written. Only the newest
`DRIFT_REPORT_RETENTION` (50) summaries and their reports are kept. The scenario script always
writes the HTML report.

### The log says "Scheduled monitoring run skipped: an end-to-end scenario is running"

The scenario script pauses the background loop while it runs (lock file
`monitoring/.scenario_lock`). The lock expires on its own (about 30 minutes) if a scenario was
killed; deleting the file resumes monitoring at once.

### `Reference data integrity check FAILED` or `Reference data not found`

`monitoring/reference/reference_data.csv` (tracked in git) is missing or no longer matches the hash in
`reference_metadata.json`. Restore it from git, then check:

```bash
docker compose run --rm api python scripts/bootstrap_reference.py verify
```

The base reference is the initial model's baseline. A promoted model gets its own baseline in
`monitoring/reference/model_v<N>/`; a corrupt one is skipped (logged) and the base reference used.

---

## Retraining

### Drift was detected but no retraining started

The monitoring log line `Retraining trigger: ...` says why:

| Reason | Meaning |
|---|---|
| `below threshold` | Fewer than `DRIFT_TRIGGER_THRESHOLD` (30%) of the features drifted |
| `debounced` | A retraining was already triggered in the last `DRIFT_TRIGGER_DEBOUNCE_MINUTES` (60) |
| `active run` | A retraining run is still queued or running |
| `auto-retrain disabled` | `DRIFT_AUTO_RETRAIN=false` |
| `error: ...` | Airflow API not reachable, or wrong `AIRFLOW_USERNAME`/`AIRFLOW_PASSWORD` |

While drift persists, monitoring re-triggers once per debounce window; that is expected.

### Retraining is skipped

`check_retraining_needed` needs at least `MIN_LABELED_SAMPLES` (200) labelled predictions and
`MIN_LABEL_COVERAGE_PCT` (30%) coverage. If training starts but the newest 30% of traffic holds
fewer than 100 labelled rows, the run records `skip` with `failed_gate = training_aborted` and the
remaining tasks show as skipped: the run still ends `success`. Send more labelled traffic.

### `train_shadow_model` fails with `PermissionError: ... '/mlflow/artifacts/0'`

The Airflow tasks run as user `airflow` and write MLflow artifacts into `./mlflow/artifacts`. The
`mlflow` service makes that folder writable when it starts; if the folder was created another way,
restart it: `docker compose up -d --force-recreate mlflow`, then trigger the DAG again.

### The shadow model was rejected

That is the gate doing its job. See which gate stopped it:

```bash
docker exec mlops-postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT action, count(*) FROM retraining_decisions GROUP BY action"'
```

The `failed_gate` and `reason` columns of `retraining_decisions` give the details; see
[evaluation_gates.md](evaluation_gates.md). With `PROMOTION_COOLDOWN_DAYS=7` (the default), a second
promotion within a week is always rejected (`promotion_cooldown`); `.env` sets 0 for demos.

### A `scheduled__...` run appeared right after the first start

Expected: the DAG runs weekly, and with `catchup=False` Airflow runs the most recent weekly
interval once when it first sees the DAG. With no traffic yet it just records `skip`.

### The DAG is missing or paused

```bash
docker exec airflow-scheduler airflow dags list-import-errors
docker exec airflow-scheduler airflow dags unpause retraining_pipeline
```

---

## Host Python (tests only)

The stack runs in Docker on **Python 3.10** (required by the images; `apache-airflow==2.7.3` needs
Python < 3.12). The host Python is only for tests, linters and the IDE, and **3.12 works**. Set
it up once, in the project root:

```bash
python -m venv .venv
source .venv/Scripts/activate      # PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
```

* **Never install `requirements-airflow.txt` on the host**: it is only for the Airflow image.
* Keep the venv at `.venv` in the project root. A deeper path makes scikit-learn fail with
  `ImportError: DLL load failed ... The filename or extension is too long` (Windows' 260-character
  DLL path limit).
* Piped or redirected output of scripts that print emoji can raise `UnicodeEncodeError: 'charmap'`
  on Windows: set `PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8 = "1"`).
* Tests never touch real services: `tests/conftest.py` sets `TESTING=true` and mock URLs. Run them
  from the project root with `pytest tests/ -q`.

---

## Gotchas

* **`docker compose down -v` deletes all data**: predictions, labels, decisions, the Airflow
  database and user. The MLflow registry lives in `./mlflow/` and survives it.
* **Service ≠ container names** (table at the top). The monitoring service is `monitoring-job`.
* **Airflow is on port 8081.**
* **Database credentials apply only on first boot** of the volume.
* **Host Python is for tests only**: training, traffic and the scenario run inside the containers,
  because they need Postgres, MLflow and the API.

---

## Operations

### Health check

```bash
docker compose ps
curl -s localhost:8000/ready
curl -s localhost:8000/monitoring/stats
```

Healthy: all 8 services `Up` (the databases, MLflow, the API and the Airflow webserver show
`healthy`), `/ready` returns 200, and `docker logs mlops-monitoring-job` shows no repeated errors.

### Roll back to an earlier model

Any registered version can be put back into Production; the API switches within
`MODEL_REFRESH_SECONDS`. Either use the MLflow UI (Models → credit-risk-model → version → stage
`Production`) or, so that the `model_versions` table stays in step:

```bash
docker compose exec -T api python -c "from src.retraining.model_promoter import ModelPromoter; print(ModelPromoter().rollback_to_version('1'))"
```

Monitoring then uses that version's own baseline (`monitoring/reference/model_v<N>/`, or the base
reference for the initial model) and only that version's predictions.

### Back up the MLOps database

```bash
docker exec mlops-postgres sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' > mlops_backup.sql
```

Back up `mlflow/` too: it holds the model registry (`mlflow.db`) and the model artifacts.

### Reset to a fresh state

[GETTING_STARTED.md](../GETTING_STARTED.md#7-stop-restart-reset) lists the commands. They delete all
runtime data (databases, MLflow registry, reports); the code, `.env` and Docker images stay.
