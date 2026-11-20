# Getting Started

Run the self-healing MLOps pipeline on this Windows machine and watch it repair itself.
Commands are for **PowerShell**, run from the project folder.

## 1. What you will see

A credit-risk model serves loan applications. When the applicants suddenly look very different (a
simulated economic downturn), the system notices the drift, trains a new model, checks it with
seven gates, promotes it, and then stops reporting drift: **serve → monitor → drift → retrain →
gate → promote → settle**. You can watch each step in four browser apps: the API docs, MLflow
(models), Airflow (the retraining pipeline) and pgAdmin (the database).

## 2. Before you start (once)

**Docker Desktop** must be installed and running. Start it from the Start menu, then check
(it prints a version number when the engine is ready):

```powershell
docker info --format '{{.ServerVersion}}'
```

**`.env`** must exist in the project folder (`Test-Path .env` prints `True`). It holds the
passwords and keys and is never committed. If it is missing:

```powershell
Copy-Item .env.example .env
python -c "import base64,os;print(base64.urlsafe_b64encode(os.urandom(32)).decode())"
python -c "import secrets;print(secrets.token_hex(16))"
notepad .env
```

In `.env`, replace every `your_...` placeholder: invent `POSTGRES_USER`/`POSTGRES_PASSWORD`,
`AIRFLOW_DB_USER`/`AIRFLOW_DB_PASSWORD`, your Airflow login (`AIRFLOW_USERNAME`,
`AIRFLOW_PASSWORD`, `AIRFLOW_EMAIL`) and your pgAdmin login (`PGADMIN_EMAIL` like
`admin@example.com`, `PGADMIN_PASSWORD`). Paste the first generated value as
`AIRFLOW_FERNET_KEY` and the second as `AIRFLOW_SECRET_KEY`. Leave hosts, ports and
`MLFLOW_TRACKING_URI` as they are. Add the line `PROMOTION_COOLDOWN_DAYS=0` so the demo can be
repeated (the gate otherwise allows only one promotion per week).

Nothing else needs installing: everything runs in Docker.

## 3. Start the system

| Step | Command | What it does | Success looks like |
|---|---|---|---|
| a | `cd "C:\Storage\Academics\Year BTech\Sem - 07\EDAI7\Project"` | Go to the project | — |
| b | `docker compose up -d --build postgres postgres-mlops mlflow` | Starts the two databases and MLflow (seconds; images are downloaded the very first time) | `Started` for `mlops-postgres`, `airflow-postgres`, `mlflow-server` |
| c | `docker compose run --rm api python -m src.train_model_mlflow` | Trains the initial model on 150,000 loans and puts it in Production (under a minute) | `Test ROC AUC` 0.8679, `Decision threshold: 0.18`, `Model version 1 promoted to Production` (ignore the Git and `FutureWarning` messages) |
| d | `docker compose up -d --build` | Builds (first time 10–25 min, later seconds) and starts all 8 services | All containers `Started` |
| e | `docker compose ps` | Shows the services | 8 services `Up`; databases, `mlflow`, `api` and `airflow-webserver` say `healthy` (Airflow needs 1–2 min) |

`monitoring/reference/` (the initial model's drift baseline) is part of the repository, so there is
no separate baseline step.

## 4. Open the apps

| App | Link | What to look at |
|---|---|---|
| API docs | http://localhost:8000/docs | Try `POST /predict` ("Try it out", "Execute"); `GET /model/info` shows the served version |
| MLflow | http://localhost:5000 | Models → `credit-risk-model`: version 1 in `Production`; Experiments: training runs and metrics |
| Airflow | http://localhost:8081 | Log in with `AIRFLOW_USERNAME`/`AIRFLOW_PASSWORD`; DAG `retraining_pipeline`. One `scheduled__...` run that skipped is normal on a fresh start |
| pgAdmin | http://localhost:5050 | Log in with `PGADMIN_EMAIL`/`PGADMIN_PASSWORD`; Add New Server: name `mlops`, Connection host `postgres-mlops`, port `5432`, username/password = `POSTGRES_USER`/`POSTGRES_PASSWORD`. Tables under mlops → Schemas → public |

## 5. Run the end-to-end scenario

```powershell
docker compose exec api python scripts/scenarios/run_scenario.py
```

It runs about 5 minutes plus the time you spend looking; after each step it waits for **Enter**.
Add `--no-pause` to run straight through. Every step prints what happens and a "Look here" line.

| Step | What happens | Open | You should see |
|---|---|---|---|
| 0 Preflight | Checks API, MLflow, Airflow, the Production model | — | `[ok]` lines |
| 1 Baseline | 400 normal applications, then a drift check | the drift report `.html` it names (in `monitoring\reports\drift_reports\`) | 0–1 of 10 features drifted, no retraining |
| 2 Drift | 3000 "downturn" applications, drift check | the new drift report | about 6/10 features drifted; "Retraining triggered automatically" |
| 3 Retraining | Airflow trains and evaluates a candidate model | Airflow → `retraining_pipeline` → Grid | tasks finishing one by one, run `success` |
| 4 Decision | The 7 gates, then the switch to the new model | MLflow → Models | all gates `PASS`, `PROMOTE`, "The API now serves v2" |
| 5 Settled | 300 more downturn applications, drift check against the new model's baseline | the third drift report | 0–2 features drifted, "SETTLED" |
| 6 Summary | Before/after table, decisions, report files, totals | — | ROC-AUC about 0.55 → 0.70; downturn applicants flagged as defaults about 100% → 5% |

Run it on a freshly started system: it needs the initial model in Production (see section 7 to
reset). Other kinds of drift: `--scenario covariate` (shifted incomes, ages, debt) or
`--scenario population` (more defaulters; feature monitoring barely sees it, the script explains
why).

## 6. Look around yourself

```powershell
# One prediction
$body = @{ RevolvingUtilizationOfUnsecuredLines = 0.77; age = 45; NumberOfTime30_59DaysPastDueNotWorse = 2; DebtRatio = 0.80; MonthlyIncome = 9120; NumberOfOpenCreditLinesAndLoans = 13; NumberOfTimes90DaysLate = 0; NumberRealEstateLoansOrLines = 6; NumberOfTime60_89DaysPastDueNotWorse = 0; NumberOfDependents = 2 } | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType 'application/json' -Body $body

# Prediction statistics
Invoke-RestMethod http://localhost:8000/monitoring/stats

# Totals: predictions, labels, decisions, current model
docker compose exec api python scripts/scenarios/evaluation_audit.py

# Open the newest drift report in the browser
Invoke-Item (Get-ChildItem monitoring\reports\drift_reports\*.html | Sort-Object LastWriteTime | Select-Object -Last 1).FullName

# More traffic (drift phase 0 = normal, 3 = severe downturn)
docker compose exec api python scripts/generate_fake_predictions.py --num-samples 400 --coverage 50 --drift-phase 0

# Start a retraining run by hand (or press the Play button in Airflow)
docker exec airflow-scheduler airflow dags trigger retraining_pipeline
```

Decision history in pgAdmin: Query Tool on `mlops`, run `SELECT * FROM v_decision_history;`.

## 7. Stop, restart, reset

```powershell
docker compose stop     # stop everything, keep all data
docker compose start    # start again
```

**Reset to a fresh state** (needed before repeating the demo). This **deletes all data**:
predictions, labels, decisions, all models and reports. The code, `.env` and the Docker images
stay.

```powershell
docker compose down -v
Remove-Item -Force mlflow\mlflow.db -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force mlflow\artifacts, monitoring\reports, monitoring\retraining, monitoring\drift_injections -ErrorAction SilentlyContinue
Get-ChildItem monitoring\reference -Directory -Filter "model_v*" | Remove-Item -Recurse -Force
```

Then start again at section 3, step b.

## 8. If something goes wrong

| Problem | Fix |
|---|---|
| `failed to connect to the docker API` | Docker Desktop is not running: start it and wait (section 2) |
| `port is already allocated` | Another program uses 8000, 5000, 5050, 5433 or 8081: close it |
| Airflow page does not load / scenario preflight says "Airflow API not usable" | Airflow is still starting: wait 1–2 minutes, check `docker compose ps` |
| Build stops with a network error (`TLS`, `EOF`, `Read timed out`) | A temporary network problem: run the same command again |
| Scenario stops with "not in its initial state" or "debounced" | It already ran: reset (section 7) and start again |
| Garbled characters or `UnicodeEncodeError` from host Python | Run `$env:PYTHONUTF8 = "1"` once in that window |

More in [docs/troubleshooting.md](docs/troubleshooting.md).

## 9. Where things live

| Folder / file | What | Explained in |
|---|---|---|
| `src/api_mlflow.py` | Prediction API | [docs/api.md](docs/api.md) |
| `src/monitoring/`, `src/orchestration/` | Monitoring job, drift trigger | [docs/architecture.md](docs/architecture.md) |
| `airflow/dags/retraining_pipeline.py` | Retraining pipeline | [docs/architecture.md](docs/architecture.md) |
| `src/retraining/evaluation_gate.py` | The 7 gates | [docs/evaluation_gates.md](docs/evaluation_gates.md) |
| `scripts/db/schema.sql` | Database tables | [docs/database.md](docs/database.md) |
| `scripts/scenarios/run_scenario.py` | The end-to-end scenario | this guide |
| `monitoring/` | Drift baselines, reports, decision records | [docs/architecture.md](docs/architecture.md) |
| `.env`, `src/config.py` | Settings | [README.md](README.md#configuration) |
| `docker-compose.yml` | The 8 services | [docs/TECHSTACK.md](docs/TECHSTACK.md) |
