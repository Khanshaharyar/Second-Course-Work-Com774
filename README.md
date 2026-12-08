# Incident SLA Breach Prediction: an MLOps Pipeline on Azure Machine Learning

## Project overview

IT operations teams work to Service Level Agreements (SLAs). When an incident breaches its SLA the business is affected and the support team is penalised. This project predicts, for each IT incident, whether it will exceed its target SLA, so a support team can prioritise tickets before they breach.

The project covers the MLOps lifecycle after the data pipeline built in Coursework 1:

| Stage | How it is done here |
|---|---|
| Data pipeline | Download, clean and feature engineering in `src/components`, versioned with DVC and registered as an Azure ML data asset |
| Model development | scikit-learn pipeline (fitted encoders + classifier) with stratified k-fold cross-validation |
| Experiment tracking | MLflow (local `mlruns/` and the Azure ML workspace tracking server) |
| Testing | `pytest` unit, data and model tests, plus an evaluation quality gate in the pipeline |
| CI | GitHub Actions runs the test suite on every push |
| Orchestration | DVC pipeline locally, Azure ML pipeline job (PaaS) in the cloud, submitted with the Azure ML Python SDK |
| Deployment | Azure ML managed online endpoint serving the registered MLflow model |

## Dataset

**Incident Management Process Enriched Event Log**, UCI Machine Learning Repository (dataset 498). An anonymised event log from the ServiceNow instance of an IT company: 141,712 events across 24,918 incidents, 36 attributes.

- Source: https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log
- Target: `made_sla`, which the dataset documentation describes as whether the incident exceeded the target SLA (stored as `exceeded_sla`, 1 = exceeded).

The raw data is not stored in Git. It is downloaded by the `ingest` stage and versioned with DVC.

## Architecture

```mermaid
flowchart LR
    UCI[(UCI repository)] -->|data_ingestion.py| RAW[Raw event log CSV]
    RAW -->|dvc add / dvc push| BLOB[(Azure Blob Storage<br/>DVC remote)]
    RAW -->|Studio upload| ASSET[Azure ML data asset<br/>incident-event-log:1]

    subgraph AML[Azure ML pipeline job on cpu-cluster]
        direction LR
        P[prep_data] --> T[train_model]
        T --> E[evaluate_model<br/>quality gate]
        T --> R[register_model]
        E --> R
    end

    ASSET --> P
    T -.metrics, params.-> MLF[MLflow tracking]
    E -.metrics, plots.-> MLF
    R -->|deploy_flag = 1| REG[(Model registry<br/>incident-sla-model)]
    REG --> EP[Managed online endpoint]
    GH[GitHub repository] -->|push| CI[GitHub Actions: pytest]
```

### Pipeline steps

1. **prep_data**: replaces the `?` placeholders, fixes data types, adds indicator columns for the five almost empty columns, drops incidents without a resolution time, removes duplicates, collapses the event log to one row per incident, removes impossible timelines, engineers time, severity and behaviour features, removes identifier and leakage columns, and makes a stratified 80/20 split.
2. **train_model**: builds a scikit-learn `Pipeline` of a `ColumnTransformer` (frequency encoding for high-cardinality columns, one-hot encoding for low-cardinality columns, standard scaling) and a classifier. Encoders are fitted on the training split only and travel with the model, so the endpoint accepts the cleaned incident fields directly. Stratified 5-fold cross-validation scores are logged to MLflow.
3. **evaluate_model**: scores the hold-out test set (accuracy, precision, recall, F1, ROC AUC), saves a confusion matrix and ROC curve, and applies the quality gate.
4. **register_model**: registers the model in the workspace registry only if the gate passed.

### Quality gate

A model is registered only when all checks pass:

| Check | Rule |
|---|---|
| `beats_baseline` | test accuracy is higher than a majority-class baseline |
| `meets_min_f1` | F1 >= `min_f1` (default 0.85) |
| `meets_min_roc_auc` | ROC AUC >= `min_roc_auc` (default 0.90) |
| `no_regression` | ROC AUC >= ROC AUC of the latest registered version minus `tolerance` (default 0.005) |

The result is written to `quality_gate.json` and logged to MLflow as `deploy_flag`.

## Repository structure

```
.
├── .github/workflows/ci.yml        GitHub Actions: runs pytest on push
├── azureml/
│   ├── components/                 Azure ML command components (one per pipeline step)
│   ├── compute.yml                 CPU cluster, scales to zero when idle
│   ├── conda.yml                   Python dependencies for the cloud environment
│   ├── data.yml                    Data asset definition for the raw event log
│   ├── deploy.py                   Deploys, tests and deletes the online endpoint
│   ├── deployment.yml              Managed online deployment
│   ├── endpoint.yml                Managed online endpoint
│   ├── environment.yml             Azure ML environment
│   ├── pipeline.yml                Pipeline job wiring the four components
│   ├── run_pipeline.py             Submits the pipeline with the Azure ML Python SDK
│   └── sample_request.json         Example request for the endpoint
├── notebooks/                      Coursework 1 exploration and cleaning notebook
├── src/
│   ├── components/
│   │   ├── data_ingestion.py       Download and extract the dataset
│   │   ├── data_preprocessing.py   Cleaning, feature engineering, train/test split
│   │   ├── features.py             Fitted encoders and scalers (shipped with the model)
│   │   ├── model_trainer.py        Training, cross-validation, MLflow model output
│   │   ├── model_evaluation.py     Test metrics, plots, quality gate
│   │   └── model_registration.py   Conditional model registration
│   └── logger.py
├── tests/                          pytest suite (synthetic event log fixture)
├── dvc.yaml                        Local pipeline: ingest -> preprocess -> train -> evaluate
├── params.yaml                     All tunable parameters
├── pytest.ini
└── requirements.txt
```

## Running locally

### Prerequisites

- Python 3.11
- Git
- DVC 3.x (`pip install "dvc[azure]"` or the Windows installer)

### Setup

```bash
git clone https://github.com/Khanshaharyar/Second-Course-Work-Com774.git
cd Second-Course-Work-Com774
python -m venv venv
```

Activate the environment:

```bash
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Get the data and run the pipeline

If you have access to the DVC remote, pull the versioned data and outputs:

```bash
dvc pull
```

Otherwise run the whole pipeline, which downloads the data from UCI:

```bash
dvc repro
```

`dvc repro` only re-runs stages whose code, data or parameters changed. Outputs are written to `artifacts/`:

| Path | Contents |
|---|---|
| `artifacts/raw/` | raw event log |
| `artifacts/processed/` | `train.csv`, `test.csv`, `data_summary.json` |
| `artifacts/model/` | MLflow model (preprocessing + classifier) |
| `artifacts/evaluation/` | `metrics.json`, `quality_gate.json`, `confusion_matrix.png`, `roc_curve.png` |

View the results:

```bash
dvc metrics show
mlflow ui
```

### Compare model iterations

Run experiments with different models without editing `params.yaml`:

```bash
dvc exp run --temp -S train.model_type=random_forest
dvc exp run --temp -S train.model_type=gradient_boosting -S train.max_depth=6
dvc exp show
```

### Run the tests

```bash
pytest -v
```

The tests use a small synthetic event log, so they run without the real dataset. They cover the cleaning rules (placeholders, duplicates, missing timestamps, leakage columns, stratified split), the encoders (unseen categories), training and reloading of every model type, and the quality gate logic.

## Running on Azure Machine Learning

The workspace resources are created in the Azure portal and Azure ML Studio. The pipeline is submitted from your machine with the Azure ML Python SDK (installed by `requirements.txt`), which signs in through the browser, so the Azure CLI is not required.

### 1. Create the workspace and get its config

1. In https://portal.azure.com create an **Azure Machine Learning** workspace (for example resource group `rg-incident-sla`, workspace `mlw-incident-sla`, region `swedencentral`).
2. On the workspace **Overview** page click **Download config.json** and save it in the repository root. It is ignored by Git.
3. Click **Launch studio** to open Azure ML Studio.

### 2. Create compute, environment and data asset in Studio

The pipeline refers to these by name, so use the names exactly:

| Studio page | Name | Settings |
|---|---|---|
| Compute > Compute clusters > + New | `cpu-cluster` | `Standard_DS2_v2`, min nodes 0, max nodes 1, idle 120 s |
| Environments > Custom environments > + Create | `incident-sla-env` | image `mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest`, conda file `azureml/conda.yml` |
| Data > + Create | `incident-event-log` | type File (uri_file), upload `artifacts/raw/incident_event_log.csv` (from `dvc repro` or `dvc pull`) |

The environment image builds in the background the first time it is used (about 10 minutes).

### 3. Run the pipeline (model iterations)

From the repository root with the virtual environment active:

```bash
python azureml/run_pipeline.py --model_type logistic_regression
python azureml/run_pipeline.py --model_type random_forest
python azureml/run_pipeline.py --model_type gradient_boosting --max_depth 6
```

A browser window asks you to sign in the first time. Each command uploads `src/`, submits `azureml/pipeline.yml` and prints the Studio link to the job, where the pipeline graph, metrics, plots and the quality gate result appear under each step. Compare runs in **Jobs > incident-sla-mlops**, and see registered versions in **Models > incident-sla-model**.

To see the quality gate block a weaker model:

```bash
python azureml/run_pipeline.py --model_type logistic_regression --c 0.0001
```

To use the components in the Studio Designer canvas, register them once with `python azureml/run_pipeline.py --register_components`. If your account has several tenants, add `--tenant_id <tenant-id>`.

### 4. Deploy the latest registered model

```bash
python azureml/deploy.py deploy
python azureml/deploy.py test --endpoint_name <endpoint-name>
```

`deploy` creates a managed online endpoint with a generated name, deploys the latest registered version of `incident-sla-model` (or `--model_version N`) as deployment `blue` with all traffic, and prints the endpoint name. The model is an MLflow model, so no scoring script is needed. `test` sends `azureml/sample_request.json` and prints the predictions, where `1` means the incident is expected to exceed its SLA. The same request can be pasted into the endpoint's **Test** tab in Studio.

### 5. Clean up

Managed online endpoints are billed while they exist. Delete the endpoint after testing, and delete the resource group in the portal when finished:

```bash
python azureml/deploy.py delete --endpoint_name <endpoint-name>
```

The YAML files in `azureml/` (`compute.yml`, `environment.yml`, `data.yml`, `endpoint.yml`, `deployment.yml`) describe the same resources and can be used with the Azure ML CLI v2 (`az ml <resource> create --file ...`) as an alternative to the Studio steps.

## Data versioning with DVC

The raw data and every pipeline output are tracked by DVC (`dvc.lock` records the hash of each one). The DVC remote is a container in the workspace storage account:

```bash
dvc remote add -d azureremote azure://dvc-store/incident-sla
dvc remote modify azureremote account_name <storage-account-name>
dvc remote modify --local azureremote account_key <storage-account-key>
dvc push
```

`--local` keeps the key in `.dvc/config.local`, which is not committed.

## Design decisions

- **Azure ML pipelines (PaaS) instead of containers**: the workspace manages compute, environments, data versions, MLflow tracking, the model registry and endpoints, so no container registry or Kubernetes cluster has to be maintained by hand. The trade-off is closer coupling to Azure.
- **Fitted preprocessing inside the model**: prevents train/test leakage and guarantees the endpoint applies exactly the same transformations as training.
- **Quality gate before registration**: a model that is worse than the baseline, below the thresholds, or worse than the current registered version never reaches the registry, so it cannot be deployed by mistake.
- **Compute that scales to zero**: the cluster has `min_instances: 0`, so it only costs money while a job runs.

## Limitations

- Some features (`reassignment_count`, `reopen_count`, `sys_mod_count`, `n_events`) only reach their final value when an incident closes. The model therefore suits post-resolution analysis better than very early warning. Snapshots of these values at triage time would be needed for a true early-warning model.
- The dataset covers one organisation over one year, so the model may not transfer to other service desks without retraining.
- The no-regression check compares against the latest registered version, not against a model currently serving traffic.

## Reference

Amaral, C., Fantinato, M. and Peres, S. (2018). *Incident Management Process Enriched Event Log* [Dataset]. UCI Machine Learning Repository. Available at: https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log
