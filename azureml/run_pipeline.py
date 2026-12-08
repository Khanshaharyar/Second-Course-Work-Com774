"""Submit the Azure ML pipeline job from a laptop with the Azure ML Python SDK.

Sign-in happens in the browser, so the Azure CLI is not needed. The workspace
is read from the config.json downloaded from the workspace page in the portal.

Usage (from the repository root):
    python azureml/run_pipeline.py --model_type logistic_regression
    python azureml/run_pipeline.py --model_type random_forest
    python azureml/run_pipeline.py --model_type gradient_boosting --max_depth 6
    python azureml/run_pipeline.py --register_components
"""

import argparse
from pathlib import Path

from azure.ai.ml import MLClient, load_component, load_job
from azure.identity import InteractiveBrowserCredential

AZUREML_DIR = Path(__file__).resolve().parent
REPO_ROOT = AZUREML_DIR.parent
COMPONENTS = ["prep_data", "train_model", "evaluate_model", "register_model"]
MODEL_TYPES = ["logistic_regression", "random_forest", "gradient_boosting"]


def get_client(config_path: str, tenant_id: str) -> MLClient:
    credential = InteractiveBrowserCredential(tenant_id=tenant_id) if tenant_id else InteractiveBrowserCredential()
    return MLClient.from_config(credential=credential, path=config_path)


def register_components(ml_client: MLClient, version: str) -> None:
    for name in COMPONENTS:
        component = load_component(source=AZUREML_DIR / "components" / f"{name}.yml")
        component.version = version
        registered = ml_client.components.create_or_update(component)
        print(f"Registered component {registered.name} version {registered.version}")


def submit_pipeline(ml_client: MLClient, args) -> None:
    overrides = [
        {"inputs.model_type": args.model_type},
        {"inputs.c": args.c},
        {"inputs.n_estimators": args.n_estimators},
        {"inputs.max_depth": args.max_depth},
        {"inputs.learning_rate": args.learning_rate},
        {"inputs.raw_data.path": f"azureml:incident-event-log:{args.data_version}"},
    ]
    job = load_job(source=AZUREML_DIR / "pipeline.yml", params_override=overrides)
    job.display_name = f"incident-sla-{args.model_type}"
    submitted = ml_client.jobs.create_or_update(job)
    print(f"Submitted pipeline job: {submitted.name}")
    print(f"Open in Studio: {submitted.studio_url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit the incident SLA pipeline to Azure ML")
    parser.add_argument("--config", default=str(REPO_ROOT / "config.json"))
    parser.add_argument("--tenant_id", default="")
    parser.add_argument("--model_type", default="logistic_regression", choices=MODEL_TYPES)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--data_version", default="1")
    parser.add_argument("--register_components", action="store_true")
    parser.add_argument("--component_version", default="1")
    args = parser.parse_args()

    ml_client = get_client(args.config, args.tenant_id)
    print(f"Workspace: {ml_client.workspace_name} (resource group {ml_client.resource_group_name})")

    if args.register_components:
        register_components(ml_client, args.component_version)
    else:
        submit_pipeline(ml_client, args)


if __name__ == "__main__":
    main()
