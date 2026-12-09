"""Deploy a registered model to a managed online endpoint, test it, or delete it.

Uses the same browser sign-in and config.json as run_pipeline.py.

Usage (from the repository root):
    python azureml/deploy.py deploy
    python azureml/deploy.py deploy --model_version 2
    python azureml/deploy.py test --endpoint_name <name>
    python azureml/deploy.py logs --endpoint_name <name>
    python azureml/deploy.py delete --endpoint_name <name>
"""

import argparse
import random
from pathlib import Path

from azure.ai.ml import load_online_deployment, load_online_endpoint

from run_pipeline import REPO_ROOT, get_client

AZUREML_DIR = Path(__file__).resolve().parent


def deploy(ml_client, args) -> None:
    version = args.model_version or ml_client.models.get(name=args.model_name, label="latest").version
    endpoint_name = args.endpoint_name or f"incident-sla-{random.randint(10000, 99999)}"
    print(f"Deploying {args.model_name} version {version} to endpoint {endpoint_name}")

    endpoint = load_online_endpoint(source=AZUREML_DIR / "endpoint.yml")
    endpoint.name = endpoint_name
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    print("Endpoint created")

    deployment = load_online_deployment(source=AZUREML_DIR / "deployment.yml")
    deployment.endpoint_name = endpoint_name
    deployment.model = f"azureml:{args.model_name}:{version}"
    deployment.instance_type = args.instance_type
    ml_client.online_deployments.begin_create_or_update(deployment).result()
    print(f"Deployment {deployment.name} created")

    endpoint = ml_client.online_endpoints.get(endpoint_name)
    endpoint.traffic = {deployment.name: 100}
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    print(f"Endpoint {endpoint_name} is live: {endpoint.scoring_uri}")
    print(f"Test it with: python azureml/deploy.py test --endpoint_name {endpoint_name}")


def test(ml_client, args) -> None:
    response = ml_client.online_endpoints.invoke(
        endpoint_name=args.endpoint_name, request_file=str(args.request_file)
    )
    print(f"Request: {args.request_file}")
    print(f"Predictions (1 = will exceed SLA): {response}")


def logs(ml_client, args) -> None:
    for container in ("inference-server", "storage-initializer"):
        print(f"===== {container} =====")
        print(ml_client.online_deployments.get_logs(
            name=args.deployment_name, endpoint_name=args.endpoint_name,
            lines=args.lines, container_type=container,
        ))


def delete(ml_client, args) -> None:
    ml_client.online_endpoints.begin_delete(name=args.endpoint_name).result()
    print(f"Endpoint {args.endpoint_name} deleted")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy, test, inspect or delete the SLA model endpoint")
    parser.add_argument("action", choices=["deploy", "test", "logs", "delete"])
    parser.add_argument("--endpoint_name", default="")
    parser.add_argument("--model_name", default="incident-sla-model")
    parser.add_argument("--model_version", default="")
    parser.add_argument("--instance_type", default="Standard_F4s_v2")
    parser.add_argument("--deployment_name", default="blue")
    parser.add_argument("--lines", type=int, default=150)
    parser.add_argument("--request_file", default=AZUREML_DIR / "sample_request.json", type=Path)
    parser.add_argument("--config", default=str(REPO_ROOT / "config.json"))
    parser.add_argument("--tenant_id", default="")
    args = parser.parse_args()

    if args.action in ("test", "logs", "delete") and not args.endpoint_name:
        parser.error(f"{args.action} needs --endpoint_name")

    ml_client = get_client(args.config, args.tenant_id)
    {"deploy": deploy, "test": test, "logs": logs, "delete": delete}[args.action](ml_client, args)


if __name__ == "__main__":
    main()
