"""Register the model in the Azure ML model registry if it passed the quality gate."""

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import get_model_info

from src.components.model_trainer import SERVING_REQUIREMENTS
from src.logger import get_logger

logger = get_logger(__name__)

SRC_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Register the model when the quality gate passes")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--evaluation_dir", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--model_type", default="")
    args = parser.parse_args()

    evaluation = Path(args.evaluation_dir)
    gate = json.loads((evaluation / "quality_gate.json").read_text())
    metrics = json.loads((evaluation / "metrics.json").read_text())

    with mlflow.start_run() as run:
        mlflow.log_metric("deploy_flag", gate["deploy_flag"])
        if not gate["deploy_flag"]:
            failed = [name for name, passed in gate["checks"].items() if not passed]
            logger.warning("Quality gate failed (%s). Model not registered.", ", ".join(failed))
            return

        model = mlflow.sklearn.load_model(args.model_dir)
        mlflow.sklearn.log_model(
            model, artifact_path="model", code_paths=[str(SRC_DIR)],
            signature=get_model_info(args.model_dir).signature,
            extra_pip_requirements=SERVING_REQUIREMENTS,
        )

        tags = {name: f"{value:.4f}" for name, value in metrics.items()}
        tags["model_type"] = args.model_type
        registered = mlflow.register_model(f"runs:/{run.info.run_id}/model", args.model_name, tags=tags)
        logger.info("Registered %s version %s", registered.name, registered.version)


if __name__ == "__main__":
    main()
