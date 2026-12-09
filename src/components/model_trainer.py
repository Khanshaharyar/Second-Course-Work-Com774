"""Train the SLA breach classifier and save it as an MLflow model."""

import argparse
import json
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.components.data_preprocessing import TARGET
from src.components.features import FEATURES, build_preprocessor
from src.logger import get_logger

logger = get_logger(__name__)

SRC_DIR = Path(__file__).resolve().parents[1]
MODEL_TYPES = ("logistic_regression", "random_forest", "gradient_boosting")
# Imported by the Azure ML no-code MLflow scoring script on managed online endpoints
SERVING_REQUIREMENTS = ["azureml-ai-monitoring==1.0.0"]


def build_classifier(model_type: str, c: float = 1.0, n_estimators: int = 200, max_depth: int = 0,
                     learning_rate: float = 0.1, random_state: int = 42):
    depth = max_depth if max_depth > 0 else None
    if model_type == "logistic_regression":
        return LogisticRegression(C=c, max_iter=2000, random_state=random_state)
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=n_estimators, max_depth=depth, min_samples_leaf=2,
            n_jobs=-1, random_state=random_state,
        )
    if model_type == "gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=learning_rate, max_iter=n_estimators, max_depth=depth,
            random_state=random_state,
        )
    raise ValueError(f"Unknown model_type '{model_type}', expected one of {MODEL_TYPES}")


def build_pipeline(model_type: str, **hyperparameters) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", build_classifier(model_type, **hyperparameters)),
    ])


def load_split(data_dir: str, name: str):
    df = pd.read_csv(Path(data_dir) / f"{name}.csv")
    return df[FEATURES], df[TARGET].astype(int)


def cross_validate_pipeline(pipeline: Pipeline, X, y, folds: int, random_state: int) -> dict:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=1)
    results = {}
    for metric in ("accuracy", "f1", "roc_auc"):
        values = scores[f"test_{metric}"]
        results[f"cv_{metric}_mean"] = float(values.mean())
        results[f"cv_{metric}_std"] = float(values.std())
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SLA breach classifier")
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--model_output", required=True)
    parser.add_argument("--model_type", default="logistic_regression", choices=MODEL_TYPES)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--cv_folds", type=int, default=5)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    hyperparameters = {
        "c": args.c, "n_estimators": args.n_estimators, "max_depth": args.max_depth,
        "learning_rate": args.learning_rate, "random_state": args.random_state,
    }
    X_train, y_train = load_split(args.train_data, "train")
    logger.info("Training %s on %d incidents", args.model_type, len(X_train))

    with mlflow.start_run():
        mlflow.log_params({"model_type": args.model_type, "cv_folds": args.cv_folds, **hyperparameters})

        pipeline = build_pipeline(args.model_type, **hyperparameters)
        cv_results = cross_validate_pipeline(pipeline, X_train, y_train, args.cv_folds, args.random_state)
        mlflow.log_metrics(cv_results)
        logger.info("Cross-validation: %s", json.dumps(cv_results, indent=2))

        pipeline.fit(X_train, y_train)
        signature = infer_signature(X_train.head(100), pipeline.predict(X_train.head(100)))

        output = Path(args.model_output)
        if output.exists() and any(output.iterdir()):
            shutil.rmtree(output)
        mlflow.sklearn.save_model(
            pipeline, path=str(output), signature=signature, code_paths=[str(SRC_DIR)],
            extra_pip_requirements=SERVING_REQUIREMENTS,
        )
        logger.info("Model saved to %s", output)


if __name__ == "__main__":
    main()
