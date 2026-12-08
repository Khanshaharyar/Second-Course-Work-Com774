"""Evaluate a trained model on the hold-out test set and apply the quality gate.

The gate decides whether the model may be registered:
  1. it must beat a majority-class baseline,
  2. it must reach the minimum F1 and ROC AUC thresholds,
  3. it must not regress against the latest registered model (Azure ML only).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from src.components.model_trainer import load_split
from src.logger import get_logger

logger = get_logger(__name__)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def baseline_accuracy(X_train, y_train, X_test, y_test) -> float:
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    return float(accuracy_score(y_test, dummy.predict(X_test)))


def latest_registered_score(model_name: str, metric: str):
    if not model_name:
        return None
    try:
        versions = MlflowClient().search_model_versions(f"name='{model_name}'")
    except Exception as error:  # registry not available or model not registered yet
        logger.info("No registered model found for '%s' (%s)", model_name, error)
        return None
    if not versions:
        return None
    latest = max(versions, key=lambda v: int(v.version))
    value = (latest.tags or {}).get(metric)
    logger.info("Latest registered %s v%s has %s=%s", model_name, latest.version, metric, value)
    return float(value) if value is not None else None


def quality_gate(metrics: dict, baseline_acc: float, min_f1: float, min_roc_auc: float,
                 primary_metric: str, previous_score, tolerance: float) -> dict:
    checks = {
        "beats_baseline": metrics["accuracy"] > baseline_acc,
        "meets_min_f1": metrics["f1"] >= min_f1,
        "meets_min_roc_auc": metrics["roc_auc"] >= min_roc_auc,
        "no_regression": previous_score is None or metrics[primary_metric] >= previous_score - tolerance,
    }
    return {
        "checks": checks,
        "previous_registered_score": previous_score,
        "primary_metric": primary_metric,
        "deploy_flag": int(all(checks.values())),
    }


def save_plots(model, X_test, y_test, output_dir: Path) -> list:
    paths = []
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["Within SLA", "Exceeded SLA"], cmap="Blues", ax=ax
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    paths.append(output_dir / "confusion_matrix.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_title("ROC curve (test set)")
    fig.tight_layout()
    paths.append(output_dir / "roc_curve.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the model and apply the quality gate")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--min_f1", type=float, default=0.85)
    parser.add_argument("--min_roc_auc", type=float, default=0.90)
    parser.add_argument("--primary_metric", default="roc_auc", choices=["f1", "roc_auc", "accuracy"])
    parser.add_argument("--tolerance", type=float, default=0.005)
    parser.add_argument("--model_name", default="")
    args = parser.parse_args()

    model = mlflow.sklearn.load_model(args.model_dir)
    X_train, y_train = load_split(args.data_dir, "train")
    X_test, y_test = load_split(args.data_dir, "test")

    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_score)
    metrics["baseline_accuracy"] = baseline_accuracy(X_train, y_train, X_test, y_test)

    previous = latest_registered_score(args.model_name, args.primary_metric)
    gate = quality_gate(metrics, metrics["baseline_accuracy"], args.min_f1, args.min_roc_auc,
                        args.primary_metric, previous, args.tolerance)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output_dir / "quality_gate.json").write_text(json.dumps(gate, indent=2))
    plots = save_plots(model, X_test, y_test, output_dir)

    with mlflow.start_run():
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_metric("deploy_flag", gate["deploy_flag"])
        for path in plots:
            mlflow.log_artifact(str(path))
        mlflow.log_dict(gate, "quality_gate.json")

    logger.info("Test metrics: %s", json.dumps(metrics, indent=2))
    logger.info("Quality gate: %s", json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
