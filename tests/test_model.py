import mlflow.sklearn
import pytest

from src.components.data_preprocessing import TARGET
from src.components.features import FEATURES
from src.components.model_evaluation import compute_metrics, quality_gate
from src.components.model_trainer import MODEL_TYPES, build_pipeline


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_pipeline_trains_and_predicts_probabilities(model_table, model_type):
    X, y = model_table[FEATURES], model_table[TARGET]
    model = build_pipeline(model_type, n_estimators=20).fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_unknown_model_type_rejected():
    with pytest.raises(ValueError):
        build_pipeline("not_a_model")


def test_saved_model_reloads_with_same_predictions(model_table, tmp_path):
    X, y = model_table[FEATURES], model_table[TARGET]
    model = build_pipeline("logistic_regression").fit(X, y)
    mlflow.sklearn.save_model(model, str(tmp_path / "model"))
    reloaded = mlflow.sklearn.load_model(str(tmp_path / "model"))
    assert (reloaded.predict(X) == model.predict(X)).all()


def test_compute_metrics_perfect_predictions():
    metrics = compute_metrics([0, 1, 1, 0], [0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert metrics["accuracy"] == metrics["f1"] == metrics["roc_auc"] == 1.0


GOOD = {"accuracy": 0.85, "f1": 0.88, "roc_auc": 0.90}


def test_quality_gate_passes_good_model():
    gate = quality_gate(GOOD, 0.62, 0.75, 0.75, "roc_auc", previous_score=0.89, tolerance=0.005)
    assert gate["deploy_flag"] == 1


def test_quality_gate_blocks_regression():
    gate = quality_gate(GOOD, 0.62, 0.75, 0.75, "roc_auc", previous_score=0.95, tolerance=0.005)
    assert gate["deploy_flag"] == 0
    assert gate["checks"]["no_regression"] is False


def test_quality_gate_blocks_model_below_baseline():
    weak = {"accuracy": 0.60, "f1": 0.76, "roc_auc": 0.76}
    gate = quality_gate(weak, 0.62, 0.75, 0.75, "roc_auc", previous_score=None, tolerance=0.005)
    assert gate["checks"]["beats_baseline"] is False
    assert gate["deploy_flag"] == 0
