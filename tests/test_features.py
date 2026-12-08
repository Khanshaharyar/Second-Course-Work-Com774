import numpy as np
import pandas as pd

from src.components.features import FEATURES, FrequencyEncoder, build_preprocessor


def test_frequency_encoder_learns_shares():
    train = pd.DataFrame({"group": ["a", "a", "b", "c"]})
    encoded = FrequencyEncoder().fit(train).transform(train)
    assert np.allclose(encoded[:, 0], [0.5, 0.5, 0.25, 0.25])


def test_frequency_encoder_unseen_category_is_zero():
    encoder = FrequencyEncoder().fit(pd.DataFrame({"group": ["a", "b"]}))
    encoded = encoder.transform(pd.DataFrame({"group": ["z"]}))
    assert encoded[0, 0] == 0.0


def test_preprocessor_output_is_numeric_and_complete(model_table):
    output = build_preprocessor().fit_transform(model_table[FEATURES])
    assert output.shape[0] == len(model_table)
    assert np.issubdtype(output.dtype, np.number)
    assert not np.isnan(output).any()


def test_preprocessor_handles_unseen_categories(model_table):
    preprocessor = build_preprocessor().fit(model_table[FEATURES])
    new_rows = model_table[FEATURES].head(2).copy()
    new_rows["caller_id"] = "Caller never seen"
    new_rows["contact_type"] = "Self-service portal"
    output = preprocessor.transform(new_rows)
    assert not np.isnan(output).any()
