from src.components.data_preprocessing import LEAKAGE_AND_ID_COLUMNS, TARGET, split_data
from src.components.features import FEATURES


def test_one_row_per_incident(model_table):
    assert len(model_table) == 120


def test_incident_without_resolution_time_is_dropped(raw_event_log, model_table):
    assert "INC9999999" in set(raw_event_log["number"])
    assert len(model_table) == raw_event_log["number"].nunique() - 1


def test_no_missing_values(model_table):
    assert model_table.isna().sum().sum() == 0


def test_placeholder_values_removed(model_table):
    assert not (model_table.astype(str) == "?").any().any()


def test_leakage_and_identifier_columns_removed(model_table):
    assert not set(LEAKAGE_AND_ID_COLUMNS) & set(model_table.columns)


def test_all_model_features_present(model_table):
    assert set(FEATURES).issubset(model_table.columns)


def test_target_is_binary(model_table):
    assert set(model_table[TARGET].unique()).issubset({0, 1})


def test_sparse_columns_become_indicators(model_table):
    for col in ["has_caused_by", "has_vendor", "has_cmdb_ci", "has_rfc", "has_problem_id"]:
        assert set(model_table[col].unique()).issubset({0, 1})


def test_event_count_feature(model_table):
    assert (model_table["n_events"] == 3).all()


def test_stratified_split_keeps_class_balance(model_table):
    train, test = split_data(model_table, test_size=0.25, random_state=42)
    assert len(train) + len(test) == len(model_table)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.1
