"""Fitted feature transformations, packaged inside the model pipeline.

This module is shipped with the MLflow model (code_paths), so it must only
depend on numpy, pandas and scikit-learn.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HIGH_CARDINALITY = [
    "caller_id", "opened_by", "location", "category", "subcategory",
    "u_symptom", "assignment_group", "assigned_to",
]
LOW_CARDINALITY = ["contact_type", "notify"]
SCALED = [
    "reassignment_count", "reopen_count", "sys_mod_count", "n_events", "mods_per_event",
    "creation_lag_hours", "open_hour", "open_month", "open_dayofweek", "severity_score",
    "impact_num", "urgency_num", "priority_num",
]
PASSTHROUGH = [
    "knowledge", "u_priority_confirmation", "has_caused_by", "has_vendor", "has_cmdb_ci",
    "has_rfc", "has_problem_id", "is_weekend", "is_business_hours", "hour_sin", "hour_cos",
    "creation_info_missing", "reassigned", "was_reopened",
]
FEATURES = HIGH_CARDINALITY + LOW_CARDINALITY + SCALED + PASSTHROUGH


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category with its share of the training data (unseen -> 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.frequencies_ = {
            col: X[col].astype(str).value_counts(normalize=True).to_dict() for col in self.columns_
        }
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        encoded = [
            X[col].astype(str).map(self.frequencies_[col]).fillna(0.0).astype(float).to_numpy()
            for col in self.columns_
        ]
        return np.column_stack(encoded)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{col}_freq" for col in self.columns_])


def build_preprocessor() -> ColumnTransformer:
    frequency = Pipeline([("encode", FrequencyEncoder()), ("scale", StandardScaler())])
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("frequency", frequency, HIGH_CARDINALITY),
            ("onehot", onehot, LOW_CARDINALITY),
            ("scale", StandardScaler(), SCALED),
            ("passthrough", "passthrough", PASSTHROUGH),
        ],
        remainder="drop",
    )
