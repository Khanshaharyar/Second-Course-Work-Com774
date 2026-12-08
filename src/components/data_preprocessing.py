"""Clean the raw event log and build one row per incident (CW1 data pipeline).

Steps that learn from data (frequency encoding, one-hot encoding, scaling)
are not done here. They live inside the model pipeline in features.py so
they are fitted on the training split only and shipped with the model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.logger import get_logger

logger = get_logger(__name__)

TARGET = "exceeded_sla"

DATE_COLUMNS = ["opened_at", "sys_created_at", "sys_updated_at", "resolved_at", "closed_at"]
BOOL_COLUMNS = ["active", "made_sla", "knowledge", "u_priority_confirmation"]
SPARSE_COLUMNS = ["caused_by", "vendor", "cmdb_ci", "rfc", "problem_id"]
SEVERITY_COLUMNS = ["impact", "urgency", "priority"]

LEAKAGE_AND_ID_COLUMNS = [
    "number", "incident_state", "active", "made_sla", "sys_created_by", "sys_updated_by",
    "opened_at", "sys_created_at", "sys_updated_at", "resolved_at", "closed_at",
    "resolved_by", "closed_code", "resolution_hours", "impact", "urgency", "priority",
]


def standardise_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df.replace("?", np.nan)


def to_bool_int(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(int)
    return series.astype(str).str.strip().str.lower().map({"true": 1, "false": 0}).fillna(0).astype(int)


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], format="%d/%m/%Y %H:%M", errors="coerce")
    for col in BOOL_COLUMNS:
        df[col] = to_bool_int(df[col])
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in SPARSE_COLUMNS:
        df[f"has_{col}"] = df[col].notna().astype(int)
    df = df.drop(columns=SPARSE_COLUMNS)
    df = df.dropna(subset=["opened_at", "resolved_at", "closed_at"])
    text_cols = df.select_dtypes(include="object").columns
    df[text_cols] = df[text_cols].fillna("Unknown")
    return df


def collapse_to_incidents(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    df["n_events"] = df["number"].map(df["number"].value_counts())
    df = df.sort_values(["number", "sys_updated_at", "sys_mod_count"])
    return df.drop_duplicates(subset="number", keep="last").reset_index(drop=True)


def remove_inconsistent(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["resolution_hours"] = (df["resolved_at"] - df["opened_at"]).dt.total_seconds() / 3600
    valid = (df["resolution_hours"] >= 0) & (df["closed_at"] >= df["resolved_at"])
    return df[valid].reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["open_hour"] = df["opened_at"].dt.hour
    df["open_dayofweek"] = df["opened_at"].dt.dayofweek
    df["open_month"] = df["opened_at"].dt.month
    df["is_weekend"] = (df["open_dayofweek"] >= 5).astype(int)
    df["is_business_hours"] = df["open_hour"].between(9, 17).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["open_hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["open_hour"] / 24)

    lag = (df["sys_created_at"] - df["opened_at"]).dt.total_seconds() / 3600
    df["creation_info_missing"] = lag.isna().astype(int)
    df["creation_lag_hours"] = lag.clip(lower=0).fillna(0.0)

    for col in SEVERITY_COLUMNS:
        df[f"{col}_num"] = df[col].astype(str).str.extract(r"(\d+)")[0].fillna(3).astype(int)
    df["severity_score"] = df["impact_num"] + df["urgency_num"]

    df["reassigned"] = (df["reassignment_count"] > 0).astype(int)
    df["was_reopened"] = (df["reopen_count"] > 0).astype(int)
    df["mods_per_event"] = df["sys_mod_count"] / df["n_events"]

    df[TARGET] = df["made_sla"].astype(int)
    return df


def build_model_table(raw: pd.DataFrame) -> pd.DataFrame:
    df = standardise_text(raw)
    df = fix_types(df)
    df = handle_missing(df)
    df = collapse_to_incidents(df)
    df = remove_inconsistent(df)
    df = engineer_features(df)
    return df.drop(columns=[c for c in LEAKAGE_AND_ID_COLUMNS if c in df.columns])


def split_data(model_df: pd.DataFrame, test_size: float, random_state: int):
    return train_test_split(
        model_df, test_size=test_size, random_state=random_state, stratify=model_df[TARGET]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the event log and split into train/test")
    parser.add_argument("--raw_data", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    raw = pd.read_csv(args.raw_data)
    logger.info("Raw event log: %d rows, %d columns", *raw.shape)

    model_df = build_model_table(raw)
    train_df, test_df = split_data(model_df, args.test_size, args.random_state)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    summary = {
        "raw_rows": int(raw.shape[0]),
        "incidents": int(model_df.shape[0]),
        "features": int(model_df.shape[1] - 1),
        "train_rows": int(train_df.shape[0]),
        "test_rows": int(test_df.shape[0]),
        "positive_rate": round(float(model_df[TARGET].mean()), 4),
        "missing_values": int(model_df.isna().sum().sum()),
    }
    (output_dir / "data_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Data summary: %s", summary)


if __name__ == "__main__":
    main()
