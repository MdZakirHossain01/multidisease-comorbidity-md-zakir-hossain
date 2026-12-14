"""Schema and data quality validation."""

from __future__ import annotations

import pandas as pd

from .config import PipelineError

NUMERIC_RANGES = {"age": (0, 120), "bmi": (8, 100), "HbA1c_level": (2, 20),
                  "blood_glucose_level": (30, 700)}
KNOWN_CATEGORIES = {
    "gender": {"Female", "Male", "Other"},
    "smoking_history": {"never", "No Info", "former", "current", "not current", "ever"},
}


def validate(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Raise on unusable labels, otherwise return one report row per column."""
    targets = cfg["data"]["target_columns"]
    for target in targets:
        values = frame[target]
        if values.isna().any() or not set(values.unique()) <= {0, 1}:
            raise PipelineError(f"Target '{target}' must contain only 0 and 1 without missing values.")
    rows = []
    for column in frame.columns:
        series = frame[column]
        invalid, note = 0, ""
        if column in cfg["data"]["numeric_columns"]:
            if not pd.api.types.is_numeric_dtype(series):
                raise PipelineError(f"Column '{column}' must be numeric.")
            low, high = NUMERIC_RANGES.get(column, (float("-inf"), float("inf")))
            invalid = int(((series < low) | (series > high)).sum())
            note = f"allowed range {low}-{high}; observed {series.min():g}-{series.max():g}"
        elif column in cfg["data"]["categorical_columns"]:
            seen = set(series.dropna().astype(str).unique())
            unknown = seen - KNOWN_CATEGORIES.get(column, seen)
            invalid = int(series.astype(str).isin(unknown).sum())
            note = "values: " + "; ".join(sorted(seen))
        role = "target" if column in targets else "feature"
        rows.append({"column": column, "role": role, "dtype": str(series.dtype),
                     "missing": int(series.isna().sum()), "unique": int(series.nunique()),
                     "invalid_values": invalid, "note": note})
    return pd.DataFrame(rows)


def quality_summary(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    targets = cfg["data"]["target_columns"]
    features = [c for c in frame.columns if c not in targets]
    per_vector = frame.groupby(features, dropna=False)[targets].nunique()
    values = {
        "rows": len(frame),
        "missing_cells": int(frame.isna().sum().sum()),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "rows_sharing_a_feature_vector": int(frame.duplicated(features, keep=False).sum()),
        "feature_vectors_with_conflicting_labels": int((per_vector > 1).any(axis=1).sum()),
    }
    if "bmi" in frame:
        mode = frame["bmi"].mode().iloc[0]
        values["most_frequent_bmi_value"] = float(mode)
        values["rows_with_most_frequent_bmi"] = int((frame["bmi"] == mode).sum())
    if "smoking_history" in frame:
        values["smoking_history_no_info_rows"] = int((frame["smoking_history"] == "No Info").sum())
    return pd.DataFrame({"check": list(values), "value": list(values.values())})


def clean(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if cfg["data"].get("drop_exact_duplicates", True):
        frame = frame.drop_duplicates()
    return frame.reset_index(drop=True)
