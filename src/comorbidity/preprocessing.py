"""Leakage-safe preprocessing. Always fit on training rows only."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric_steps, numeric),
                              ("cat", categorical_steps, categorical)])


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return [name.split("__", 1)[1] for name in preprocessor.get_feature_names_out()]


def source_feature(encoded: str, categorical: list[str]) -> str:
    for column in categorical:
        if encoded.startswith(column + "_"):
            return column
    return encoded


def feature_map(preprocessor: ColumnTransformer, categorical: list[str]) -> pd.DataFrame:
    names = feature_names(preprocessor)
    return pd.DataFrame({
        "position": range(len(names)),
        "encoded_feature": names,
        "source_column": [source_feature(n, categorical) for n in names],
    })


def leakage_audit(columns: list[str], cfg: dict) -> pd.DataFrame:
    data = cfg["data"]
    features = set(data["numeric_columns"] + data["categorical_columns"])
    rows = []
    for column in columns:
        if column in data["target_columns"]:
            used, reason = False, "Target label. Excluded from the inputs of every valid experiment."
        elif column in features:
            used, reason = True, "Predictor listed in the configuration."
            if column in ("HbA1c_level", "blood_glucose_level"):
                reason += (" Caution: glycaemic measures are used to diagnose diabetes, so their"
                           " link with that label is partly definitional. See the ablation table.")
        else:
            used, reason = False, "Not reviewed for inclusion."
        rows.append({"column": column, "used_as_input": used, "reason": reason})
    return pd.DataFrame(rows)
