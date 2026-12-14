"""Data audit, descriptive tables and exploratory figures."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import plots
from .io import load_dataset, write_table
from .schema import clean, quality_summary, validate

DESCRIPTIONS = {
    "gender": "Recorded gender category",
    "age": "Age in years",
    "smoking_history": "Smoking history category; 'No Info' means not recorded",
    "bmi": "Body mass index (kg/m2)",
    "HbA1c_level": "Glycated haemoglobin (%)",
    "blood_glucose_level": "Blood glucose (mg/dL)",
    "diabetes": "Diabetes label (1 = present)",
    "hypertension": "Hypertension label (1 = present)",
    "heart_disease": "Heart disease label (1 = present)",
}


def cooccurrence(frame: pd.DataFrame, targets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    prevalence, patterns = [], []
    for size in range(1, len(targets) + 1):
        for combo in itertools.combinations(targets, size):
            both = frame[list(combo)].all(axis=1)
            expected = float(np.prod([frame[t].mean() for t in combo]))
            prevalence.append({"labels": " + ".join(combo), "records": int(both.sum()),
                               "proportion": float(both.mean()),
                               "expected_if_independent": expected,
                               "lift": float(both.mean() / expected) if expected else float("nan")})
    for values in itertools.product((0, 1), repeat=len(targets)):
        mask = (frame[targets].to_numpy() == values).all(axis=1)
        patterns.append({**dict(zip(targets, values, strict=True)), "records": int(mask.sum()),
                         "proportion": float(mask.mean())})
    return pd.DataFrame(prevalence), pd.DataFrame(patterns)


def vif_table(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    matrix = frame[columns].to_numpy(dtype=float)
    matrix = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    inverse = np.linalg.pinv(matrix.T @ matrix / len(matrix))
    return pd.DataFrame({"feature": columns, "variance_inflation_factor": np.diag(inverse)})


def glycaemic_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Diabetes rate across the diagnostic glycaemic bands."""
    bands = [("HbA1c < 5.7", frame.HbA1c_level < 5.7),
             ("HbA1c 5.7 to 6.4", (frame.HbA1c_level >= 5.7) & (frame.HbA1c_level < 6.5)),
             ("HbA1c 6.5 to 6.9", (frame.HbA1c_level >= 6.5) & (frame.HbA1c_level < 7.0)),
             ("HbA1c >= 7.0", frame.HbA1c_level >= 7.0),
             ("glucose < 200", frame.blood_glucose_level < 200),
             ("glucose >= 200", frame.blood_glucose_level >= 200)]
    return pd.DataFrame([{"band": name, "records": int(mask.sum()),
                          "diabetes_records": int(frame.loc[mask, "diabetes"].sum()),
                          "diabetes_rate": float(frame.loc[mask, "diabetes"].mean())}
                         for name, mask in bands if mask.any()])


def run_eda(cfg: dict) -> None:
    raw, provenance = load_dataset(cfg)
    schema = validate(raw, cfg)
    frame = clean(raw, cfg)
    targets = cfg["data"]["target_columns"]
    provenance["rows_after_cleaning"] = len(frame)

    write_table(cfg, pd.DataFrame({"field": list(provenance), "value": list(provenance.values())}),
                "provenance")
    write_table(cfg, schema, "schema_report")
    write_table(cfg, pd.DataFrame(
        [{"column": c, "role": "target" if c in targets else "feature",
          "dtype": str(raw[c].dtype), "description": DESCRIPTIONS.get(c, ""),
          "example": raw[c].iloc[0]} for c in raw.columns]), "data_dictionary")
    write_table(cfg, quality_summary(raw, cfg), "missingness_and_duplicates")
    write_table(cfg, pd.DataFrame(
        [{"target": t, "records": len(frame), "positives_raw": int(raw[t].sum()),
          "prevalence_raw": float(raw[t].mean()), "positives": int(frame[t].sum()),
          "prevalence": float(frame[t].mean())} for t in targets]), "target_prevalence")
    combos, patterns = cooccurrence(frame, targets)
    write_table(cfg, combos, "cooccurrence_matrix")
    write_table(cfg, patterns, "comorbidity_patterns")

    numeric = cfg["data"]["numeric_columns"]
    correlation = frame[numeric + targets].corr()
    write_table(cfg, correlation.reset_index().rename(columns={"index": "variable"}), "correlation")
    write_table(cfg, vif_table(frame, numeric), "multicollinearity_vif")
    write_table(cfg, glycaemic_table(frame), "glycaemic_thresholds")
    plots.eda_figures(cfg, frame)
    print(f"EDA complete: {len(raw):,} rows read, {len(frame):,} after cleaning.")
