"""Subgroup diagnostics by gender, age band and smoking history."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .metrics import binary_metrics, bootstrap_interval, wilson_interval


def age_band(age: pd.Series, edges: list) -> pd.Series:
    labels = [f"{low}-{high - 1}" for low, high in zip(edges[:-1], edges[1:], strict=True)]
    labels[-1] = f"{edges[-2]}+"
    return pd.cut(age, bins=edges, right=False, labels=labels).astype(str)


def groupings(frame: pd.DataFrame, cfg: dict) -> dict[str, pd.Series]:
    found = {}
    for column in ("gender", "smoking_history"):
        if column in frame:
            found[column] = frame[column].astype(str)
    if "age" in frame:
        found["age_band"] = age_band(frame["age"], cfg["subgroup"]["age_bins"])
    return found


def subgroup_metrics(frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, thresholds: np.ndarray,
                     cfg: dict) -> pd.DataFrame:
    settings = cfg["subgroup"]
    rows = []
    for grouping, values in groupings(frame, cfg).items():
        for level in sorted(values.unique()):
            mask = (values == level).to_numpy()
            for i, target in enumerate(cfg["data"]["target_columns"]):
                truth, score = y[mask, i], p[mask, i]
                positives = int(truth.sum())
                reliable = (mask.sum() >= settings["min_group_size"]
                            and positives >= settings["min_positives"]
                            and positives < mask.sum())
                row = {"grouping": grouping, "group": level, "target": target, "n": int(mask.sum()),
                       "positives": positives, "prevalence": float(truth.mean()),
                       "mean_predicted": float(score.mean()),
                       "flag": "" if reliable else "too small: performance metrics suppressed"}
                if reliable:
                    m = binary_metrics(truth, score, thresholds[i])
                    auc_low, auc_high = bootstrap_interval(truth, score, roc_auc_score,
                                                           settings["bootstrap"], cfg["seed"])
                    recall_low, recall_high = wilson_interval(m["tp"], positives)
                    row.update({"auroc": m["auroc"], "auroc_ci_low": auc_low,
                                "auroc_ci_high": auc_high,
                                "average_precision": m["average_precision"],
                                "recall": m["recall"], "recall_ci_low": recall_low,
                                "recall_ci_high": recall_high, "precision": m["precision"],
                                "specificity": m["specificity"], "brier": m["brier"],
                                "ece": m["ece"]})
                rows.append(row)
    return pd.DataFrame(rows)
