"""Grid search with grouped stratified cross-validation inside the training partition."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .models import make_estimator, positive_ratio
from .preprocessing import make_preprocessor

SCORERS = {"average_precision": average_precision_score, "roc_auc": roc_auc_score}


def expand_grid(grid: dict) -> list[dict]:
    keys = sorted(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*(grid[k] for k in keys))]


def encode_folds(features: pd.DataFrame, folds: list, numeric: list, categorical: list) -> list:
    """Fit a preprocessor per fold on that fold's training rows only."""
    encoded = []
    for train_index, held_index in folds:
        pre = make_preprocessor(numeric, categorical)
        encoded.append((pre.fit_transform(features.iloc[train_index]),
                        pre.transform(features.iloc[held_index]), train_index, held_index))
    return encoded


def cross_validate(name: str, params: dict, encoded: list, y: np.ndarray, cfg: dict) -> np.ndarray:
    scorer = SCORERS[cfg["tuning"]["scoring"]]
    weighted = cfg["imbalance"]["strategy"] == "class_weight"
    scores = []
    for x_train, x_held, train_index, held_index in encoded:
        model = make_estimator(name, params, cfg["seed"], cfg.get("n_jobs", 1), weighted,
                               positive_ratio(y[train_index]))
        model.fit(x_train, y[train_index])
        scores.append(scorer(y[held_index], model.predict_proba(x_held)[:, 1]))
    return np.asarray(scores)


def grid_search(name: str, encoded: list, y: np.ndarray, cfg: dict) -> tuple[dict, list[dict]]:
    """Return the best parameters and one summary row per candidate."""
    rows = []
    for params in expand_grid(cfg["tuning"]["grids"][name]):
        scores = cross_validate(name, params, encoded, y, cfg)
        rows.append({"params": params, "mean": float(scores.mean()), "std": float(scores.std(ddof=1))})
    best = max(rows, key=lambda row: row["mean"])
    return best["params"], rows
