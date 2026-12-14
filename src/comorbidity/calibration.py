"""Probability calibration fitted on the validation partition only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPSILON = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPSILON, 1 - EPSILON)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Calibrator:
    def __init__(self, method: str = "sigmoid"):
        if method not in ("sigmoid", "isotonic"):
            raise ValueError("method must be 'sigmoid' or 'isotonic'")
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> Calibrator:
        if self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p), y)
        else:
            self.model_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        if self.method == "sigmoid":
            return self.model_.predict_proba(_logit(p))[:, 1]
        return np.asarray(self.model_.predict(np.asarray(p, float)))


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold with the highest F1. Use validation data, never test data."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    order = np.argsort(-p, kind="stable")
    ranked, truth = p[order], y[order]
    tp = np.cumsum(truth)
    f1 = 2 * tp / (np.arange(1, len(y) + 1) + y.sum())
    boundary = np.append(ranked[1:] != ranked[:-1], True)  # keep ties together
    best = int(np.flatnonzero(boundary)[np.argmax(f1[boundary])])
    return float(ranked[best])


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    index = np.minimum((p * bins).astype(int), bins - 1)
    rows = [{"bin_low": b / bins, "bin_high": (b + 1) / bins, "count": int((index == b).sum()),
             "mean_predicted": float(p[index == b].mean()), "observed_rate": float(y[index == b].mean())}
            for b in range(bins) if (index == b).any()]
    return pd.DataFrame(rows)
