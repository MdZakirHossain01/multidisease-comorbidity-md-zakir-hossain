"""Per-label and multi-label metrics with explicit handling of undefined values."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    hamming_loss,
    jaccard_score,
    label_ranking_average_precision_score,
    roc_auc_score,
)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    index = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(total)


def confusion(y: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    y, predicted = np.asarray(y).astype(bool), np.asarray(predicted).astype(bool)
    return {"tn": int((~y & ~predicted).sum()), "fp": int((~y & predicted).sum()),
            "fn": int((y & ~predicted).sum()), "tp": int((y & predicted).sum())}


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Metrics for one label. Undefined values are NaN and explained in ``undefined``."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    predicted = p >= threshold
    c = confusion(y, predicted)
    reasons: list[str] = []

    def ratio(numerator: int, denominator: int, name: str, why: str) -> float:
        if denominator:
            return numerator / denominator
        reasons.append(f"{name}: {why}")
        return float("nan")

    precision = ratio(c["tp"], c["tp"] + c["fp"], "precision", "no positive predictions")
    recall = ratio(c["tp"], c["tp"] + c["fn"], "recall", "no positive cases")
    specificity = ratio(c["tn"], c["tn"] + c["fp"], "specificity", "no negative cases")
    f1 = ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"], "f1", "no positives at all")
    two_classes = len(np.unique(y)) == 2
    if not two_classes:
        reasons.append("auroc: only one class present")
    if not y.any():
        reasons.append("average_precision: no positive cases")
    return {
        "n": len(y), "positives": int(y.sum()), "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(y, p)) if two_classes else float("nan"),
        "average_precision": float(average_precision_score(y, p)) if y.any() else float("nan"),
        "precision": precision, "recall": recall, "specificity": specificity, "f1": f1,
        "balanced_accuracy": float((recall + specificity) / 2),
        "brier": float(brier_score_loss(y, p, pos_label=1)),
        "ece": expected_calibration_error(y, p),
        **c,
        "undefined": "; ".join(reasons),
    }


def multilabel_metrics(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    predicted = (p >= np.asarray(thresholds)).astype(int)
    return {
        "hamming_loss": float(hamming_loss(y, predicted)),
        "exact_match_accuracy": float((y == predicted).all(axis=1).mean()),
        "jaccard_micro": float(jaccard_score(y, predicted, average="micro", zero_division=0)),
        "jaccard_macro": float(jaccard_score(y, predicted, average="macro", zero_division=0)),
        "lrap_all_rows": float(label_ranking_average_precision_score(y, p)),
        "lrap_rows_with_a_label": (
            float(label_ranking_average_precision_score(y[y.any(axis=1)], p[y.any(axis=1)]))
            if y.any() else float("nan")),
        "all_negative_exact_match": float((~y.astype(bool)).all(axis=1).mean()),
    }


def bootstrap_interval(y: np.ndarray, p: np.ndarray, metric, n_boot: int, seed: int,
                       alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval. Resamples without both classes are skipped."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(y), len(y))
        if len(np.unique(y[index])) == 2:
            values.append(metric(y[index], p[index]))
    if not values:
        return float("nan"), float("nan")
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def wilson_interval(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    if total == 0:
        return float("nan"), float("nan")
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * np.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))
