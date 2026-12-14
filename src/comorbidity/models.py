"""Estimator factories. One independent binary model per disease unless stated otherwise."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier

try:  # optional dependency
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - exercised only without xgboost
    XGBClassifier = None

BASE_MODELS = ("logistic_regression", "random_forest", "xgboost")


def boosting_backend() -> str:
    return "xgboost" if XGBClassifier is not None else "sklearn HistGradientBoostingClassifier"


def make_estimator(name: str, params: dict, seed: int, n_jobs: int = 1,
                   class_weight: bool = False, positive_ratio: float = 1.0):
    """``positive_ratio`` is negatives/positives in the rows used to fit."""
    weight = "balanced" if class_weight else None
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, class_weight=weight, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, class_weight=weight, **params)
    if name == "xgboost":
        if XGBClassifier is None:
            translated = {"max_iter": params.get("n_estimators", 200),
                          "max_depth": params.get("max_depth", 3),
                          "learning_rate": params.get("learning_rate", 0.1)}
            return HistGradientBoostingClassifier(random_state=seed, class_weight=weight, **translated)
        return XGBClassifier(random_state=seed, n_jobs=n_jobs, eval_metric="logloss",
                             tree_method="hist",
                             scale_pos_weight=positive_ratio if class_weight else 1.0, **params)
    raise ValueError(f"Unknown model: {name}")


def positive_ratio(y: np.ndarray) -> float:
    positives = float(np.sum(y))
    return (len(y) - positives) / positives if positives else 1.0


def make_multioutput(name: str, params: dict, seed: int, class_weight: bool) -> MultiOutputClassifier:
    # scale_pos_weight is shared by all outputs in this wrapper, so boosting is left unweighted.
    return MultiOutputClassifier(make_estimator(name, params, seed, 1, class_weight))


def make_chain(name: str, params: dict, seed: int, class_weight: bool, n_labels: int) -> ClassifierChain:
    """Label order follows the configuration. Out-of-fold predictions feed later links."""
    return ClassifierChain(make_estimator(name, params, seed, 1, class_weight),
                           order=list(range(n_labels)), cv=3, chain_method="predict_proba",
                           random_state=seed)


def positive_probabilities(model, matrix: np.ndarray) -> np.ndarray:
    """Return an ``(n_rows, n_labels)`` array of positive-class probabilities."""
    output = model.predict_proba(matrix)
    if isinstance(output, list):  # MultiOutputClassifier
        return np.column_stack([p[:, 1] for p in output])
    return np.asarray(output)


def one_vs_rest_probabilities(models: list, matrix: np.ndarray) -> np.ndarray:
    return np.column_stack([m.predict_proba(matrix)[:, 1] for m in models])


def oversample(matrix: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Training-only binary oversampling: SMOTE if imbalanced-learn exists, else random."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        rng = np.random.default_rng(seed)
        positives = np.flatnonzero(y == 1)
        extra = rng.choice(positives, size=int((y == 0).sum() - len(positives)), replace=True)
        index = np.concatenate([np.arange(len(y)), extra])
        return matrix[index], y[index], "random_oversampling"
    resampled, labels = SMOTE(random_state=seed).fit_resample(matrix, y)
    return resampled, labels, "smote"
