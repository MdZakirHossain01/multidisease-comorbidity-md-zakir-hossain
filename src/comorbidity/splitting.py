"""Deterministic grouped, stratified multi-label splitting.

``iterative-stratification`` is not a dependency. The documented fallback stratifies on the
label combination and keeps every identical feature vector in one partition, so the same
feature vector never appears in both training and evaluation data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def feature_groups(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return frame.groupby(features, dropna=False, sort=True).ngroup().to_numpy()


def allocate(labels: np.ndarray, groups: np.ndarray, fractions: list[float], seed: int) -> np.ndarray:
    """Assign each row a partition number so that groups stay whole.

    Groups are stratified on the union of their labels. Within a stratum they are shuffled and
    each goes to the partition that is furthest below its row quota.
    """
    labels = np.asarray(labels, dtype=int)
    codes = labels @ (1 << np.arange(labels.shape[1]))
    table = pd.DataFrame({"group": groups, "code": codes})
    union = table.groupby("group", sort=True)["code"].agg(lambda s: int(np.bitwise_or.reduce(s.to_numpy())))
    sizes = table.groupby("group", sort=True).size()
    rng = np.random.default_rng(seed)
    shares = np.asarray(fractions, dtype=float) / np.sum(fractions)
    part_of_group: dict = {}
    for stratum in sorted(union.unique()):
        members = union.index[union == stratum].to_numpy()
        members = members[rng.permutation(len(members))]
        counts = sizes.loc[members].to_numpy()
        quota = shares * counts.sum()
        filled = np.zeros(len(shares))
        for group, size in zip(members, counts, strict=True):
            part = int(np.argmax((quota - filled) / shares))
            filled[part] += size
            part_of_group[group] = part
    return pd.Series(groups).map(part_of_group).to_numpy()


def split_dataset(frame: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    data, split = cfg["data"], cfg["split"]
    groups = feature_groups(frame, data["numeric_columns"] + data["categorical_columns"])
    test, val = split["test_size"], split["validation_size"]
    part = allocate(frame[data["target_columns"]].to_numpy(), groups,
                    [1 - test - val, val, test], cfg["seed"])
    return {name: np.flatnonzero(part == i) for i, name in enumerate(("train", "validation", "test"))}


def cv_folds(frame: pd.DataFrame, cfg: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped stratified folds over the rows of ``frame`` (pass training rows only)."""
    data = cfg["data"]
    k = cfg["split"]["cv_folds"]
    groups = feature_groups(frame, data["numeric_columns"] + data["categorical_columns"])
    part = allocate(frame[data["target_columns"]].to_numpy(), groups, [1.0] * k, cfg["seed"] + 1)
    return [(np.flatnonzero(part != i), np.flatnonzero(part == i)) for i in range(k)]


def prevalence_table(frame: pd.DataFrame, parts: dict, targets: list[str]) -> pd.DataFrame:
    rows = []
    for name, index in parts.items():
        subset = frame.iloc[index]
        row = {"split": name, "rows": len(subset)}
        for target in targets:
            row[f"{target}_positives"] = int(subset[target].sum())
            row[f"{target}_prevalence"] = float(subset[target].mean())
        rows.append(row)
    return pd.DataFrame(rows)
