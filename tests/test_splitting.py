import numpy as np
import pandas as pd

from comorbidity.splitting import cv_folds, feature_groups, prevalence_table, split_dataset

FEATURES = ["age", "bmi", "HbA1c_level", "blood_glucose_level", "gender", "smoking_history"]


def test_split_is_deterministic_complete_and_disjoint(cfg, frame):
    first, second = split_dataset(frame, cfg), split_dataset(frame, cfg)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    joined = np.concatenate(list(first.values()))
    assert sorted(joined) == list(range(len(frame)))
    assert abs(len(first["test"]) / len(frame) - 0.2) < 0.02


def test_another_seed_gives_another_split(cfg, frame):
    first = split_dataset(frame, cfg)["test"]
    cfg["seed"] = 7
    assert not np.array_equal(first, split_dataset(frame, cfg)["test"])


def test_identical_feature_vectors_stay_together(cfg, frame):
    repeated = pd.concat([frame, frame.head(150)], ignore_index=True)
    parts = split_dataset(repeated, cfg)
    groups = feature_groups(repeated, FEATURES)
    sets = [set(groups[index]) for index in parts.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    for train_index, held_index in cv_folds(repeated, cfg):
        assert not set(groups[train_index]) & set(groups[held_index])


def test_prevalence_is_similar_across_splits(cfg, frame):
    table = prevalence_table(frame, split_dataset(frame, cfg), cfg["data"]["target_columns"])
    for target in cfg["data"]["target_columns"]:
        assert table[f"{target}_prevalence"].max() - table[f"{target}_prevalence"].min() < 0.05
