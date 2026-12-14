import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def synthetic_frame(rows: int = 600, seed: int = 0) -> pd.DataFrame:
    """Made-up data with the dataset's column names. Not patient data."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(1, 80, rows).round()
    bmi = rng.normal(27, 5, rows).clip(12, 60).round(2)
    hba1c = rng.choice([4.5, 5.0, 5.8, 6.2, 6.6, 8.0], rows)
    glucose = rng.choice([85, 100, 140, 160, 220], rows)

    def draw(score):
        return (rng.random(rows) < 1 / (1 + np.exp(-score))).astype(int)

    return pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], rows),
        "age": age,
        "hypertension": draw(-3 + 0.04 * age),
        "heart_disease": draw(-4 + 0.04 * age),
        "smoking_history": rng.choice(["never", "No Info", "former", "current"], rows),
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose,
        "diabetes": draw(-9 + 0.9 * hba1c + 0.015 * glucose),
    })


def base_config(tmp_path: Path) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["data"]["path"] = str(tmp_path / "data.csv")
    cfg["data"]["expected_sha256"] = None
    cfg["outputs"]["root"] = str(tmp_path / "outputs")
    cfg["split"]["cv_folds"] = 3
    cfg["tuning"]["grids"] = {
        "logistic_regression": {"C": [1.0]},
        "random_forest": {"n_estimators": [20], "max_depth": [4], "min_samples_leaf": [5]},
        "xgboost": {"n_estimators": [20], "max_depth": [3], "learning_rate": [0.1]},
    }
    cfg["explainability"].update(background_size=30, explain_size=40)
    cfg["subgroup"].update(min_group_size=20, min_positives=3, bootstrap=20)
    cfg["n_jobs"] = 1
    return cfg


@pytest.fixture
def cfg(tmp_path):
    return base_config(tmp_path)


@pytest.fixture
def frame():
    return synthetic_frame()
