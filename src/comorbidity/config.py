"""Configuration loading and validation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import yaml

KNOWN_MODELS = ("logistic_regression", "random_forest", "xgboost", "multioutput")
REQUIRED_KEYS = ("seed", "data", "split", "imbalance", "models", "tuning", "calibration",
                 "explainability", "subgroup", "outputs")


class PipelineError(RuntimeError):
    """An expected, user-fixable failure (missing file, bad configuration, bad data)."""


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"Configuration file not found: {path}")
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PipelineError(f"Configuration is not valid YAML: {exc}") from exc
    if not isinstance(cfg, dict):
        raise PipelineError("Configuration must be a mapping.")
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    missing = [key for key in REQUIRED_KEYS if key not in cfg]
    if missing:
        raise PipelineError(f"Configuration is missing keys: {', '.join(missing)}")
    test, val = cfg["split"]["test_size"], cfg["split"]["validation_size"]
    if not (0 < test < 1 and 0 < val < 1 and test + val < 1):
        raise PipelineError("split.test_size and split.validation_size must be positive and sum below 1.")
    if cfg["split"]["cv_folds"] < 2:
        raise PipelineError("split.cv_folds must be at least 2.")
    unknown = sorted(set(cfg["models"]) - set(KNOWN_MODELS))
    if unknown:
        raise PipelineError(f"Unknown models in configuration: {', '.join(unknown)}")
    if cfg["calibration"]["method"] not in ("sigmoid", "isotonic"):
        raise PipelineError("calibration.method must be 'sigmoid' or 'isotonic'.")
    if cfg["imbalance"]["strategy"] not in ("class_weight", "none"):
        raise PipelineError("imbalance.strategy must be 'class_weight' or 'none'.")
    data = cfg["data"]
    features = data["numeric_columns"] + data["categorical_columns"]
    overlap = sorted({f.lower() for f in features} & {t.lower() for t in data["target_columns"]})
    if overlap:
        raise PipelineError(f"Target label(s) listed as features: {', '.join(overlap)}")


def run_cli(main: Callable[[dict], None], description: str) -> None:
    """Shared command line entry point: ``--config`` and readable errors."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    try:
        main(load_config(args.config))
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
