"""Training orchestration. Test rows are never read by anything in this module."""

from __future__ import annotations

import hashlib
import json
import platform
from importlib import metadata

import joblib
import numpy as np
import pandas as pd

from . import __version__
from . import models as zoo
from .calibration import Calibrator, best_f1_threshold
from .config import PipelineError
from .io import load_dataset, output_dir, write_json, write_table
from .preprocessing import feature_map, leakage_audit, make_preprocessor
from .schema import clean, validate
from .splitting import cv_folds, prevalence_table, split_dataset
from .tuning import cross_validate, encode_folds, grid_search

GLYCAEMIC = ("HbA1c_level", "blood_glucose_level")
BUNDLE = "bundle.joblib"


def prepare(cfg: dict):
    """Load, validate, clean and split. Returns frame, parts and provenance."""
    frame, provenance = load_dataset(cfg)
    validate(frame, cfg)
    frame = clean(frame, cfg)
    provenance["rows_after_cleaning"] = len(frame)
    return frame, split_dataset(frame, cfg), provenance


def predict_raw(experiment: dict, preprocessor, frame: pd.DataFrame) -> np.ndarray:
    """Uncalibrated positive-class probabilities, one column per target."""
    matrix = preprocessor.transform(frame[list(preprocessor.feature_names_in_)])
    if experiment["kind"] == "wrapper":
        return zoo.positive_probabilities(experiment["model"], matrix)
    if experiment["kind"] == "one_vs_rest":
        return zoo.one_vs_rest_probabilities(experiment["model"], matrix)
    columns = []  # leakage demo: the other disease labels are appended as inputs
    for model, others in zip(experiment["model"], experiment["extra_inputs"], strict=True):
        columns.append(model.predict_proba(np.hstack([matrix, frame[others].to_numpy()]))[:, 1])
    return np.column_stack(columns)


def calibrated(experiment: dict, raw: np.ndarray, method: str | None = None) -> np.ndarray:
    calibrators = experiment["calibrators"][method or experiment["method"]]
    return np.column_stack([c.predict(raw[:, i]) for i, c in enumerate(calibrators)])


def finish(experiment: dict, preprocessor, validation: pd.DataFrame, cfg: dict) -> dict:
    """Fit calibrators and choose thresholds on the validation partition."""
    y = validation[cfg["data"]["target_columns"]].to_numpy()
    raw = predict_raw(experiment, preprocessor, validation)
    experiment["calibrators"] = {
        method: [Calibrator(method).fit(raw[:, i], y[:, i]) for i in range(y.shape[1])]
        for method in ("sigmoid", "isotonic")
    }
    enabled = cfg["calibration"]["enabled"]
    experiment["method"] = cfg["calibration"]["method"] if enabled else "none"
    p = calibrated(experiment, raw) if enabled else raw
    experiment["thresholds"] = [best_f1_threshold(y[:, i], p[:, i]) for i in range(y.shape[1])]
    return experiment


def _fit_per_label(name, params_by_label, matrix, labels, cfg, weighted, resample=False):
    fitted, note = [], ""
    for i, params in enumerate(params_by_label):
        x, y = matrix, labels[:, i]
        if resample:
            x, y, note = zoo.oversample(x, y, cfg["seed"])
        model = zoo.make_estimator(name, params, cfg["seed"], cfg.get("n_jobs", 1), weighted,
                                   zoo.positive_ratio(y))
        fitted.append(model.fit(x, y))
    return fitted, note


def environment() -> dict:
    packages = ["numpy", "pandas", "scikit-learn", "xgboost", "shap", "matplotlib", "imbalanced-learn"]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {"python": platform.python_version(), "comorbidity": __version__, **versions}


def train(cfg: dict, log=print) -> dict:
    frame, parts, provenance = prepare(cfg)
    data, seed = cfg["data"], cfg["seed"]
    targets = data["target_columns"]
    numeric, categorical = data["numeric_columns"], data["categorical_columns"]
    features = numeric + categorical
    train_frame = frame.iloc[parts["train"]].reset_index(drop=True)
    validation = frame.iloc[parts["validation"]].reset_index(drop=True)
    y = train_frame[targets].to_numpy()
    if (y.sum(axis=0) < cfg["split"]["cv_folds"]).any():
        raise PipelineError("Too few positive training rows for the requested cross-validation.")
    weighted = cfg["imbalance"]["strategy"] == "class_weight"

    split_column = np.empty(len(frame), dtype=object)
    for name, index in parts.items():
        split_column[index] = name
    manifest = pd.DataFrame({"row": np.arange(len(frame)), "split": split_column})
    splits = output_dir(cfg, "splits")
    manifest.to_csv(splits / "split_manifest.csv", index=False, lineterminator="\n")
    manifest_hash = hashlib.sha256(",".join(split_column).encode()).hexdigest()
    write_table(cfg, prevalence_table(frame, parts, targets), "split_prevalence")
    write_table(cfg, leakage_audit(list(frame.columns), cfg), "leakage_audit")

    pre = make_preprocessor(numeric, categorical)
    x_train = pre.fit_transform(train_frame[features])
    write_table(cfg, feature_map(pre, categorical), "feature_map")

    log("Cross-validation and grid search on the training partition ...")
    folds = encode_folds(train_frame[features], cv_folds(train_frame, cfg), numeric, categorical)
    base = [m for m in zoo.BASE_MODELS if m in cfg["models"]]
    if not base:
        raise PipelineError("At least one of logistic_regression, random_forest, xgboost is required.")
    tuned_params: dict = {m: [] for m in base}
    cv_rows, search_log = [], {}
    for name in base:
        for i, target in enumerate(targets):
            best, rows = grid_search(name, folds, y[:, i], cfg)
            tuned_params[name].append(best)
            search_log.setdefault(name, {})[target] = {"candidates": rows, "selected": best}
            default = cross_validate(name, {}, folds, y[:, i], cfg)
            top = max(rows, key=lambda r: r["mean"])
            cv_rows.append({"experiment": f"baseline_{name}", "target": target, "params": "{}",
                            "cv_score_mean": default.mean(), "cv_score_std": default.std(ddof=1)})
            cv_rows.append({"experiment": f"tuned_{name}", "target": target,
                            "params": json.dumps(best, sort_keys=True),
                            "cv_score_mean": top["mean"], "cv_score_std": top["std"]})
            log(f"  {name:20s} {target:14s} best {cfg['tuning']['scoring']}={top['mean']:.4f}")
    cv_table = pd.DataFrame(cv_rows)
    cv_table.insert(2, "scoring", cfg["tuning"]["scoring"])
    write_table(cfg, cv_table, "cv_metrics")
    write_json(output_dir(cfg) / "search_spaces_and_selection.json",
               {"grids": cfg["tuning"]["grids"], "results": search_log})

    # Model selection uses training cross-validation only.
    selected = {}
    for target in targets:
        pool = cv_table[(cv_table.target == target) & cv_table.experiment.str.startswith("tuned_")]
        selected[target] = pool.loc[pool.cv_score_mean.idxmax(), "experiment"]

    log("Fitting experiments ...")
    experiments: dict = {}
    preprocessors = {"main": pre}

    def add(name, spec, key="main"):
        spec["preprocessor"] = key
        experiments[name] = finish(spec, preprocessors[key], validation, cfg)

    empty = [{} for _ in targets]
    for name in base:
        for label, params in (("baseline", empty), ("tuned", tuned_params[name])):
            fitted, _ = _fit_per_label(name, params, x_train, y, cfg, weighted)
            add(f"{label}_{name}", {"kind": "one_vs_rest", "model": fitted,
                                    "params": params, "role": "candidate"})
    if "multioutput" in cfg["models"]:
        for name in [m for m in ("logistic_regression", "random_forest") if m in base]:
            model = zoo.make_multioutput(name, {}, seed, weighted).fit(x_train, y)
            add(f"multioutput_{name}", {"kind": "wrapper", "model": model, "params": empty,
                                        "role": "comparison"})
    if cfg.get("classifier_chain"):
        for name in [m for m in ("logistic_regression", "xgboost") if m in base]:
            model = zoo.make_chain(name, {}, seed, weighted, len(targets)).fit(x_train, y)
            add(f"chain_{name}", {"kind": "wrapper", "model": model, "params": empty,
                                  "role": "comparison"})

    comparison = [m for m in ("logistic_regression", "xgboost") if m in base]
    for name in comparison:
        fitted, _ = _fit_per_label(name, tuned_params[name], x_train, y, cfg, False)
        add(f"unweighted_{name}", {"kind": "one_vs_rest", "model": fitted,
                                   "params": tuned_params[name], "role": "imbalance"})
        if cfg["imbalance"].get("optional_smote"):
            fitted, note = _fit_per_label(name, tuned_params[name], x_train, y, cfg, False, True)
            add(f"{note}_{name}", {"kind": "one_vs_rest", "model": fitted,
                                   "params": tuned_params[name], "role": "imbalance"})

    reduced_numeric = [c for c in numeric if c not in GLYCAEMIC]
    if len(reduced_numeric) < len(numeric):
        preprocessors["no_glycaemic"] = make_preprocessor(reduced_numeric, categorical)
        x_reduced = preprocessors["no_glycaemic"].fit_transform(
            train_frame[reduced_numeric + categorical])
        for name in comparison:
            fitted, _ = _fit_per_label(name, tuned_params[name], x_reduced, y, cfg, weighted)
            add(f"no_glycaemic_{name}", {"kind": "one_vs_rest", "model": fitted,
                                         "params": tuned_params[name], "role": "ablation"},
                "no_glycaemic")

    # Deliberately invalid: shows what using disease labels as inputs would report.
    if "logistic_regression" in base:
        fitted, extra = [], []
        for i in range(len(targets)):
            others = [t for j, t in enumerate(targets) if j != i]
            matrix = np.hstack([x_train, train_frame[others].to_numpy()])
            model = zoo.make_estimator("logistic_regression", tuned_params["logistic_regression"][i],
                                       seed, class_weight=weighted)
            fitted.append(model.fit(matrix, y[:, i]))
            extra.append(others)
        add("leakage_demo_logistic_regression",
            {"kind": "leakage", "model": fitted, "extra_inputs": extra,
             "params": tuned_params["logistic_regression"], "role": "leakage_demo"})

    experiments_dir = output_dir(cfg, "experiments")
    for name, spec in experiments.items():
        write_json(experiments_dir / name / "metadata.json", {
            "experiment": name, "role": spec["role"], "seed": seed,
            "input_sha256": provenance["sha256"], "split_manifest_sha256": manifest_hash,
            "parameters": dict(zip(targets, spec["params"], strict=True)),
            "class_weighting": weighted and spec["role"] != "imbalance",
            "calibration": spec["method"],
            "thresholds_from_validation": dict(zip(targets, spec["thresholds"], strict=True)),
            "feature_inputs": list(preprocessors[spec["preprocessor"]].feature_names_in_),
            "disease_labels_as_inputs": spec["kind"] == "leakage",
        })

    bundle = {"experiments": experiments, "preprocessors": preprocessors, "selected": selected,
              "input_sha256": provenance["sha256"], "split_manifest_sha256": manifest_hash,
              "environment": environment(), "config": cfg}
    models_dir = output_dir(cfg, "models")
    joblib.dump(bundle, models_dir / BUNDLE, compress=3)
    joblib.dump(pre, models_dir / "preprocessor.joblib")
    write_json(models_dir / "model_metadata.json", {
        "selected_per_target": selected, "input_sha256": provenance["sha256"],
        "split_manifest_sha256": manifest_hash, "environment": bundle["environment"],
        "boosting_backend": zoo.boosting_backend()})
    log(f"Selected per target: {selected}")
    return bundle


def load_bundle(cfg: dict):
    """Load fitted artefacts and rebuild the identical split, or fail loudly.

    The bundle is a pickle: only load one that this code produced on your own machine.
    """
    path = output_dir(cfg, "models") / BUNDLE
    if not path.is_file():
        raise PipelineError(f"No trained models at {path}. Run scripts/train_models.py first.")
    bundle = joblib.load(path)
    frame, parts, provenance = prepare(cfg)
    if provenance["sha256"] != bundle["input_sha256"]:
        raise PipelineError("The dataset changed since training (SHA-256 differs). Retrain first.")
    split_column = np.empty(len(frame), dtype=object)
    for name, index in parts.items():
        split_column[index] = name
    if hashlib.sha256(",".join(split_column).encode()).hexdigest() != bundle["split_manifest_sha256"]:
        raise PipelineError("The data split differs from the one used in training. Retrain first.")
    return bundle, frame, parts


def selected_predictions(bundle: dict, frame: pd.DataFrame, targets: list[str]):
    """Combine the selected model of each target into one (n, labels) matrix."""
    p = np.zeros((len(frame), len(targets)))
    thresholds = np.zeros(len(targets))
    for i, target in enumerate(targets):
        spec = bundle["experiments"][bundle["selected"][target]]
        raw = predict_raw(spec, bundle["preprocessors"][spec["preprocessor"]], frame)
        enabled = spec["method"] != "none"
        p[:, i] = (calibrated(spec, raw) if enabled else raw)[:, i]
        thresholds[i] = spec["thresholds"][i]
    return p, thresholds
