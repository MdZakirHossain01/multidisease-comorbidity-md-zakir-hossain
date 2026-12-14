"""End-to-end run on synthetic data, including the command line entry points."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import ROOT, base_config, synthetic_frame

from comorbidity.calibration import Calibrator, best_f1_threshold
from comorbidity.config import PipelineError
from comorbidity.eda import run_eda
from comorbidity.evaluation import evaluate
from comorbidity.pipeline import load_bundle, predict_raw, train
from comorbidity.report import build_report

pytest.importorskip("xgboost", reason="full smoke run expects the optional xgboost backend")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    cfg = base_config(tmp)
    synthetic_frame(900).to_csv(cfg["data"]["path"], index=False)
    run_eda(cfg)
    bundle = train(cfg, log=lambda _: None)
    evaluate(cfg)
    build_report(cfg)
    return cfg, bundle, tmp


def test_expected_outputs_exist(run):
    _, _, tmp = run
    tables = tmp / "outputs" / "tables"
    for name in ["provenance", "schema_report", "missingness_and_duplicates", "target_prevalence",
                 "cooccurrence_matrix", "split_prevalence", "feature_map", "leakage_audit",
                 "model_configurations", "cv_metrics", "test_metrics_per_label",
                 "multilabel_metrics", "calibration_metrics", "subgroup_metrics",
                 "paper_vs_recomputed", "confusion_matrices"]:
        assert (tables / f"{name}.csv").is_file(), name
        assert (tables / f"{name}.md").is_file(), name
    manifest = pd.read_csv(tmp / "outputs" / "figure_manifest.csv")
    assert {f"fig{i:02d}" for i in range(1, 12)} <= {f[:5] for f in manifest.figure}
    metadata = json.loads((tmp / "outputs" / "experiments" / "tuned_xgboost" / "metadata.json")
                          .read_text(encoding="utf-8"))
    assert metadata["input_sha256"] and not metadata["disease_labels_as_inputs"]


def test_no_valid_experiment_receives_a_disease_label(run):
    cfg, bundle, _ = run
    targets = set(cfg["data"]["target_columns"])
    for pre in bundle["preprocessors"].values():
        assert not targets & set(pre.feature_names_in_)
    for name, spec in bundle["experiments"].items():
        assert (spec["kind"] == "leakage") == name.startswith("leakage_demo")
    assert all(not v.startswith("leakage") for v in bundle["selected"].values())


def test_training_never_depends_on_test_rows(run, tmp_path):
    """Changing only the test rows' values must leave the fitted preprocessor unchanged."""
    cfg, bundle, _ = run
    _, frame, parts = load_bundle(cfg)
    train_ages = frame.iloc[parts["train"]]["age"]
    scaler = bundle["preprocessors"]["main"].named_transformers_["num"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(train_ages.mean())
    assert scaler.n_samples_seen_ == len(parts["train"])


def test_changed_data_is_refused(run, tmp_path):
    cfg, _, _ = run
    other = dict(cfg, data=dict(cfg["data"], path=str(tmp_path / "other.csv")))
    synthetic_frame(900, seed=5).to_csv(other["data"]["path"], index=False)
    with pytest.raises(PipelineError, match="changed since training"):
        load_bundle(other)


def test_shap_output_is_aligned_with_features(run):
    pytest.importorskip("shap")
    from comorbidity.explainability import run_shap

    cfg, _, tmp = run
    table = run_shap(cfg)
    assert set(table.target) == set(cfg["data"]["target_columns"])
    assert set(table.feature) <= set(cfg["data"]["numeric_columns"] + cfg["data"]["categorical_columns"])
    assert np.allclose(table.groupby("target").share.sum(), 1)
    assert (tmp / "outputs" / "figures" / "fig12_shap_summary_by_target.png").is_file()


def test_cli_reports_missing_data_without_a_traceback(tmp_path):
    cfg = base_config(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_models.py"), "--config", str(path)],
        capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert "Dataset not found" in result.stderr and "Traceback" not in result.stderr


def test_calibration_and_thresholds_come_from_validation_rows(run):
    cfg, _, _ = run
    bundle, frame, parts = load_bundle(cfg)
    validation = frame.iloc[parts["validation"]]
    y = validation[cfg["data"]["target_columns"]].to_numpy()
    spec = bundle["experiments"]["tuned_logistic_regression"]
    raw = predict_raw(spec, bundle["preprocessors"]["main"], validation)
    for i in range(y.shape[1]):
        refit = Calibrator("sigmoid").fit(raw[:, i], y[:, i])
        np.testing.assert_allclose(refit.model_.coef_, spec["calibrators"]["sigmoid"][i].model_.coef_)
        assert spec["thresholds"][i] == pytest.approx(best_f1_threshold(y[:, i], refit.predict(raw[:, i])))
