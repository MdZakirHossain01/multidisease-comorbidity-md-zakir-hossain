import numpy as np
import pytest

from comorbidity.calibration import Calibrator, best_f1_threshold
from comorbidity.config import PipelineError, validate_config
from comorbidity.models import oversample
from comorbidity.preprocessing import leakage_audit


def test_every_target_is_excluded_from_inputs(cfg, frame):
    audit = leakage_audit(list(frame.columns), cfg).set_index("column")
    for target in cfg["data"]["target_columns"]:
        assert not audit.loc[target, "used_as_input"]
        assert "Excluded" in audit.loc[target, "reason"]
    assert audit.used_as_input.sum() == 6


def test_listing_a_target_as_feature_is_refused(cfg):
    cfg["data"]["numeric_columns"].append("Hypertension")
    with pytest.raises(PipelineError, match="listed as features"):
        validate_config(cfg)


def test_oversampling_balances_only_what_it_is_given():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(100, 3)), np.r_[np.ones(10), np.zeros(90)].astype(int)
    held_out = x[:5].copy()
    resampled, labels, method = oversample(x, y, seed=1)
    assert labels.sum() == (labels == 0).sum() == 90
    assert method in {"smote", "random_oversampling"}
    assert len(x) == 100
    np.testing.assert_array_equal(x[:5], held_out)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrated_output_is_a_probability(method):
    rng = np.random.default_rng(0)
    p = rng.random(300)
    y = (rng.random(300) < p * 0.3).astype(int)
    out = Calibrator(method).fit(p, y).predict(np.r_[0.0, 1.0, p])
    assert out.min() >= 0 and out.max() <= 1
    assert abs(out[2:].mean() - y.mean()) < 0.02


def test_threshold_maximises_f1_and_keeps_ties_together():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.4, 0.4, 0.8, 0.9])
    assert best_f1_threshold(y, p) == 0.4
