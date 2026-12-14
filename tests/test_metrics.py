import numpy as np
import pytest

from comorbidity.metrics import (
    binary_metrics,
    expected_calibration_error,
    multilabel_metrics,
    wilson_interval,
)


def test_binary_metrics_on_a_toy_array():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.7, 0.6, 0.9])
    m = binary_metrics(y, p)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 0, 2)
    assert m["recall"] == 1.0
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(0.8)
    assert m["balanced_accuracy"] == pytest.approx(5 / 6)
    assert m["auroc"] == pytest.approx(5 / 6)
    assert m["brier"] == pytest.approx((0.01 + 0.04 + 0.49 + 0.16 + 0.01) / 5)


def test_missing_class_is_explained_not_guessed():
    m = binary_metrics(np.zeros(4, int), np.array([0.1, 0.2, 0.3, 0.4]))
    assert np.isnan(m["auroc"]) and np.isnan(m["recall"]) and np.isnan(m["precision"])
    assert "only one class" in m["undefined"]


def test_expected_calibration_error():
    assert expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])) == 0
    assert expected_calibration_error(np.array([0, 0]), np.array([0.8, 0.8])) == pytest.approx(0.8)


def test_multilabel_metrics():
    y = np.array([[1, 0, 0], [0, 1, 1]])
    p = np.array([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1]])
    m = multilabel_metrics(y, p, np.full(3, 0.5))
    assert m["hamming_loss"] == pytest.approx(1 / 6)
    assert m["exact_match_accuracy"] == 0.5
    assert m["jaccard_micro"] == pytest.approx(2 / 3)
    assert 0 < m["lrap_all_rows"] <= 1


def test_wilson_interval_stays_inside_unit_range():
    low, high = wilson_interval(0, 10)
    assert low == 0 and 0 < high < 0.35
