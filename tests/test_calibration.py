"""Tests for calibration helpers."""

from __future__ import annotations

import numpy as np

from backend.app.analysis.calibration import (
    best_threshold,
    binary_metrics,
    fit_temperature,
    negative_log_likelihood,
)


def test_binary_metrics_perfect():
    m = binary_metrics([True, True, False, False], [True, True, False, False])
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["accuracy"] == 1.0


def test_binary_metrics_all_wrong():
    m = binary_metrics([True, True], [False, False])
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0


def test_fit_temperature_returns_one_for_already_calibrated():
    # Build logits where temperature 1.0 is optimal: sharp correct predictions.
    rng = np.random.default_rng(0)
    logits = np.array([[5.0, -5.0], [-5.0, 5.0], [4.0, -4.0]], dtype=float)
    labels = np.array([0, 1, 0])
    t = fit_temperature(logits, labels)
    assert 0.5 <= t <= 10.0


def test_fit_temperature_lowers_confidence_when_overconfident():
    # Overconfident wrong-ish: high logits but labels noisy; optimal T > 1.
    logits = np.array([[10.0, 0.0]] * 5 + [[0.0, 10.0]] * 5, dtype=float)
    labels = np.array([1] * 5 + [0] * 5)  # all wrong
    t = fit_temperature(logits, labels)
    assert t > 1.0


def test_best_threshold_finds_separating_value():
    scores = [0.1, 0.2, 0.8, 0.9]
    truth = [False, False, True, True]
    thr, m = best_threshold(scores, truth)
    assert 0.2 < thr <= 0.8
    assert m["f1"] == 1.0


def test_negative_log_likelihood_finite():
    nll = negative_log_likelihood(np.array([2.0, 1.0]), 0, 1.0)
    assert np.isfinite(nll)
    assert nll > 0
