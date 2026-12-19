"""Confidence calibration and threshold tuning helpers.

These helpers are pure (no model or database access). They are used by
``scripts/calibrate.py`` to fit a temperature for softmax confidence and to
search open-set thresholds on labelled field data.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with temperature."""
    temperature = max(float(temperature), 1e-6)
    scaled = (np.asarray(logits, dtype=np.float64) / temperature).reshape(-1)
    scaled = scaled - np.max(scaled)
    exp = np.exp(scaled)
    return exp / exp.sum()


def negative_log_likelihood(logits: np.ndarray, label: int, temperature: float) -> float:
    """NLL of one example under temperature scaling."""
    probs = softmax(logits, temperature)
    prob = float(probs[int(label)])
    return -math.log(max(prob, 1e-12))


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                   t_min: float = 0.5, t_max: float = 10.0) -> float:
    """Find the temperature that minimises mean NLL on labelled data.

    ``logits`` has shape (n, num_classes); ``labels`` has shape (n,) with
    integer class indices. Returns a temperature in [t_min, t_max].
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels).astype(int).ravel()
    if logits.ndim != 2 or logits.shape[0] != labels.shape[0]:
        raise ValueError("logits must be (n, num_classes) and labels (n,)")

    def objective(t: float) -> float:
        total = 0.0
        for row, lab in zip(logits, labels):
            total += negative_log_likelihood(row, int(lab), t)
        return total / len(labels)

    result = minimize_scalar(objective, bounds=(t_min, t_max), method="bounded",
                            options={"xatol": 1e-4})
    temperature = float(result.x) if result.success else 1.0
    return float(min(max(temperature, t_min), t_max))


def binary_metrics(predicted: Sequence[bool], truth: Sequence[bool]) -> dict:
    """Precision, recall, F1 and accuracy for the 'known' (True) class."""
    tp = sum(1 for p, t in zip(predicted, truth) if p and t)
    fp = sum(1 for p, t in zip(predicted, truth) if p and not t)
    fn = sum(1 for p, t in zip(predicted, truth) if (not p) and t)
    tn = sum(1 for p, t in zip(predicted, truth) if (not p) and (not t))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(truth) if len(truth) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "accuracy": round(accuracy, 4)}


def best_threshold(scores: Sequence[float], truth: Sequence[bool],
                   higher_is_positive: bool = True) -> tuple[float, dict]:
    """Pick the threshold on ``scores`` that maximises F1 for the positive class.

    Returns (threshold, metrics). Candidate thresholds are midpoints between
    sorted unique scores plus the extremes.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    truth = np.asarray(truth).astype(bool).ravel()
    if scores.shape != truth.shape:
        raise ValueError("scores and truth must have the same shape")

    candidates = set()
    for v in scores:
        candidates.add(float(v))
    sorted_vals = np.sort(np.unique(scores))
    for i in range(len(sorted_vals) - 1):
        candidates.add(float((sorted_vals[i] + sorted_vals[i + 1]) / 2.0))
    candidates.add(float(sorted_vals[0] - 1.0) if len(sorted_vals) else 0.0)
    candidates.add(float(sorted_vals[-1] + 1.0) if len(sorted_vals) else 1.0)

    best = None
    for thr in candidates:
        if higher_is_positive:
            predicted = [bool(s >= thr) for s in scores]
        else:
            predicted = [bool(s <= thr) for s in scores]
        m = binary_metrics(predicted, truth)
        key = (m["f1"], m["accuracy"])
        if best is None or key > best[0]:
            best = (key, thr, m)
    assert best is not None
    return float(best[1]), best[2]
