"""Calibration and review-capacity diagnostics for measured classifiers."""

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, precision_score, recall_score


def calibration_report(y_true, probabilities, review_capacity=0.05):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    threshold = float(np.quantile(p, 1 - review_capacity))
    flagged = (p >= threshold).astype(int)
    frac_pos, mean_pred = calibration_curve(
        y, p, n_bins=min(10, max(2, len(y) // 20)), strategy="quantile"
    )
    return {
        "brier_score": float(brier_score_loss(y, p)),
        "review_capacity": review_capacity,
        "threshold": threshold,
        "precision_at_capacity": float(precision_score(y, flagged, zero_division=0)),
        "recall_at_capacity": float(recall_score(y, flagged, zero_division=0)),
        "reliability": [
            {"mean_predicted": float(a), "fraction_positive": float(b)}
            for a, b in zip(mean_pred, frac_pos)
        ],
    }
