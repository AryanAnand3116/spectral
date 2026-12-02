"""Post-hoc probability calibration and calibration metrics."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """p = sigmoid(a * logit + b), fit on held-out data.

    Temperature scaling with a bias term. The bias also undoes the prior shift
    that class-weighted training introduces.
    """

    def fit(self, logits, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(logits).reshape(-1, 1), y)
        return self

    def predict_proba(self, logits):
        return self.lr.predict_proba(np.asarray(logits).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    def fit(self, logits, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(logits, y)
        return self

    def predict_proba(self, logits):
        return self.iso.predict(logits)


def make_calibrator(name: str):
    return {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}[name]()


def expected_calibration_error(y, p, n_bins=10):
    """Equal-width-bin ECE: weighted mean |observed resistance rate - mean predicted p|."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_curve(y, p, n_bins=10):
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = [(p[bins == b].mean(), y[bins == b].mean(), (bins == b).sum())
            for b in range(n_bins) if (bins == b).any()]
    return np.array(rows).reshape(-1, 3)  # mean_pred, frac_pos, count
