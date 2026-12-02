"""Discrimination, calibration and selective-prediction metrics for one prediction set."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .calibration import expected_calibration_error
from .selective import apply_thresholds, selective_metrics


def bootstrap_auroc_ci(y, p, n_boot=500, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    n, aucs = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if 0 < y[idx].sum() < n:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return tuple(np.quantile(aucs, [alpha / 2, 1 - alpha / 2])) if aucs else (np.nan, np.nan)


def evaluate(y, p, t_s, t_r):
    y, p = np.asarray(y), np.asarray(p)
    out = {"n": len(y), "n_R": int(y.sum()), "prevalence_R": float(y.mean())}
    if 0 < y.sum() < len(y):
        lo, hi = bootstrap_auroc_ci(y, p)
        out.update(AUROC=roc_auc_score(y, p), AUROC_lo=lo, AUROC_hi=hi,
                   AUPRC=average_precision_score(y, p))
    else:
        out.update(AUROC=np.nan, AUROC_lo=np.nan, AUROC_hi=np.nan, AUPRC=np.nan)
    out.update(Brier=brier_score_loss(y, p, pos_label=1) if len(y) else np.nan,
               ECE=expected_calibration_error(y, p))
    pred = (p >= 0.5).astype(int)
    out["balanced_acc"] = float(np.mean([(pred[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))
    out.update(selective_metrics(y, apply_thresholds(p, t_s, t_r)))
    out.update(t_S=t_s, t_R=t_r)
    return out
