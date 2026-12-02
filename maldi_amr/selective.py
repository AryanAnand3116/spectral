"""Abstention framed in the error categories used in clinical AST.

Each isolate gets one of three calls from its calibrated P(resistant) = p:

    p <  t_S         -> call "S" (susceptible)
    p >= t_R         -> call "R" (resistant)
    otherwise        -> abstain: wait for the conventional AST result

Error rates follow the usual AST verification definitions:

* VME (very major error): a truly resistant isolate called S, as a fraction of
  all resistant isolates. This is the dangerous one, because the patient gets
  a drug that will not work. The usual acceptance target is <= 1.5%.
* ME (major error): a truly susceptible isolate called R, as a fraction of
  all susceptible isolates. It causes unnecessary broad-spectrum use. The
  usual target is <= 3%.

Thresholds are chosen on the validation set to meet the targets there. The
test set then shows whether they generalise. Coverage is the share of
isolates that get a call instead of an abstention.
"""
from __future__ import annotations

import numpy as np


def choose_thresholds(p, y, vme_target=0.015, me_target=0.03):
    p, y = np.asarray(p, float), np.asarray(y).astype(bool)
    pos, neg = np.sort(p[y]), np.sort(p[~y])[::-1]

    # largest t_S with #(resistant & p < t_S) <= floor(vme_target * n_R)
    k = int(np.floor(vme_target * len(pos)))
    t_s = 1.0 + 1e-9 if k >= len(pos) else pos[k]
    # smallest t_R with #(susceptible & p >= t_R) <= floor(me_target * n_S)
    m = int(np.floor(me_target * len(neg)))
    t_r = 0.0 if m >= len(neg) else np.nextafter(neg[m], np.inf)

    if t_s > t_r:  # the two regions overlap: one cut-off satisfies both targets
        t_s = t_r = 0.5 * (t_s + t_r)
    return float(t_s), float(t_r)


def apply_thresholds(p, t_s, t_r):
    """Return calls: 0 = S, 1 = R, -1 = abstain."""
    p = np.asarray(p)
    calls = np.full(len(p), -1)
    calls[p < t_s] = 0
    calls[p >= t_r] = 1
    return calls


def selective_metrics(y, calls):
    y, calls = np.asarray(y), np.asarray(calls)
    n_r, n_s = max((y == 1).sum(), 1), max((y == 0).sum(), 1)
    covered = calls >= 0
    return {
        "coverage": float(covered.mean()),
        "coverage_R": float(covered[y == 1].mean()) if (y == 1).any() else np.nan,
        "coverage_S": float(covered[y == 0].mean()) if (y == 0).any() else np.nan,
        "VME": float(((y == 1) & (calls == 0)).sum() / n_r),
        "ME": float(((y == 0) & (calls == 1)).sum() / n_s),
        "accuracy_covered": float((calls[covered] == y[covered]).mean()) if covered.any() else np.nan,
    }


def risk_coverage_curve(y, p, n_points=50):
    """Abstain on the least confident isolates first; report balanced accuracy vs coverage."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-np.abs(p - 0.5))
    pred = (p >= 0.5).astype(int)
    rows = []
    for cov in np.linspace(0.1, 1.0, n_points):
        idx = order[: max(1, int(round(cov * len(y))))]
        yi, pi = y[idx], pred[idx]
        recalls = [(pi[yi == c] == c).mean() for c in (0, 1) if (yi == c).any()]
        rows.append((cov, float(np.mean(recalls))))
    return np.array(rows)
