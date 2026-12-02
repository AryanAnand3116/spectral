"""Train/validation/test splits that respect patients and time."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def _grouped_holdout(y, groups, frac, seed):
    """Split indices into (rest, holdout) with ~frac held out, stratified, no shared groups."""
    n_splits = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return next(sgkf.split(np.zeros(len(y)), y, groups))


def random_split(y, groups, test_frac=0.2, val_frac=0.2, seed=0):
    trval, test = _grouped_holdout(y, groups, test_frac, seed)
    tr, va = _grouped_holdout(y[trval], groups[trval], val_frac / (1 - test_frac), seed + 1)
    return trval[tr], trval[va], test


def temporal_split(y, groups, years, val_frac=0.2, seed=0):
    """Train/validate on earlier years and test on the latest one, as a lab would deploy.

    Test isolates from patients already seen in training are removed.
    """
    years = np.asarray(years)
    last = max(years)
    past = np.flatnonzero(years != last)
    if len(past) == 0:
        raise ValueError("temporal split needs at least two years of data")
    test = np.flatnonzero(years == last)
    test = test[~np.isin(groups[test], groups[past])]
    tr, va = _grouped_holdout(y[past], groups[past], val_frac, seed)
    return past[tr], past[va], test


def grouped_subsample(groups, frac, seed=0):
    """Pick ~frac of the groups; return (picked_idx, remaining_idx)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    picked = rng.choice(uniq, size=int(round(frac * len(uniq))), replace=False)
    mask = np.isin(groups, picked)
    return np.flatnonzero(mask), np.flatnonzero(~mask)
