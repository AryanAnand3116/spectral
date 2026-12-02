"""Raw spectrum -> 6000-bin vector, following the DRIAMS preprocessing.

Use this for your own (e.g. local hospital) spectra so that they match the
``binned_6000`` representation the models were trained on. Steps, as in
Weis et al. 2022 (implemented there with MALDIquant):

1. square-root variance stabilisation
2. Savitzky-Golay smoothing (half window 10)
3. SNIP baseline removal (20 iterations)
4. trim to 2,000-20,000 Da
5. total-ion-current (TIC) normalisation
6. sum intensities into 3 Da bins -> 6,000 features
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from . import BIN_WIDTH, MZ_MAX, MZ_MIN, N_BINS


def snip_baseline(y: np.ndarray, iterations: int = 20) -> np.ndarray:
    """Statistics-sensitive Non-linear Iterative Peak-clipping, decreasing window."""
    b = y.astype(np.float64).copy()
    n = len(b)
    for k in range(iterations, 0, -1):
        if 2 * k >= n:
            continue
        mid = 0.5 * (b[: n - 2 * k] + b[2 * k:])
        b[k: n - k] = np.minimum(b[k: n - k], mid)
    return b


def preprocess_raw(mz: np.ndarray, intensity: np.ndarray, half_window: int = 10,
                   snip_iterations: int = 20) -> np.ndarray:
    order = np.argsort(mz)
    mz, y = mz[order], np.clip(intensity[order], 0, None)

    y = np.sqrt(y)
    window = 2 * half_window + 1
    if len(y) > window:
        y = savgol_filter(y, window_length=window, polyorder=3)
    y = np.clip(y - snip_baseline(y, snip_iterations), 0, None)

    keep = (mz >= MZ_MIN) & (mz < MZ_MAX)
    mz, y = mz[keep], y[keep]
    total = y.sum()
    if total > 0:
        y = y / total
    return bin_spectrum(mz, y)


def bin_spectrum(mz: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    edges = MZ_MIN + BIN_WIDTH * np.arange(N_BINS + 1)
    binned, _ = np.histogram(mz, bins=edges, weights=intensity)
    return binned.astype(np.float32)
