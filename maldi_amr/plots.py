"""Per-task figures: ROC, reliability diagram and risk-coverage curve, one line per model."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .calibration import reliability_curve  # noqa: E402
from .selective import risk_coverage_curve  # noqa: E402


def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def plot_task(preds, task, eval_set, out_dir):
    """``preds``: DataFrame with columns model, y, p for one task / eval set / seed."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for model, g in preds.groupby("model", sort=False):
        y, p = g["y"].to_numpy(), g["p"].to_numpy()
        if 0 < y.sum() < len(y):
            fpr, tpr, _ = roc_curve(y, p)
            axes[0].plot(fpr, tpr, label=model)
        rel = reliability_curve(y, p)
        axes[1].plot(rel[:, 0], rel[:, 1], marker="o", label=model)
        rc = risk_coverage_curve(y, p)
        axes[2].plot(rc[:, 0], rc[:, 1], label=model)

    axes[0].plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[1].plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    axes[1].set(xlabel="Predicted P(resistant)", ylabel="Observed resistant fraction",
                title="Reliability (calibrated)", xlim=(0, 1), ylim=(0, 1))
    axes[2].set(xlabel="Coverage (fraction not abstained)", ylabel="Balanced accuracy",
                title="Accuracy vs coverage")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{task} - {eval_set}")
    fig.tight_layout()
    out = Path(out_dir) / f"{_slug(task)}__{_slug(eval_set)}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
