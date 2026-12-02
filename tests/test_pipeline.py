import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maldi_amr import N_BINS  # noqa: E402
from maldi_amr.driams import encode_labels, load_site, task_arrays  # noqa: E402
from maldi_amr.preprocess import preprocess_raw, snip_baseline  # noqa: E402
from maldi_amr.selective import apply_thresholds, choose_thresholds, selective_metrics  # noqa: E402
from maldi_amr.splits import random_split, temporal_split  # noqa: E402
from maldi_amr.synthetic import generate  # noqa: E402


def test_label_encoding():
    s = pd.Series(["R", "S", " I", "R(1)", "", None, "-"])
    out = encode_labels(s).tolist()
    assert out[:3] == [1.0, 0.0, 1.0]
    assert all(np.isnan(v) for v in out[3:])


def test_preprocess_raw_bins_and_normalises():
    rng = np.random.default_rng(0)
    mz = np.sort(rng.uniform(1800, 20500, 20000))
    y = 500 + 50 * np.exp(-mz / 5000) * 100  # baseline
    for c in (4365, 6255, 9536, 15000):
        y += 2e4 * np.exp(-0.5 * ((mz - c) / 4) ** 2)
    x = preprocess_raw(mz, y + rng.normal(0, 5, len(mz)))
    assert x.shape == (N_BINS,)
    assert x.sum() == pytest.approx(1.0, rel=1e-5)
    assert np.argmax(x) in {(c - 2000) // 3 for c in (4365, 6255, 9536, 15000)} | \
        {(c - 2000) // 3 + d for c in (4365, 6255, 9536, 15000) for d in (-1, 1)}


def test_snip_removes_flat_baseline():
    y = np.full(500, 10.0)
    y[250] = 100
    b = snip_baseline(y)
    assert np.allclose(b[:200], 10)
    assert b[250] < 20


def test_thresholds_meet_targets_on_fit_data():
    rng = np.random.default_rng(1)
    y = rng.random(2000) < 0.3
    p = np.clip(0.3 * y + rng.normal(0.35, 0.15, 2000), 0, 1)
    t_s, t_r = choose_thresholds(p, y, vme_target=0.015, me_target=0.03)
    m = selective_metrics(y.astype(int), apply_thresholds(p, t_s, t_r))
    assert m["VME"] <= 0.015 and m["ME"] <= 0.03
    assert 0 < m["coverage"] < 1


def test_thresholds_perfect_separation_gives_full_coverage():
    y = np.array([0] * 50 + [1] * 50)
    p = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)]
    t_s, t_r = choose_thresholds(p, y)
    m = selective_metrics(y, apply_thresholds(p, t_s, t_r))
    assert m["coverage"] == 1 and m["VME"] == 0 and m["ME"] == 0


def test_splits_keep_patients_together():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(300), 2).astype(str)
    y = np.repeat(rng.random(300) < 0.3, 2).astype(int)
    tr, va, te = random_split(y, groups)
    assert not set(groups[tr]) & set(groups[te])
    assert not set(groups[tr]) & set(groups[va])
    assert len(tr) + len(va) + len(te) == len(y)

    years = np.where(np.arange(600) < 400, "2017", "2018")
    tr, va, te = temporal_split(y, groups, years)
    assert set(years[te]) == {"2018"} and "2018" not in set(years[tr])


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("synth"), seed=3)


def test_loader_and_task_arrays(synthetic_root, tmp_path):
    meta, X = load_site(synthetic_root, "DRIAMS-B", ["Escherichia coli"], cache_dir=tmp_path, verbose=False)
    assert X.shape == (len(meta), N_BINS)
    assert np.allclose(X.sum(1), 1, atol=1e-3)
    Xa, ya, ga, sub = task_arrays(meta, X, "Escherichia coli", "Ceftriaxone")
    assert set(np.unique(ya)) <= {0, 1} and len(Xa) == len(ya) == len(ga)
    # cached second load is identical
    meta2, X2 = load_site(synthetic_root, "DRIAMS-B", ["Escherichia coli"], cache_dir=tmp_path, verbose=False)
    assert np.array_equal(X, X2)


def test_end_to_end_smoke(synthetic_root, tmp_path):
    from scripts.run_baselines import main

    run_dir = main([
        "--root", str(synthetic_root), "--site", "DRIAMS-A", "--split", "temporal",
        "--external-sites", "DRIAMS-B", "--tasks", "Staphylococcus aureus:Oxacillin",
        "--models", "lr", "lgbm", "cnn", "--cnn-epochs", "2", "--device", "cpu",
        "--cache-dir", str(tmp_path / "cache"), "--out", str(tmp_path / "results"),
    ])
    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert set(metrics["model"]) == {"lr", "lgbm", "cnn"}
    assert set(metrics["eval_set"]) == {"DRIAMS-A internal", "DRIAMS-B external"}
    assert metrics["AUROC"].between(0, 1).all()
    assert (metrics[metrics["model"] == "lgbm"]["AUROC"] > 0.7).all()
    assert len(list((run_dir / "plots").glob("*.png"))) == 2
