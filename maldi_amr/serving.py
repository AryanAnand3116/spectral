"""Train, save and apply the models behind the demo app.

The demo bundle holds, for one site:

* a species classifier (logistic regression over all species with enough spectra)
* one calibrated logistic-regression resistance model per species/antibiotic,
  with VME/ME-targeted abstention thresholds
* a patient-level holdout (20%) never used for training, which the app lists
  as its worklist so the displayed calls are honest out-of-sample predictions
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from . import MZ_MIN, BIN_WIDTH, N_BINS
from .calibration import PlattCalibrator
from .driams import antibiotic_columns, encode_labels, load_site, task_arrays
from .models import LogRegClassifier
from .preprocess import preprocess_raw
from .selective import apply_thresholds, choose_thresholds
from .splits import _grouped_holdout, grouped_subsample

EXCLUDED_SPECIES = {"no peaks found", "nan", ""}


def _groups(meta):
    g = meta["code"].astype(str)
    if "case_no" in meta.columns:
        g = meta["case_no"].astype("string").fillna(g).astype(str)
    return g.to_numpy()


def train_bundle(root, site, min_class=15, min_species=40, seed=0, vme_target=0.015, me_target=0.03):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    meta, X = load_site(root, site)
    keep_rows = ~meta["species"].isin(EXCLUDED_SPECIES).to_numpy()
    meta, X = meta[keep_rows].reset_index(drop=True), X[keep_rows]
    hold, pool = grouped_subsample(_groups(meta), 0.2, seed)

    counts = meta.iloc[pool]["species"].value_counts()
    species_list = sorted(counts[counts >= min_species].index)
    sp_mask = meta.iloc[pool]["species"].isin(species_list).to_numpy()
    sp_idx = pool[sp_mask]
    species_clf = make_pipeline(FunctionTransformer(np.sqrt), StandardScaler(),
                                LogisticRegression(C=0.01, max_iter=3000))
    species_clf.fit(X[sp_idx], meta["species"].iloc[sp_idx])
    print(f"species classifier: {len(species_list)} species, {len(sp_idx)} spectra")

    pool_meta, pool_X = meta.iloc[pool].reset_index(drop=True), X[pool]
    tasks = {}
    for sp in species_list:
        sub = pool_meta[pool_meta["species"] == sp]
        for abx in antibiotic_columns(sub):
            y = encode_labels(sub[abx]).dropna()
            if min(y.sum(), (y == 0).sum()) < min_class:
                continue
            Xa, ya, ga, _ = task_arrays(pool_meta, pool_X, sp, abx)
            tr, va = _grouped_holdout(ya, ga, 0.25, seed)
            model = LogRegClassifier().fit(Xa[tr], ya[tr], Xa[va], ya[va])
            z_va = model.decision_function(Xa[va])
            cal = PlattCalibrator().fit(z_va, ya[va])
            t_s, t_r = choose_thresholds(cal.predict_proba(z_va), ya[va], vme_target, me_target)
            tasks[(sp, abx)] = {"model": model, "cal": cal, "t_S": t_s, "t_R": t_r,
                                "n_train": int(len(tr)), "n_val_R": int(ya[va].sum()),
                                "prevalence_R": float(ya.mean())}
            print(f"  {sp} / {abx}: n={len(ya)}, R={ya.mean():.0%}")

    keep = ["code", "species", "year", "site"] + [c for c in antibiotic_columns(meta)]
    holdout = meta.iloc[hold][keep].reset_index(drop=True)
    return {"site": site, "species_clf": species_clf, "species_list": species_list, "tasks": tasks,
            "holdout_meta": holdout, "holdout_X": X[hold].astype(np.float32),
            "vme_target": vme_target, "me_target": me_target}


def save_bundle(bundle, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(bundle, f)


def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_uploaded_spectrum(text: str) -> tuple[np.ndarray, str]:
    """Accept either a 6000-bin DRIAMS file or a raw 'm/z intensity' spectrum."""
    rows = []
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue
    if not rows:
        raise ValueError("No numeric rows found. Expected 'm/z intensity' pairs or a 6000-bin DRIAMS file.")
    arr = np.array(rows, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Rows have different numbers of columns.")
    if len(arr) == N_BINS and arr.shape[1] <= 2:
        return arr[:, -1].astype(np.float32), "binned"
    if arr.shape[1] < 2:
        raise ValueError("A raw spectrum needs two columns: m/z and intensity.")
    if arr[:, 0].max() < MZ_MIN:
        raise ValueError("m/z values end below 2,000 Da; this does not look like a bacterial MALDI-TOF profile.")
    return preprocess_raw(arr[:, 0], arr[:, 1]), "raw, preprocessed here"


def _evidence(task, x, k=6):
    """Bins with the largest signed contribution to the logistic-regression logit."""
    pipe = task["model"].pipe
    sqrt_t, scaler, lr = pipe.steps[0][1], pipe.steps[1][1], pipe.steps[2][1]
    z = scaler.transform(sqrt_t.transform(x[None, :]))[0]
    contrib = lr.coef_[0] * z
    out = []
    for sign, idx in (("R", np.argsort(-contrib)[:k]), ("S", np.argsort(contrib)[:k])):
        for i in idx:
            c = contrib[i]
            if (sign == "R" and c > 0) or (sign == "S" and c < 0):
                out.append({"bin": int(i), "mz": MZ_MIN + BIN_WIDTH * i + BIN_WIDTH / 2,
                            "toward": sign, "weight": float(abs(c))})
    return out


def predict(bundle, x: np.ndarray, species: str | None = None):
    probs = bundle["species_clf"].predict_proba(x[None, :])[0]
    classes = bundle["species_clf"].classes_
    order = np.argsort(-probs)[:3]
    species_guess = [{"species": str(classes[i]), "p": float(probs[i])} for i in order]
    species = species or species_guess[0]["species"]

    calls = []
    for (sp, abx), task in sorted(bundle["tasks"].items()):
        if sp != species:
            continue
        p = float(task["cal"].predict_proba(task["model"].decision_function(x[None, :]))[0])
        call = {-1: "wait", 0: "S", 1: "R"}[int(apply_thresholds([p], task["t_S"], task["t_R"])[0])]
        calls.append({"antibiotic": abx, "p_R": p, "call": call, "t_S": task["t_S"], "t_R": task["t_R"],
                      "n_train": task["n_train"], "n_val_R": task["n_val_R"],
                      "evidence": _evidence(task, x)})
    return {"species": species, "species_guess": species_guess, "calls": calls}
