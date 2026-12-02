"""Load DRIAMS spectra and resistance labels (Weis et al., Nature Medicine 2022).

Expected layout, as unpacked from the Dryad archives:

    <root>/DRIAMS-B/id/2018/2018_clean.csv
    <root>/DRIAMS-B/binned_6000/2018/<code>.txt

Each id CSV has one row per spectrum: ``code`` (the spectrum file name),
``species``, optionally ``case_no`` (the patient/case, used to keep one
patient's isolates on one side of a split), plus one column per antibiotic
holding ``R`` / ``I`` / ``S``.
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import N_BINS

META_COLUMNS = {
    "id", "code", "species", "laboratory_species", "case_no",
    "acquisition_date", "workstation", "year", "site", "Unnamed: 0",
}
# Same convention as the DRIAMS paper: intermediate counts as resistant.
# Anything else ("R(1)", "S(2)", "-", blank ...) is an ambiguous record -> NaN.
LABEL_MAP = {"R": 1.0, "I": 1.0, "S": 0.0}


def encode_labels(col: pd.Series) -> pd.Series:
    return col.astype("string").str.strip().map(LABEL_MAP).astype(float)


def available_years(root: str | Path, site: str) -> list[str]:
    id_dir = Path(root) / site / "id"
    if not id_dir.is_dir():
        raise FileNotFoundError(f"No id folder at {id_dir}. Is --root pointing at the folder that contains {site}/?")
    return sorted(p.name for p in id_dir.iterdir() if p.is_dir() and p.name.isdigit())


def load_metadata(root, site, years=None, id_suffix="clean") -> pd.DataFrame:
    years = years or available_years(root, site)
    frames = []
    for year in years:
        path = Path(root) / site / "id" / year / f"{year}_{id_suffix}.csv"
        df = pd.read_csv(path, low_memory=False)
        if "code" not in df.columns or "species" not in df.columns:
            raise ValueError(f"{path} lacks 'code'/'species' columns")
        df["year"] = year
        df["site"] = site
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["species"] = df["species"].astype(str).str.strip()
    return df.drop_duplicates(subset=["year", "code"]).reset_index(drop=True)


def antibiotic_columns(meta: pd.DataFrame) -> list[str]:
    return [c for c in meta.columns
            if c not in META_COLUMNS and encode_labels(meta[c]).notna().any()]


def read_spectrum_txt(path: str | Path) -> np.ndarray:
    """Read a DRIAMS-style whitespace text spectrum; header/comment lines are skipped.

    Returns an (n, k) float array. For binned files the last column is the
    intensity; for raw/preprocessed files the columns are (m/z, intensity).
    """
    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, engine="c")
    return df.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=np.float64)


def _read_binned(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    v = read_spectrum_txt(path)[:, -1]
    return v.astype(np.float32) if len(v) == N_BINS else None


def load_site(root, site, species=None, years=None, spectra_dir="binned_6000",
              cache_dir: str | Path | None = "cache", workers=8, verbose=True):
    """Return (meta, X) for one site, restricted to ``species`` if given.

    Rows whose spectrum file is missing or malformed are dropped. Binned
    matrices are cached as .npy because reading tens of thousands of text
    files is the slowest part of the pipeline.
    """
    meta = load_metadata(root, site, years)
    if species:
        meta = meta[meta["species"].isin(species)].reset_index(drop=True)
    paths = [Path(root) / site / spectra_dir / y / f"{c}.txt"
             for y, c in zip(meta["year"], meta["code"])]

    key = hashlib.sha1("|".join(map(str, paths)).encode()).hexdigest()[:12]
    cache = Path(cache_dir) / f"{site}_{spectra_dir}_{key}.npz" if cache_dir else None
    if cache and cache.exists():
        data = np.load(cache)
        X, ok = data["X"], data["ok"]
    else:
        if verbose:
            print(f"[{site}] reading {len(paths)} spectra from {spectra_dir}/ ...", flush=True)
        X = np.zeros((len(paths), N_BINS), dtype=np.float32)
        ok = np.zeros(len(paths), dtype=bool)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, v in enumerate(pool.map(_read_binned, paths)):
                if v is not None:
                    X[i], ok[i] = v, True
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, X=X, ok=ok)

    if verbose and (~ok).sum():
        print(f"[{site}] {int((~ok).sum())} spectra missing or malformed; dropped", flush=True)
    return meta[ok].reset_index(drop=True), X[ok]


def task_arrays(meta: pd.DataFrame, X: np.ndarray, species: str, antibiotic: str):
    """Select the spectra of one species with a usable label for one antibiotic."""
    if antibiotic not in meta.columns:
        return None
    y = encode_labels(meta[antibiotic]).to_numpy()
    mask = (meta["species"] == species).to_numpy() & ~np.isnan(y)
    sub = meta[mask].reset_index(drop=True)
    groups = sub["code"].astype(str)
    if "case_no" in sub.columns:  # one patient's isolates must not straddle train/test
        groups = sub["case_no"].astype("string").fillna(groups)
    groups = (sub["site"] + ":" + groups.astype(str)).to_numpy()
    return X[mask], y[mask].astype(int), groups, sub
