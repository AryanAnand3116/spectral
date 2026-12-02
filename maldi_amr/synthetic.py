"""Generate a small fake dataset with the DRIAMS folder layout.

It exists so the whole pipeline can be exercised before you download DRIAMS.
Numbers obtained on it mean nothing biologically, but it deliberately mimics
three things that matter on real data:

* Clonal confounding: each species has a few clones, and resistance rates
  differ by clone. Only some drugs also get a direct resistance marker peak
  (like the PSM-mec peak in MRSA). Ciprofloxacin gets none, because its
  resistance comes from point mutations that MALDI-TOF cannot see. Any signal
  for it comes from clone structure alone.
* Patients: one patient contributes several isolates, so a split that
  ignores ``case_no`` leaks.
* Site shift: each site has its own m/z calibration offset, noise level and
  clone mix.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import N_BINS

SPECIES = {"Escherichia coli": 0.45, "Klebsiella pneumoniae": 0.2, "Staphylococcus aureus": 0.35}
# antibiotic -> (species it is reported for, has a direct marker peak?)
ANTIBIOTICS = {
    "Ceftriaxone": (["Escherichia coli", "Klebsiella pneumoniae"], True),
    "Ciprofloxacin": (list(SPECIES), False),
    "Oxacillin": (["Staphylococcus aureus"], True),
}
SITES = {  # name: (years and isolates per year, m/z shift in bins, noise, clone-mix concentration)
    "DRIAMS-A": ({"2017": 900, "2018": 900}, 0, 0.02, 5.0),
    "DRIAMS-B": ({"2018": 500}, 1, 0.03, 1.0),
    "DRIAMS-C": ({"2018": 500}, -1, 0.05, 1.0),
}
N_CLONES = 6


def _peak_positions(rng, n):
    return (40 + (N_BINS - 80) * rng.beta(1.3, 3.0, size=n)).astype(int)


def _world(rng):
    """Species/clone peak sets and resistance structure shared by all sites."""
    world = {}
    for sp in SPECIES:
        base = _peak_positions(rng, 45)
        base_int = rng.lognormal(0, 0.8, size=len(base))
        clones = []
        for _ in range(N_CLONES):
            extra = _peak_positions(rng, 3)
            drop = rng.choice(len(base), size=2, replace=False)
            clones.append((extra, drop))
        res = {}
        for abx, (species, has_marker) in ANTIBIOTICS.items():
            if sp in species:
                res[abx] = {
                    "clone_p": rng.beta(0.7, 1.3, size=N_CLONES),
                    "marker": _peak_positions(rng, 1)[0] if has_marker else None,
                }
        world[sp] = {"base": base, "base_int": base_int, "clones": clones, "res": res}
    return world


def _render(rng, peaks, intens, shift, noise):
    x = np.zeros(N_BINS)
    offsets = np.arange(-6, 7)
    pos = np.clip(peaks + shift + rng.integers(-1, 2, size=len(peaks)), 6, N_BINS - 7)
    sigma = 0.8 + 1.5 * pos / N_BINS
    w = np.exp(-0.5 * (offsets[None, :] / sigma[:, None]) ** 2)
    np.add.at(x, pos[:, None] + offsets[None, :], intens[:, None] * w)
    x += noise * np.abs(rng.normal(size=N_BINS)) * x.mean()
    return x / x.sum()


def _label_str(rng, r):
    u = rng.random()
    if u < 0.03:
        return ""
    if u < 0.05:
        return "R(1)"  # ambiguous record, should become NaN
    if r and rng.random() < 0.05:
        return "I"
    return "R" if r else "S"


def generate(out_root: str | Path = "data/synthetic", seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    world = _world(rng)
    out_root = Path(out_root)
    case_counter = 0
    for site, (years, shift, noise, mix_conc) in SITES.items():
        clone_mix = {sp: rng.dirichlet(np.full(N_CLONES, mix_conc)) for sp in SPECIES}
        for year, n in years.items():
            rows = []
            spec_dir = out_root / site / "binned_6000" / year
            spec_dir.mkdir(parents=True, exist_ok=True)
            while len(rows) < n:
                case_counter += 1
                sp = rng.choice(list(SPECIES), p=list(SPECIES.values()))
                w = world[sp]
                clone = rng.choice(N_CLONES, p=clone_mix[sp])
                resistant = {a: rng.random() < r["clone_p"][clone] for a, r in w["res"].items()}
                for _ in range(rng.integers(1, 4)):  # isolates per patient
                    extra, drop = w["clones"][clone]
                    keep = np.ones(len(w["base"]), bool)
                    keep[drop] = False
                    peaks = np.concatenate([w["base"][keep], extra])
                    intens = np.concatenate([w["base_int"][keep], rng.lognormal(0, 0.5, len(extra))])
                    for abx, r in w["res"].items():
                        if r["marker"] is not None and rng.random() < (0.6 if resistant[abx] else 0.05):
                            peaks = np.append(peaks, r["marker"])
                            intens = np.append(intens, rng.lognormal(-0.7, 0.4))
                    intens = intens * rng.lognormal(0, 0.3, len(intens))
                    present = rng.random(len(peaks)) > 0.08
                    x = _render(rng, peaks[present], intens[present], shift, noise)

                    code = "".join(rng.choice(list("0123456789abcdef"), 32))
                    body = "\n".join(f"{i} {v:.6e}" for i, v in enumerate(x))
                    (spec_dir / f"{code}.txt").write_text(" bin_index binned_intensity\n" + body + "\n")
                    row = {"code": code, "species": sp, "laboratory_species": sp, "case_no": f"C{case_counter:06d}"}
                    for abx in ANTIBIOTICS:
                        row[abx] = _label_str(rng, resistant[abx]) if abx in resistant else ""
                    rows.append(row)
            id_dir = out_root / site / "id" / year
            id_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(id_dir / f"{year}_clean.csv", index=False)
    return out_root
