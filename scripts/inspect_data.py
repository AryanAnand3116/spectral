"""Show which species/antibiotic pairs a site has enough labels for (to choose --tasks).

    python scripts/inspect_data.py --root data/driams --site DRIAMS-B
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maldi_amr.driams import antibiotic_columns, encode_labels, load_metadata  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/driams")
    ap.add_argument("--site", default="DRIAMS-B")
    ap.add_argument("--top-species", type=int, default=8)
    ap.add_argument("--min-class", type=int, default=20)
    args = ap.parse_args()

    meta = load_metadata(args.root, args.site)
    print(f"{args.site}: {len(meta)} spectra, years {sorted(meta['year'].unique())}\n")
    print(meta["species"].value_counts().head(args.top_species).to_string(), "\n")

    rows = []
    for sp in meta["species"].value_counts().head(args.top_species).index:
        sub = meta[meta["species"] == sp]
        for abx in antibiotic_columns(sub):
            y = encode_labels(sub[abx]).dropna()
            n_r, n_s = int(y.sum()), int((y == 0).sum())
            if min(n_r, n_s) >= args.min_class:
                rows.append({"task": f"{sp}:{abx}", "n": n_r + n_s, "n_R": n_r, "pct_R": round(100 * n_r / (n_r + n_s), 1)})
    table = pd.DataFrame(rows).sort_values("n", ascending=False)
    print(f"Tasks with >= {args.min_class} resistant and susceptible isolates:")
    print(table.to_string(index=False))
