"""Train the models the demo app serves and save them to models/<site>.pkl.

    python scripts/train_demo_model.py --root data/driams --site DRIAMS-B
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maldi_amr.serving import save_bundle, train_bundle  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/driams")
    ap.add_argument("--site", default="DRIAMS-B")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    bundle = train_bundle(args.root, args.site)
    out = args.out or f"models/{args.site}.pkl"
    save_bundle(bundle, out)
    print(f"Saved {len(bundle['tasks'])} resistance models and a species classifier to {out}")
