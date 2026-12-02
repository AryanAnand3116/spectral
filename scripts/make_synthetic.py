"""Write a small fake DRIAMS-shaped dataset to data/synthetic (about 1 minute)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maldi_amr.synthetic import generate  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    print(f"Synthetic data written to {generate(args.out, args.seed)}")
