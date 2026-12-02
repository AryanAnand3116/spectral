"""Convert raw spectra (text: m/z intensity per line) into DRIAMS-style 6000-bin files.

Use this for your own lab's spectra so they match what the models were trained on.
Bruker fid/acqu folders must first be exported to text (e.g. with MALDIquantForeign in R).

    python scripts/preprocess_raw.py --in my_lab/raw/2025 --out data/local/LOCAL/binned_6000/2025
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maldi_amr.driams import read_spectrum_txt  # noqa: E402
from maldi_amr.preprocess import preprocess_raw  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="folder of raw .txt spectra")
    ap.add_argument("--out", required=True, help="output folder for binned .txt files")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.inp).glob("*.txt"))
    for i, f in enumerate(files, 1):
        arr = read_spectrum_txt(f)
        binned = preprocess_raw(arr[:, 0], arr[:, 1])
        body = "\n".join(f"{j} {v:.6e}" for j, v in enumerate(binned))
        (out / f.name).write_text(" bin_index binned_intensity\n" + body + "\n")
        if i % 500 == 0:
            print(f"{i}/{len(files)}")
    print(f"Wrote {len(files)} binned spectra to {out}")
