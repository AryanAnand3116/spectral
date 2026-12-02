"""Train and evaluate AMR baselines on DRIAMS-style data.

Examples
--------
Smoke test on the synthetic data (after scripts/make_synthetic.py):

    python scripts/run_baselines.py --root data/synthetic --site DRIAMS-A --split temporal \
        --external-sites DRIAMS-B DRIAMS-C

Real data, single site:

    python scripts/run_baselines.py --root data/driams --site DRIAMS-B --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from maldi_amr.calibration import make_calibrator  # noqa: E402
from maldi_amr.driams import load_site, task_arrays  # noqa: E402
from maldi_amr.evaluate import evaluate  # noqa: E402
from maldi_amr.models import make_model  # noqa: E402
from maldi_amr.plots import plot_task  # noqa: E402
from maldi_amr.selective import choose_thresholds  # noqa: E402
from maldi_amr.splits import grouped_subsample, random_split, temporal_split  # noqa: E402

# The three scenarios highlighted by Weis et al. 2022
DEFAULT_TASKS = [
    "Escherichia coli:Ceftriaxone",
    "Klebsiella pneumoniae:Ceftriaxone",
    "Staphylococcus aureus:Oxacillin",
]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/driams", help="folder containing DRIAMS-A/, DRIAMS-B/, ...")
    ap.add_argument("--site", default="DRIAMS-B", help="training site")
    ap.add_argument("--years", nargs="*", default=None, help="years of the training site to use (default: all)")
    ap.add_argument("--external-sites", nargs="*", default=[], help="sites used only for testing (domain shift)")
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS, help='"Species:Antibiotic" pairs')
    ap.add_argument("--models", nargs="+", default=["lr", "lgbm", "cnn"], choices=["lr", "lgbm", "cnn"])
    ap.add_argument("--split", choices=["random", "temporal"], default="random",
                    help="random: patient-grouped 60/20/20; temporal: train on earlier years, test on the last")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--calibration", choices=["platt", "isotonic"], default="platt")
    ap.add_argument("--vme-target", type=float, default=0.015, help="max very-major-error rate on validation")
    ap.add_argument("--me-target", type=float, default=0.03, help="max major-error rate on validation")
    ap.add_argument("--target-frac", type=float, default=0.0,
                    help="fraction of each external site's patients moved into train/val "
                         "(simulates fine-tuning on a little local data); the rest stays as test")
    ap.add_argument("--min-class", type=int, default=20, help="skip tasks with fewer R or S isolates than this")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--cnn-epochs", type=int, default=60)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default="results")
    return ap.parse_args(argv)


def _enough(y, k):
    return y is not None and min((y == 1).sum(), (y == 0).sum()) >= k


def main(argv=None):
    args = parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # show progress even when piped to a file
    run_dir = Path(args.out) / f"{args.site}_{args.split}_{datetime.now():%Y%m%d-%H%M%S}"
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    species = sorted({t.split(":", 1)[0] for t in args.tasks})
    meta, X = load_site(args.root, args.site, species, args.years, cache_dir=args.cache_dir)
    external = {s: load_site(args.root, s, species, None, cache_dir=args.cache_dir) for s in args.external_sites}

    records, pred_frames = [], []
    for task in args.tasks:
        sp, abx = task.split(":", 1)
        arr = task_arrays(meta, X, sp, abx)
        if arr is None or not _enough(arr[1], args.min_class):
            print(f"skip {task}: missing column or fewer than {args.min_class} R/S isolates at {args.site}")
            continue
        Xa, ya, ga, suba = arr
        ext = {}
        for s, (m, x) in external.items():
            a = task_arrays(m, x, sp, abx)
            if a is not None and _enough(a[1], 5):
                ext[s] = a
            else:
                print(f"  {task}: not enough labelled data at external site {s}")
        print(f"\n=== {task}: {len(ya)} isolates, {ya.mean():.1%} resistant ===")

        for seed in args.seeds:
            if args.split == "temporal":
                tr, va, te = temporal_split(ya, ga, suba["year"].to_numpy(), seed=seed)
            else:
                tr, va, te = random_split(ya, ga, seed=seed)
            X_tr, y_tr, X_va, y_va = Xa[tr], ya[tr], Xa[va], ya[va]
            eval_sets = {f"{args.site} internal": (Xa[te], ya[te])}

            for s, (Xe, ye, ge, _) in ext.items():
                rest = np.arange(len(ye))
                if args.target_frac > 0:
                    pick, rest = grouped_subsample(ge, args.target_frac, seed)
                    p_tr, p_va = grouped_subsample(ge[pick], 0.7, seed + 1)
                    X_tr = np.concatenate([X_tr, Xe[pick[p_tr]]])
                    y_tr = np.concatenate([y_tr, ye[pick[p_tr]]])
                    X_va = np.concatenate([X_va, Xe[pick[p_va]]])
                    y_va = np.concatenate([y_va, ye[pick[p_va]]])
                eval_sets[f"{s} external"] = (Xe[rest], ye[rest])

            val_n_r = int(y_va.sum())
            if val_n_r < 1 / args.vme_target:
                print(f"  note: only {val_n_r} resistant isolates in validation; a VME target of "
                      f"{args.vme_target:.1%} needs >= {int(np.ceil(1 / args.vme_target))} to allow even one "
                      "miss, so t_S falls back to the lowest resistant score and will be noisy")
            for model_name in args.models:
                t0 = time.time()
                model = make_model(model_name, seed=seed, device=args.device,
                                   cnn_epochs=args.cnn_epochs).fit(X_tr, y_tr, X_va, y_va)
                fit_s = time.time() - t0
                z_va = model.decision_function(X_va)
                cal = make_calibrator(args.calibration).fit(z_va, y_va)
                t_s, t_r = choose_thresholds(cal.predict_proba(z_va), y_va, args.vme_target, args.me_target)

                for name, (Xe, ye) in eval_sets.items():
                    p = cal.predict_proba(model.decision_function(Xe))
                    rec = evaluate(ye, p, t_s, t_r)
                    rec.update(task=task, model=model_name, seed=seed, eval_set=name,
                               n_train=len(y_tr), val_n_R=val_n_r, fit_seconds=round(fit_s, 1))
                    records.append(rec)
                    pred_frames.append(pd.DataFrame(
                        {"task": task, "model": model_name, "seed": seed, "eval_set": name, "y": ye, "p": p}))
                    print(f"  seed {seed} {model_name:5s} {name:22s} AUROC {rec['AUROC']:.3f}  "
                          f"ECE {rec['ECE']:.3f}  coverage {rec['coverage']:.2f}  "
                          f"VME {rec['VME']:.3f}  ME {rec['ME']:.3f}  ({fit_s:.0f}s)")

    if not records:
        print("No task had enough data; nothing to report.")
        return run_dir

    metrics = pd.DataFrame(records)
    lead = ["task", "eval_set", "model", "seed"]
    metrics = metrics[lead + [c for c in metrics.columns if c not in lead]]
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    preds = pd.concat(pred_frames, ignore_index=True)
    preds.to_csv(run_dir / "predictions.csv.gz", index=False)

    cols = ["AUROC", "AUPRC", "Brier", "ECE", "coverage", "VME", "ME", "accuracy_covered"]
    summary = metrics.groupby(["task", "eval_set", "model"], sort=False)[cols].agg(["mean", "std"])
    summary.to_csv(run_dir / "summary.csv")

    first = preds[preds["seed"] == args.seeds[0]]
    for (task, eval_set), g in first.groupby(["task", "eval_set"], sort=False):
        plot_task(g, task, eval_set, run_dir / "plots")

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print("\nMean over seeds:\n")
        print(metrics.groupby(["task", "eval_set", "model"], sort=False)[cols].mean())
    print(f"\nResults written to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
