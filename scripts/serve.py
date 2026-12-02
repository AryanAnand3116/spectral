"""Local web app: isolate predictions and validation-run explorer.

    python scripts/train_demo_model.py      # once
    python scripts/serve.py                 # then open http://localhost:8765
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from maldi_amr.driams import encode_labels  # noqa: E402
from maldi_amr.serving import load_bundle, parse_uploaded_spectrum, predict  # noqa: E402

WEB = ROOT / "web"
BUNDLE = None
RESULTS = ROOT / "results"


def _clean(v):
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _jsonable(o):
    """Recursively convert numpy scalars and NaN/inf to plain JSON values."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def isolates():
    m = BUNDLE["holdout_meta"]
    tasks = {sp for sp, _ in BUNDLE["tasks"]}
    out = []
    for i, row in m.iterrows():
        if row["species"] not in tasks:
            continue
        out.append({"index": int(i), "code": row["code"], "species": row["species"], "year": row["year"]})
    return {"site": BUNDLE["site"], "isolates": out,
            "vme_target": BUNDLE["vme_target"], "me_target": BUNDLE["me_target"]}


def isolate(i: int):
    m = BUNDLE["holdout_meta"]
    row, x = m.iloc[i], BUNDLE["holdout_X"][i]
    result = predict(BUNDLE, x, species=row["species"])
    for c in result["calls"]:
        lab = encode_labels(pd.Series([row.get(c["antibiotic"])])).iloc[0]
        c["lab"] = None if np.isnan(lab) else ("R" if lab == 1 else "S")
    result.update(code=row["code"], lab_species=row["species"], spectrum=[round(float(v), 7) for v in x])
    return result


def runs():
    out = []
    for d in sorted(RESULTS.glob("**/metrics.csv")):
        run = d.parent
        cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
        out.append({"id": str(run.relative_to(RESULTS)).replace("\\", "/"),
                    "site": cfg.get("site"), "split": cfg.get("split"),
                    "synthetic": "synthetic" in str(cfg.get("root", "")),
                    "external": cfg.get("external_sites", [])})
    return {"runs": out[::-1]}


def run_detail(run_id: str):
    run = (RESULTS / run_id).resolve()
    if RESULTS.resolve() not in run.parents:
        raise ValueError("bad run id")
    metrics = pd.read_csv(run / "metrics.csv")
    preds = pd.read_csv(run / "predictions.csv.gz")
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    groups = []
    for (task, model, eval_set, seed), g in preds.groupby(["task", "model", "eval_set", "seed"], sort=False):
        groups.append({"task": task, "model": model, "eval_set": eval_set, "seed": int(seed),
                       "y": g["y"].astype(int).tolist(), "p": [round(float(v), 5) for v in g["p"]]})
    return {"id": run_id, "config": cfg,
            "metrics": [{k: _clean(v) for k, v in r.items()} for r in metrics.to_dict("records")],
            "predictions": groups}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, *a):
        pass

    def _json(self, obj, status=200):
        body = json.dumps(_jsonable(obj)).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/isolates":
                return self._json(isolates())
            if path.startswith("/api/isolate/"):
                return self._json(isolate(int(path.rsplit("/", 1)[1])))
            if path == "/api/runs":
                return self._json(runs())
            if path.startswith("/api/run/"):
                return self._json(run_detail(unquote(path[len("/api/run/"):])))
        except Exception as e:  # report to the page instead of dropping the connection
            return self._json({"error": str(e)}, 400)
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 20_000_000:
                raise ValueError("File is larger than 20 MB.")
            x, kind = parse_uploaded_spectrum(self.rfile.read(n).decode("utf-8", "replace"))
            result = predict(BUNDLE, x)
            result.update(code="Uploaded spectrum", input_kind=kind, lab_species=None,
                          spectrum=[round(float(v), 7) for v in x])
            for c in result["calls"]:
                c["lab"] = None
            return self._json(result)
        except Exception as e:
            return self._json({"error": str(e)}, 400)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models" / "DRIAMS-B.pkl"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if not Path(args.model).exists():
        sys.exit(f"{args.model} not found. Run: python scripts/train_demo_model.py")
    BUNDLE = load_bundle(args.model)
    print(f"Serving on http://localhost:{args.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
