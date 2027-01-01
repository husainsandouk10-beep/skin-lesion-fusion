"""Fit T and tau* on validation only, then lock them before the test set is opened.

Usage: python lock.py --cfn 10 --cfp 1
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from predict import run_dirs, sha256
from stats import MALIGNANT, best_threshold, fit_temperature, load_predictions, p_malignant, softmax

ap = argparse.ArgumentParser()
ap.add_argument("--cfn", type=float, required=True, help="Cost of a missed malignant lesion.")
ap.add_argument("--cfp", type=float, default=1.0, help="Cost of a false alarm.")
ap.add_argument("--out", default="outputs/locked.json")
args = ap.parse_args()
if Path("outputs/predictions_test.npz").exists():
    raise SystemExit("REFUSED: the test set was already opened, so nothing can be fitted again.")

info, logits = load_predictions("val")
y, malignant, dirs = info["y"], np.isin(info["y"], MALIGNANT), run_dirs()
systems = {}
for name, z in logits.items():
    T = fit_temperature(z, y)
    systems[name] = {"T": round(T, 4), "tau": best_threshold(p_malignant(softmax(z, round(T, 4))), malignant, args.cfn, args.cfp)}
    if name in dirs:
        systems[name]["checkpoint_sha256"] = sha256(dirs[name] / "best.pt")
locked = {
    "locked_at": datetime.now().isoformat(timespec="seconds"), "fitted_on": f"validation only, n = {len(y)}",
    "cost_fn": args.cfn, "cost_fp": args.cfp, "protocol_sha256": sha256("PROTOCOL.md"), "systems": systems,
}
Path(args.out).write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
for k, v in systems.items():
    print(f"{k:28s} T={v['T']:.3f}  tau*={v['tau']:.2f}")
