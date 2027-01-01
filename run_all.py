"""Train every W11 run (4 systems x 5 seeds). Safe to stop and start again: finished runs are skipped.

Usage: python run_all.py --workers 2
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEEDS = [42, 43, 44, 45, 46]
SYSTEMS = {
    "r02_full": "r02_densenet_fusion",
    "a1_no_clinical": "a1_no_clinical",
    "a2_no_class_weights": "a2_no_class_weights",
    "a3_no_pretrain": "a3_no_pretrain",
}


def run(job):
    config, name, seed = job
    folder = Path("runs") / f"{name}_s{seed}"
    if (folder / "summary.json").exists():
        print(f"skip   {folder.name} (already finished)", flush=True)
        return True
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in (1, 2):
        t0 = time.time()
        with (folder / "train.log").open("w", encoding="utf-8") as log:
            code = subprocess.call(
                [sys.executable, "-W", "ignore", "-u", "train.py", "--config", f"configs/{config}.yaml", "--seed", str(seed)],
                stdout=log, stderr=subprocess.STDOUT,
            )
        if code == 0 and (folder / "summary.json").exists():
            s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            print(f"done   {folder.name}: val_bal_acc={s['val_bal_acc']:.4f} best_epoch={s['best_epoch']} "
                  f"epochs={s['epochs_ran']} {(time.time() - t0) / 60:.1f} min", flush=True)
            return True
        print(f"FAILED {folder.name} attempt {attempt}, exit code {code}, see {folder / 'train.log'}", flush=True)
        time.sleep(20)
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    jobs = [(c, n, s) for c, n in SYSTEMS.items() for s in SEEDS]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        ok = list(pool.map(run, jobs))
    print(f"ALL RUNS: {sum(ok)}/{len(jobs)} finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
    sys.exit(0 if all(ok) else 1)
