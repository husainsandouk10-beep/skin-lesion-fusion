"""Compute every W11 number from the saved outputs. Nothing is fitted here.

  python analyze.py --split val     rehearsal
  python analyze.py --split test    final results -> outputs/results_test.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from stats import (CLASSES, MALIGNANT, alarm_metrics, confusion, ece, ece_bins, from_confusion, interval,
                   lesion_weights, load_predictions, mcnemar, p_malignant, softmax, two_sided_p)

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["val", "test"], required=True)
ap.add_argument("--locked", default="outputs/locked.json")
args = ap.parse_args()

info, logits = load_predictions(args.split)
locked = json.loads(Path(args.locked).read_text(encoding="utf-8"))
y, histo, malignant = info["y"], info["histo"], np.isin(info["y"], MALIGNANT)

# One entry per trained model: predicted class, malignant alarm at tau* and at 0.50, calibration
models = {}
for name, z in logits.items():
    L = locked["systems"][name]
    p1, pT = softmax(z), softmax(z, L["T"])
    pm = p_malignant(pT)
    models[name] = {"pred": z.argmax(axis=1), "alarm": pm >= L["tau"], "alarm50": pm >= 0.5,
                    "ece_before": ece(p1, y), "ece_after": ece(pT, y), "T": L["T"], "tau": L["tau"], "p1": p1, "pT": pT}
models["b0"] = {"pred": np.zeros(len(y), int)}


def score(m, w=None):
    out = from_confusion(confusion(y, m["pred"], w))
    out["histo_bal_acc"] = from_confusion(confusion(y[histo], m["pred"][histo], None if w is None else w[histo]))["bal_acc"]
    for key, tag in (("alarm", ""), ("alarm50", "_at50")):
        if key in m:
            out.update({k + tag: v for k, v in alarm_metrics(m[key], malignant, w).items()})
    return out


groups = {}
for name in models:
    groups.setdefault(name.rsplit("_s", 1)[0], []).append(name)
point = {n: score(m) for n, m in models.items()}
METRICS = {g: list(point[names[0]]) for g, names in groups.items()}

# Lesion bootstrap: the same resample is used for every system, so differences are paired
boot = {g: {k: [] for k in METRICS[g]} for g in groups}
for w in lesion_weights(info["lesion_id"]):
    for g, names in groups.items():
        s = [score(models[n], w) for n in names]
        for k in METRICS[g]:
            boot[g][k].append(np.mean([v[k] for v in s]))

res = {"split": args.split, "n_photos": len(y), "n_lesions": len(np.unique(info["lesion_id"])),
       "n_histo": int(histo.sum()), "class_counts": dict(zip(CLASSES, np.bincount(y, minlength=7).tolist())),
       "cost_fn": locked["cost_fn"], "cost_fp": locked["cost_fp"], "locked_at": locked["locked_at"], "systems": {}}
for g, names in groups.items():
    r = {"seeds": len(names), "metrics": {}}
    for k in METRICS[g]:
        v = [float(point[n][k]) for n in names]
        r["metrics"][k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                           "ci95": interval(boot[g][k]), "per_seed": dict(zip(names, v))}
    if "T" in models[names[0]]:
        for k in ("ece_before", "ece_after", "T", "tau"):
            v = [models[n][k] for n in names]
            r[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "values": [float(x) for x in v]}
    r["per_class_recall"] = {c: float(np.mean([np.mean(models[n]["pred"][y == i] == i) for n in names])) for i, c in enumerate(CLASSES)}
    r["nv_recall_by_confirmation"] = {
        str(t): {"n": int(((y == 0) & (info["confirm"] == t)).sum()),
                 "recall": float(np.mean([np.mean(models[n]["pred"][(y == 0) & (info["confirm"] == t)] == 0) for n in names]))}
        for t in np.unique(info["confirm"][y == 0])}
    r["confusion_mean"] = np.mean([confusion(y, models[n]["pred"]) for n in names], axis=0).round(2).tolist()
    res["systems"][g] = r


def paired(a, b):
    """b minus a on the same resamples."""
    out = {}
    for k in METRICS[b]:
        if k in METRICS[a]:
            d = np.array(boot[b][k]) - np.array(boot[a][k])
            out[k] = {"diff": res["systems"][b]["metrics"][k]["mean"] - res["systems"][a]["metrics"][k]["mean"],
                      "ci95": interval(d), "p": two_sided_p(d)}
    return out


full = "r02_full"
res["main_comparison"] = paired("b1", full)
res["ablations"] = {g: paired(full, g) for g in groups if g.startswith("a")}
d = {k: np.array(boot[full][k + "_at50"]) - np.array(boot[full][k]) for k in ("mal_recall", "mal_precision")}
m = res["systems"][full]["metrics"]
res["ablations"]["a4_no_threshold"] = {
    k: {"diff": m[k + "_at50"]["mean"] - m[k]["mean"], "ci95": interval(v), "p": two_sided_p(v)} for k, v in d.items()}
b1_right = models["b1"]["pred"] == y
res["mcnemar_vs_b1"] = {n: mcnemar(b1_right, models[n]["pred"] == y) for n in groups[full]}

# Reliability of the full system, photos of the 5 seeds pooled
yy = np.tile(y, len(groups[full]))
res["reliability"] = {}
for tag, key in (("before", "p1"), ("after", "pT")):
    n, acc, conf = ece_bins(np.concatenate([models[s][key] for s in groups[full]]), yy)
    res["reliability"][tag] = {"n": n.tolist(), "acc": np.nan_to_num(acc, nan=-1).tolist(), "conf": np.nan_to_num(conf, nan=-1).tolist()}

Path(f"outputs/results_{args.split}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
print(f"{args.split}: {len(y)} photos, {res['n_lesions']} lesions")
for g, r in res["systems"].items():
    b = r["metrics"]["bal_acc"]
    e = f"ECE {r['ece_before']['mean']:.3f}->{r['ece_after']['mean']:.3f}" if "T" in r else ""
    print(f"  {g:22s} seeds={r['seeds']} bal_acc={b['mean']:.4f}±{b['sd']:.4f} CI[{b['ci95'][0]:.3f},{b['ci95'][1]:.3f}] "
          f"F1={r['metrics']['macro_f1']['mean']:.3f} histo={r['metrics']['histo_bal_acc']['mean']:.3f} {e}")
c = res["main_comparison"]["bal_acc"]
print(f"  R02 - B1: {c['diff']:+.4f} CI[{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}] p={c['p']:.4f}")
for g, a in res["ablations"].items():
    for k in ("bal_acc", "mal_recall", "mal_precision"):
        if k in a:
            print(f"  {g} - full, {k}: {a[k]['diff']:+.4f} CI[{a[k]['ci95'][0]:+.3f},{a[k]['ci95'][1]:+.3f}]")
