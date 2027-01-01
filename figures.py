"""Draw the W11 figures from the saved outputs. Nothing is fitted or scored again here.

  python figures.py      -> figures/confusion_test.png, figures/reliability_test.png, figures/examples_test.png

The three example photos follow a fixed rule, not a personal choice. The model is the seed whose test
balanced accuracy is closest to the mean of the five seeds:
  correct = the malignant photo with the highest probability for its true class
  wrong   = the melanoma that was called nevus with the highest confidence
  unclear = the photo with the smallest gap between the two most likely classes
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from src.config_io import load_config
from src.data import build_clinical_features, build_transforms
from src.model import DenseNetFusion
from predict import load_split
from stats import CLASSES, MALIGNANT, load_predictions, softmax

INK, MUTED, GRID, BLUE = "#1f1f1e", "#6b6a66", "#e3e2de", "#2a78d6"
SEQ = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cfe0f6", "#86b1e8", "#2a78d6", "#154a8c"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID, "figure.dpi": 100, "savefig.dpi": 300})
OUT = Path("figures")
OUT.mkdir(exist_ok=True)
res = json.loads(Path("outputs/results_test.json").read_text(encoding="utf-8"))
full = res["systems"]["r02_full"]

# 1. confusion matrix: rows = true class, mean of the five single models
cm = np.array(full["confusion_mean"])
share = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.9, 5.0))
ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        dark = share[i, j] > 0.6
        ax.text(j, i - 0.13, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=10,
                color="white" if dark else INK, fontweight="bold" if i == j else "normal")
        ax.text(j, i + 0.22, f"{cm[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if dark else INK)
ax.set_xticks(range(7), CLASSES)
ax.set_yticks(range(7), [f"{c}  (n = {res['class_counts'][c]})" for c in CLASSES])
ax.set_xticks(np.arange(.5, 6), minor=True)
ax.set_yticks(np.arange(.5, 6), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="both", length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
fig.tight_layout()
fig.savefig(OUT / "confusion_test.png")
plt.close(fig)

# 2. reliability of the full model, photos of the five seeds pooled
fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
for ax, tag, title in zip(axes, ("before", "after"), ("Before temperature scaling", "After temperature scaling")):
    r = res["reliability"][tag]
    n, acc, conf = (np.array(r[k], float) for k in ("n", "acc", "conf"))
    m = n > 0
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.plot(conf[m], acc[m], color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1)
    ax.set_title(f"{title}\nECE = {full['ece_' + tag]['mean']:.3f}", fontsize=9, loc="left")
    ax.set_xlim(0.1, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence of the model")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Share of correct answers")
axes[0].text(0.98, 0.04, "dashed line: perfect calibration", color=MUTED, fontsize=7.5, ha="right")
fig.tight_layout()
fig.savefig(OUT / "reliability_test.png")
plt.close(fig)

# 3. example photos with Grad-CAM
info, logits = load_predictions("test")
y = info["y"]
seeds = full["metrics"]["bal_acc"]["per_seed"]
name = min(seeds, key=lambda k: abs(seeds[k] - full["metrics"]["bal_acc"]["mean"]))
T = json.loads(Path("outputs/locked.json").read_text(encoding="utf-8"))["systems"][name]["T"]
p = softmax(logits[name], T)
pred, top2 = p.argmax(1), np.sort(p, axis=1)[:, -2:]
mel, nv = CLASSES.index("mel"), CLASSES.index("nv")
rows = np.arange(len(y))
ok = np.where(np.isin(y, MALIGNANT) & (pred == y), p[rows, y], -1)
bad = np.where((y == mel) & (pred == nv), p[:, nv], -1)
picks = {"Correct": int(ok.argmax()), "Wrong": int(bad.argmax()), "Unclear": int((top2[:, 1] - top2[:, 0]).argmin())}

cfg = load_config("configs/r02_full.yaml")
train_df, df = load_split(cfg, "test")
assert list(df["image_id"]) == list(info["image_id"])
_, X, _ = build_clinical_features(train_df, df, cfg)
_, tf = build_transforms(cfg)
cfg["model"]["pretrained_weights"] = None
model = DenseNetFusion(X.shape[1], cfg["model"])
folder = Path("runs") / ("r02_densenet_fusion_s" + name.rsplit("_s", 1)[1])
model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=False)["state_dict"])
model.eval()
kept = {}


def keep(_, __, out):
    out.retain_grad()
    kept["a"] = out
    return out.clone()  # torchvision applies an in-place ReLU to this tensor


model.cnn.features.register_forward_hook(keep)
fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.9))
picked = {"model": name, "temperature": T, "photos": {}}
for col, (tag, i) in enumerate(picks.items()):
    photo = Image.open(df["image_path"][i]).convert("RGB")
    z = model(tf(photo)[None], torch.from_numpy(X[i:i + 1]))
    assert int(z.argmax()) == pred[i] and np.abs(z.detach().numpy()[0] - logits[name][i]).max() < 0.2, "not the scored model"
    model.zero_grad()
    z[0, int(pred[i])].backward()
    a, g = kept["a"][0].detach(), kept["a"].grad[0]
    cam = torch.relu((g.mean(dim=(1, 2), keepdim=True) * torch.relu(a)).sum(0))
    cam = (cam / cam.max().clamp(min=1e-12)).numpy()
    heat = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(photo.size, Image.BICUBIC)) / 255
    second = int(np.where(np.arange(len(CLASSES)) == pred[i], -1, p[i]).argmax())  # also right when two classes tie
    axes[0, col].imshow(photo)
    axes[1, col].imshow(photo)
    axes[1, col].imshow(heat, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
    axes[0, col].set_title(f"{tag}: true {CLASSES[y[i]]}\nanswer {CLASSES[pred[i]]} {p[i, pred[i]]:.1%}, then {CLASSES[second]} {p[i, second]:.1%}",
                           fontsize=7.8, loc="left")
    picked["photos"][tag] = {"image_id": str(info["image_id"][i]), "true": CLASSES[y[i]], "answer": CLASSES[pred[i]],
                             "confidence": round(float(p[i, pred[i]]), 4), "second": CLASSES[second], "p_second": round(float(p[i, second]), 4)}
axes[0, 0].set_ylabel("Photo")
axes[1, 0].set_ylabel("Grad-CAM")
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout(pad=0.6)
fig.savefig(OUT / "examples_test.png")
Path("outputs/examples.json").write_text(json.dumps(picked, indent=2) + "\n", encoding="utf-8")
print(json.dumps(picked, indent=1))
