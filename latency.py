"""Median time to classify one photo, batch size 1. Uses validation photos. Run it with nothing else on the GPU."""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config_io import load_config
from src.data import build_clinical_features, build_transforms, load_frozen_splits
from src.model import DenseNetFusion

cfg = load_config("configs/r02_full.yaml")
train_df, val_df, _ = load_frozen_splits(cfg)
_, X, prep = build_clinical_features(train_df, val_df, cfg)
_, tf = build_transforms(cfg)
paths, warm, n = list(val_df["image_path"]), 30, 200

run = Path("runs/r02_densenet_fusion_s42")
cfg["model"]["pretrained_weights"] = None
model = DenseNetFusion(X.shape[1], cfg["model"])
model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["state_dict"])
model.cuda().eval()
total, net = [], []
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    for i in range(warm + n):
        t0 = time.perf_counter()
        with Image.open(paths[i]) as im:
            img = tf(im.convert("RGB"))[None]
        t1 = time.perf_counter()
        model(img.cuda(), torch.from_numpy(X[i:i + 1]).cuda()).argmax(1).item()  # .item() waits for the GPU
        t2 = time.perf_counter()
        total.append(t2 - t0)
        net.append(t2 - t1)
with open("runs/r01_baseline_logreg_s42/model.pkl", "rb") as f:
    b1 = pickle.load(f)
cols, base = ["age", "sex", "localization"], []
for i in range(warm + n):
    row = val_df[cols].iloc[i:i + 1]
    t0 = time.perf_counter()
    b1.predict(prep.transform(row))
    base.append(time.perf_counter() - t0)
ms = lambda v: round(1000 * float(np.median(v[warm:])), 2)
out = {"r02_total_ms": ms(total), "r02_model_only_ms": ms(net), "b1_total_ms": ms(base), "photos": n, "batch_size": 1,
       "gpu": torch.cuda.get_device_name(0)}
Path("outputs").mkdir(exist_ok=True)
Path("outputs/latency.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(out)
