"""Save the raw outputs of every trained system on one split.

  python predict.py --split val     (as often as needed)
  python predict.py --split test    (once: needs outputs/locked.json, refuses to run a second time)

Both splits go through the same code, so running it on validation is a full rehearsal of the test.
"""
import argparse
import hashlib
import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from run_all import SEEDS, SYSTEMS
from src.config_io import load_config
from src.data import build_clinical_features, build_transforms, load_metadata, read_id_file
from src.model import DenseNetFusion

OUT = Path("outputs")
B1_DIR = Path("runs/r01_baseline_logreg_s42")


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_dirs() -> dict:
    """Finished runs as {'r02_full_s42': folder, ...}."""
    found = {f"{c}_s{s}": Path("runs") / f"{n}_s{s}" for c, n in SYSTEMS.items() for s in SEEDS}
    return {k: d for k, d in found.items() if (d / "summary.json").exists()}


def check_test_lock(dirs: dict) -> None:
    """The test set opens only with every run finished, every decision locked, and no earlier test output."""
    if (OUT / "predictions_test.npz").exists():
        raise SystemExit("REFUSED: the test set was already scored. Use outputs/predictions_test.npz.")
    if len(dirs) != len(SEEDS) * len(SYSTEMS):
        raise SystemExit(f"REFUSED: only {len(dirs)} of {len(SEEDS) * len(SYSTEMS)} runs are finished.")
    if not (OUT / "locked.json").exists():
        raise SystemExit("REFUSED: outputs/locked.json is missing. Run lock.py first.")
    locked = json.loads((OUT / "locked.json").read_text(encoding="utf-8"))
    if locked["protocol_sha256"] != sha256("PROTOCOL.md"):
        raise SystemExit("REFUSED: PROTOCOL.md changed after the decisions were locked.")
    for k, d in dirs.items():
        if locked["systems"][k]["checkpoint_sha256"] != sha256(d / "best.pt"):
            raise SystemExit(f"REFUSED: the checkpoint of {k} changed after locking.")
    with (OUT / "TEST_OPENED.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} test set opened by predict.py\n")


def load_split(cfg: dict, split: str):
    """Rows of the train split and of the split to score, with a leakage check."""
    folder = Path(cfg["data"]["split_dir"])
    ids = {s: read_id_file(folder / f"{s}_ids.txt") for s in ("train", "val", "test")}
    meta = load_metadata(cfg, require_images=True).set_index("image_id")
    train_df, eval_df = meta.loc[ids["train"]].reset_index(), meta.loc[ids[split]].reset_index()
    for other in ("train", "val", "test"):
        if other != split:
            assert set(eval_df["lesion_id"]).isdisjoint(meta.loc[ids[other], "lesion_id"]), f"{split}/{other} share a lesion"
    return train_df, eval_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    split = ap.parse_args().split
    OUT.mkdir(exist_ok=True)
    dirs = run_dirs()
    if split == "test":
        check_test_lock(dirs)

    cfg = load_config("configs/r02_full.yaml")
    classes = cfg["data"]["classes"]
    train_df, df = load_split(cfg, split)
    y = np.array([classes.index(c) for c in df["dx"]])
    size = int(cfg["preprocess"]["image_size"])
    _, tf_eval = build_transforms(cfg)
    photos = []
    for p in df["image_path"]:
        with Image.open(p) as im:
            photos.append(np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR)))

    logits = {}
    device = torch.device("cuda")
    for name, folder in dirs.items():
        run_cfg = load_config(folder / "config_used.yaml")
        _, X, _ = build_clinical_features(train_df, df, run_cfg)
        run_cfg["model"]["pretrained_weights"] = None  # the checkpoint replaces every weight
        model = DenseNetFusion(n_clin=X.shape[1], model_cfg=run_cfg["model"])
        model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=False)["state_dict"])
        model.to(device).eval()
        rows, bs = [], int(run_cfg["train"]["batch_size"])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):  # same precision as W10 evaluate.py
            for i in range(0, len(df), bs):
                img = torch.stack([tf_eval(Image.fromarray(a)) for a in photos[i:i + bs]]).to(device)
                rows.append(model(img, torch.from_numpy(X[i:i + bs]).to(device)).float().cpu().numpy())
        logits[name] = np.concatenate(rows).astype(np.float64)
        print(f"scored {name} on {split}", flush=True)

    _, X, _ = build_clinical_features(train_df, df, load_config("configs/baseline_logreg.yaml"))
    with (B1_DIR / "model.pkl").open("rb") as f:
        logits["b1"] = pickle.load(f).decision_function(X)

    np.savez_compressed(
        OUT / f"predictions_{split}.npz",
        y=y, image_id=df["image_id"].to_numpy(str), lesion_id=df["lesion_id"].to_numpy(str),
        histo=(df["diagnosis_confirm_type"] == "histopathology").to_numpy(),
        confirm=df["diagnosis_confirm_type"].fillna("missing").to_numpy(str),
        **{f"logits__{k}": v for k, v in logits.items()},
    )
    print(f"saved outputs/predictions_{split}.npz: {len(df)} photos, {len(logits)} systems")


if __name__ == "__main__":
    main()
