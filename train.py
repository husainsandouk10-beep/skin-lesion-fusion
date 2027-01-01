#!/usr/bin/env python3
"""
Reproducible single-seed training script (W10 Reproducible Methods).

Reads all hyperparameters from a YAML config, loads frozen splits from splits/v1/,
seeds Python/NumPy/PyTorch/cuDNN deterministically, trains on train_ids.txt,
selects the best checkpoint on val_ids.txt ONLY (test stays strictly locked),
and saves a copy of the exact config alongside logs and checkpoint.

Usage:
  python train.py --config configs/r02_full.yaml --seed 42
  python train.py --config configs/baseline_logreg.yaml --seed 42
"""

import argparse
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

from src.config_io import load_config, save_config
from src.data import build_clinical_features, build_transforms, load_frozen_splits, load_image_cache, make_skin_dataset
from src.metrics import compute_all_val_metrics
from src.seed import make_torch_generator, seed_worker, set_seed


def resolve_amp_dtype(device, precision: str):
    """Select AMP autocast dtype cleanly across RTX 4060 (bf16), T4 (fp16), and CPU (fp32)."""
    import torch

    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32
    if precision == "bf16":
        return True, torch.bfloat16
    if precision == "fp16":
        return True, torch.float16
    # auto_bf16: match W09 RTX 4060 bfloat16 when supported; fall back to fp16 on T4/older GPUs
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def save_with_retry(obj, path: Path, tries: int = 30) -> None:
    """Write the checkpoint; wait and try again if OneDrive is holding the file."""
    import torch

    tmp = path.with_suffix(".tmp")
    for k in range(tries):
        try:
            torch.save(obj, tmp)
            tmp.replace(path)
            return
        except (OSError, RuntimeError):
            if k == tries - 1:
                raise
            time.sleep(2)


def train_logreg_baseline(cfg: dict, seed: int, run_dir: Path) -> dict:
    """Train and log the frozen W07 LogisticRegression baseline (R01) on 10 clinical features."""
    t0 = time.perf_counter()
    train_df, val_df, n_test_locked = load_frozen_splits(cfg, require_images=False)
    X_train, X_val, _ = build_clinical_features(train_df, val_df, cfg)

    classes = cfg["data"]["classes"]
    rare_classes = cfg["data"]["rare_classes"]
    y_tr = np.array([classes.index(c) for c in train_df["dx"]], dtype=np.int64)
    y_va = np.array([classes.index(c) for c in val_df["dx"]], dtype=np.int64)
    histo_mask_val = (val_df["diagnosis_confirm_type"] == "histopathology").to_numpy()

    m_cfg = cfg["model"]
    clf = LogisticRegression(
        C=float(m_cfg["C"]),
        penalty=str(m_cfg.get("penalty", "l2")),
        solver=str(m_cfg.get("solver", "lbfgs")),
        class_weight=m_cfg["class_weight"],
        max_iter=int(m_cfg["max_iter"]),
        random_state=seed,
    )
    clf.fit(X_train, y_tr)
    preds = clf.predict(X_val)
    metrics = compute_all_val_metrics(y_va, preds, classes, rare_classes, histo_mask=histo_mask_val)

    with (run_dir / "model.pkl").open("wb") as f:
        pickle.dump(clf, f)

    elapsed_sec = time.perf_counter() - t0
    summary = {
        "run_name": cfg["run_name"],
        "model_family": "logreg_clinical",
        "seed": seed,
        "best_epoch": 0,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test_locked": n_test_locked},
        "elapsed_sec": round(elapsed_sec, 2),
        **{k: round(v, 4) for k, v in metrics.items()},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def train_densenet_fusion(cfg: dict, seed: int, run_dir: Path) -> dict:
    """Train DenseNet-121 + 10 Clinical Features on frozen train/val splits."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from src.model import DenseNetFusion

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df, val_df, n_test_locked = load_frozen_splits(cfg, require_images=True)
    X_train, X_val, _ = build_clinical_features(train_df, val_df, cfg)

    classes = cfg["data"]["classes"]
    rare_classes = cfg["data"]["rare_classes"]
    y_tr = np.array([classes.index(c) for c in train_df["dx"]], dtype=np.int64)
    y_va = np.array([classes.index(c) for c in val_df["dx"]], dtype=np.int64)
    histo_mask_val = (val_df["diagnosis_confirm_type"] == "histopathology").to_numpy()

    tf_tr, tf_eval = build_transforms(cfg)
    cache = load_image_cache(cfg)
    t_cfg = cfg["train"]
    pin = device.type == "cuda"
    batch_size = int(t_cfg["batch_size"])
    num_workers = int(t_cfg.get("num_workers", 0))

    dl_tr = DataLoader(
        make_skin_dataset(train_df["image_path"], X_train, y_tr, tf_tr, cache),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        worker_init_fn=seed_worker,
        generator=make_torch_generator(seed),
    )
    dl_val = DataLoader(
        make_skin_dataset(val_df["image_path"], X_val, y_va, tf_eval, cache),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    weights = compute_class_weight(
        t_cfg.get("class_weight_mode", "balanced"),
        classes=np.arange(len(classes)),
        y=y_tr,
    )
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    model = DenseNetFusion(n_clin=X_train.shape[1], model_cfg=cfg["model"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg["weight_decay"]),
        betas=tuple(float(b) for b in t_cfg.get("betas", [0.9, 0.999])),
        eps=float(t_cfg.get("eps", 1e-8)),
    )

    use_amp, amp_dtype = resolve_amp_dtype(device, str(t_cfg.get("precision", "auto_bf16")))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    epochs = int(t_cfg["epochs"])
    patience = int(t_cfg["patience"])
    monitor_key = str(t_cfg.get("early_stop_metric", "val_bal_acc"))

    best_score, best_epoch, bad_epochs = -1.0, 0, 0
    best_metrics: dict = {}
    rows: list[dict] = []
    log_path = run_dir / "epoch_log.csv"
    ckpt_path = run_dir / "best.pt"

    print(
        f"Training {cfg['run_name']} | seed={seed} | device={device} | "
        f"amp={use_amp} ({amp_dtype}) | train={len(train_df)}, val={len(val_df)}, test={n_test_locked} (LOCKED)"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for im, tb, yy in dl_tr:
            im = im.to(device, non_blocking=pin)
            tb = tb.to(device, non_blocking=pin)
            yy = yy.to(device, non_blocking=pin)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss = loss_fn(model(im, tb), yy)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tr_loss += loss.item() * len(yy)
            n_tr += len(yy)
        tr_loss /= max(n_tr, 1)

        model.eval()
        va_loss_sum, n_obs, preds, targets = 0.0, 0, [], []
        with torch.no_grad():
            for im, tb, yy in dl_val:
                im = im.to(device, non_blocking=pin)
                tb = tb.to(device, non_blocking=pin)
                yy = yy.to(device, non_blocking=pin)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(im, tb)
                    v_loss = loss_fn(out, yy)
                va_loss_sum += v_loss.item() * len(yy)
                n_obs += len(yy)
                preds.extend(out.argmax(1).cpu().numpy())
                targets.extend(yy.cpu().numpy())
        va_loss = va_loss_sum / max(n_obs, 1)
        va_m = compute_all_val_metrics(targets, preds, classes, rare_classes, histo_mask=histo_mask_val)

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "val_loss": round(va_loss, 6),
            **{k: round(v, 6) for k, v in va_m.items()},
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(log_path, index=False)

        score = va_m[monitor_key]
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | "
            f"val_bal_acc={va_m['val_bal_acc']:.4f} | val_macro_f1={va_m['val_macro_f1']:.4f}"
        )

        if score > best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            best_metrics = va_m
            save_with_retry(
                {
                    "epoch": epoch,
                    "seed": seed,
                    "metrics": va_m,
                    "state_dict": model.state_dict(),
                    "cfg": cfg,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch t*={best_epoch}).")
                break

    elapsed_sec = time.perf_counter() - t0
    summary = {
        "run_name": cfg["run_name"],
        "model_family": "densenet_fusion",
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_ran": len(rows),
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test_locked": n_test_locked},
        "elapsed_sec": round(elapsed_sec, 2),
        **{k: round(v, 4) for k, v in best_metrics.items()},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one config and one seed reproducibly.")
    parser.add_argument("--config", type=str, default="configs/r02_full.yaml", help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override seed from config.yaml.")
    parser.add_argument("--epochs", type=int, default=None, help="Only for code checks: stop after this many epochs.")
    parser.add_argument("--runs-dir", type=str, default=None, help="Only for code checks: save somewhere else.")
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    seed = int(args.seed) if args.seed is not None else int(cfg["seed"])
    cfg["seed"] = seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.runs_dir is not None:
        cfg["output"]["runs_dir"] = args.runs_dir

    family = cfg["model_family"]
    set_seed(seed, use_torch=(family != "logreg_clinical"))

    runs_root = Path(cfg["output"]["runs_dir"])
    run_dir = runs_root / f"{cfg['run_name']}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config_used.yaml")

    if family == "logreg_clinical":
        summary = train_logreg_baseline(cfg, seed, run_dir)
    elif family == "densenet_fusion":
        summary = train_densenet_fusion(cfg, seed, run_dir)
    else:
        raise ValueError(f"Unknown model_family in config: {family}")

    print("\n=== RUN COMPLETE (VALIDATION ONLY; TEST LOCKED UNTIL W11) ===")
    print(json.dumps(summary, indent=2))
    print(f"Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
