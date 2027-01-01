#!/usr/bin/env python3
"""
One-time frozen split generator (W05 deduplication + StratifiedGroupKFold by lesion_id).

Creates:
  splits/v1/train_ids.txt  (8,008 image IDs)
  splits/v1/val_ids.txt    (1,001 image IDs)
  splits/v1/test_ids.txt   (1,002 image IDs, scored once in W11)
  splits/v1/manifest.json  (metadata CSV MD5, exclusion audit, split sizes)

Rule: Draw the split once and load the saved ID files in every run.
Never re-split inside training or evaluation.
"""

import argparse
import json
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from src.config_io import load_config
from src.data import compute_md5, load_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Export frozen W05 train/val/test ID files once.")
    parser.add_argument("--config", type=str, default="configs/r02_full.yaml", help="Path to YAML config file.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing split files (only use if regenerating from scratch).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    split_dir = Path(data_cfg["split_dir"])
    train_path = split_dir / "train_ids.txt"
    val_path = split_dir / "val_ids.txt"
    test_path = split_dir / "test_ids.txt"

    if (train_path.exists() or val_path.exists() or test_path.exists()) and not args.force:
        raise FileExistsError(
            f"Frozen split files already exist in '{split_dir}'. "
            "Do not re-split! Pass --force only if you intentionally want to regenerate them."
        )

    df = load_metadata(cfg, require_images=True)
    meta_md5 = compute_md5(data_cfg["metadata_csv"])

    # 1. Exact MD5 deduplication (sorted by image_id for determinism, matching W05/W09)
    df["file_hash"] = [compute_md5(p) for p in df["image_path"]]
    df_sorted = df.sort_values("image_id")
    exact_dups = df_sorted.loc[df_sorted.duplicated("file_hash", keep="first"), "image_id"].tolist()

    expected_dups = list(data_cfg["excluded_exact_dup_ids"])
    assert sorted(exact_dups) == sorted(
        expected_dups
    ), f"Exact duplicate mismatch! Found {exact_dups}, expected {expected_dups}"

    extra_excl = list(data_cfg["excluded_w05_pair_ids"])
    all_excluded = exact_dups + extra_excl
    df_clean = df[~df["image_id"].isin(all_excluded)].copy().reset_index(drop=True)

    # 2. Leak-free StratifiedGroupKFold by lesion_id (10% test locked, then 1/9 of dev = 10% val)
    split_seed = int(data_cfg["split_seed"])
    dev_idx, test_idx = next(
        StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=split_seed).split(
            df_clean, df_clean["dx"], df_clean["lesion_id"]
        )
    )
    dev_df = df_clean.iloc[dev_idx].copy()
    test_df = df_clean.iloc[test_idx].copy()

    tr_idx, va_idx = next(
        StratifiedGroupKFold(n_splits=9, shuffle=True, random_state=split_seed).split(
            dev_df, dev_df["dx"], dev_df["lesion_id"]
        )
    )
    train_df = dev_df.iloc[tr_idx].copy()
    val_df = dev_df.iloc[va_idx].copy()

    # 3. Leakage checks (lesion_id disjoint across all three splits)
    tr_lesions = set(train_df["lesion_id"])
    va_lesions = set(val_df["lesion_id"])
    te_lesions = set(test_df["lesion_id"])
    assert tr_lesions.isdisjoint(va_lesions), "train/val lesion_id overlap!"
    assert tr_lesions.isdisjoint(te_lesions), "train/test lesion_id overlap!"
    assert va_lesions.isdisjoint(te_lesions), "val/test lesion_id overlap!"

    split_dir.mkdir(parents=True, exist_ok=True)
    train_path.write_text("\n".join(train_df["image_id"].tolist()) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val_df["image_id"].tolist()) + "\n", encoding="utf-8")
    test_path.write_text("\n".join(test_df["image_id"].tolist()) + "\n", encoding="utf-8")

    manifest = {
        "metadata_csv": data_cfg["metadata_csv"],
        "metadata_md5": meta_md5,
        "raw_rows": int(len(df)),
        "excluded_exact_dup_ids": exact_dups,
        "excluded_w05_pair_ids": extra_excl,
        "clean_rows": int(len(df_clean)),
        "split_seed": split_seed,
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test_locked": int(len(test_df)),
        },
        "unique_lesions": {
            "train": int(len(tr_lesions)),
            "val": int(len(va_lesions)),
            "test_locked": int(len(te_lesions)),
        },
    }
    (split_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Saved frozen splits to '{split_dir}':")
    print(f"  train_ids.txt : {len(train_df)} rows")
    print(f"  val_ids.txt   : {len(val_df)} rows")
    print(f"  test_ids.txt  : {len(test_df)} rows (test set)")
    print(f"  metadata_md5  : {meta_md5}")


if __name__ == "__main__":
    main()
