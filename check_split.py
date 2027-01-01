"""Check the fixed split: the share of each disease in the three parts, and no shared lesion.

  python check_split.py

It only reads the metadata file and the lists in splits/v1/. It opens no photo and no model, and it saves nothing.
"""
from itertools import combinations
from pathlib import Path

from src.config_io import load_config
from src.data import load_metadata, read_id_file

PARTS = {"training": "train", "validation": "val", "test": "test"}


def main() -> None:
    cfg = load_config("configs/r02_full.yaml")
    folder = Path(cfg["data"]["split_dir"])
    meta = load_metadata(cfg, require_images=False).set_index("image_id")
    parts = {name: meta.loc[read_id_file(folder / f"{short}_ids.txt")] for name, short in PARTS.items()}

    print("Share of each disease (number of photos)\n")
    print(f"{'disease':<9}" + "".join(f"{name:>18}" for name in parts) + f"{'biggest gap':>14}")
    gaps = []
    for disease in cfg["data"]["classes"]:
        counts = [int((df["dx"] == disease).sum()) for df in parts.values()]
        shares = [100 * n / len(df) for n, df in zip(counts, parts.values())]
        gaps.append(max(shares) - min(shares))
        cells = "".join(f"{f'{s:.2f}% ({n:,})':>18}" for s, n in zip(shares, counts))
        print(f"{disease:<9}{cells}{gaps[-1]:>14.2f}")
    print(f"{'photos':<9}" + "".join(f"{len(df):>18,}" for df in parts.values()))
    print(f"{'lesions':<9}" + "".join(f"{df['lesion_id'].nunique():>18,}" for df in parts.values()))
    print(f"\nBiggest difference between two parts: {max(gaps):.2f} percentage points")

    for a, b in combinations(parts, 2):
        shared = set(parts[a]["lesion_id"]) & set(parts[b]["lesion_id"])
        assert not shared, f"{a} and {b} share {len(shared)} lesions"
    print("No lesion is in two parts.")


if __name__ == "__main__":
    main()
