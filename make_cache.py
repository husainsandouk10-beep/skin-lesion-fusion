"""Resize the train and validation photos once, so 20 training runs do not decode 9,009 JPEGs every epoch.

Uses the same torchvision Resize as training. Test photos are never read here.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

from src.config_io import load_config
from src.data import read_id_file

cfg = load_config("configs/r02_full.yaml")
size = int(cfg["preprocess"]["image_size"])
split, out = Path(cfg["data"]["split_dir"]), Path(cfg["data"]["image_cache"])
ids = read_id_file(split / "train_ids.txt") + read_id_file(split / "val_ids.txt")
assert set(ids).isdisjoint(read_id_file(split / "test_ids.txt"))
out.mkdir(exist_ok=True)
resize = transforms.Resize((size, size))
arr = np.lib.format.open_memmap(out / "tmp.npy", mode="w+", dtype=np.uint8, shape=(len(ids), size, size, 3))
for i, k in enumerate(ids):
    with Image.open(Path(cfg["data"]["image_dir"]) / f"{k}.jpg") as im:
        arr[i] = np.asarray(resize(im.convert("RGB")))
arr.flush()
del arr
(out / "trainval_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
(out / "tmp.npy").replace(out / "trainval_224.npy")
print("cached", len(ids), "photos")
