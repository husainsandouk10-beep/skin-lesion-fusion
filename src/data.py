"""Data loading from frozen split IDs, clinical preprocessing, and PyTorch Dataset."""

from pathlib import Path
import glob
import hashlib
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DX_MAP = {
    "Benign melanocytic proliferations": "nv",
    "Malignant melanocytic proliferations (Melanoma)": "mel",
    "Benign epidermal proliferations": "bkl",
    "Malignant adnexal epithelial proliferations - Follicular": "bcc",
    "Malignant epidermal proliferations": "akiec",
    "Indeterminate epidermal proliferations": "akiec",
    "Benign soft tissue proliferations - Vascular": "vasc",
    "Benign soft tissue proliferations - Fibro-histiocytic": "df",
}


def compute_md5(path: str | Path) -> str:
    """Compute hexadecimal MD5 checksum of a file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_metadata(cfg: dict, require_images: bool = True) -> pd.DataFrame:
    """Load ISIC 2018 metadata CSV and map diagnosis labels & clinical columns."""
    data_cfg = cfg["data"]
    meta_path = Path(data_cfg["metadata_csv"])
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata CSV not found at '{meta_path}'. See README.md -> Data for download instructions."
        )

    df = pd.read_csv(meta_path)
    df["image_id"] = df["isic_id"].astype(str)
    df["dx"] = df["diagnosis_2"].map(DX_MAP)
    assert df["dx"].notna().all(), "Unmapped diagnosis_2 labels found in metadata CSV!"

    clin_cfg = data_cfg["clinical_columns"]
    if clin_cfg.get("age_zero_as_nan", True):
        df["age"] = df["age_approx"].replace(0.0, np.nan)
    else:
        df["age"] = df["age_approx"]
    fill_cat = clin_cfg.get("categorical_fillna", "unknown")
    df["sex"] = df["sex"].fillna(fill_cat)
    df["localization"] = df["anatom_site_1"].fillna(fill_cat)

    if require_images:
        img_dir = Path(data_cfg["image_dir"])
        if not img_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found at '{img_dir}'. See README.md -> Data."
            )
        paths = glob.glob(os.path.join(str(img_dir), "**", "*.jpg"), recursive=True)
        path_map = {os.path.splitext(os.path.basename(p))[0]: p for p in paths}
        df["image_path"] = df["image_id"].map(path_map)
        missing = int(df["image_path"].isna().sum())
        assert missing == 0, f"Missing image files for {missing} image_id entries under '{img_dir}'!"

    return df


def read_id_file(path: Path) -> list[str]:
    """Read one image_id per line from a frozen split file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen split file not found: '{path}'. Run `python make_splits.py` once first."
        )
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_frozen_splits(cfg: dict, require_images: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """
    Load train and validation DataFrames from frozen row-ID files in splits/v1/.
    Never re-splits inside training or evaluation. Keeps test strictly locked while test_locked=true.
    """
    data_cfg = cfg["data"]
    split_dir = Path(data_cfg["split_dir"])
    train_ids = read_id_file(split_dir / "train_ids.txt")
    val_ids = read_id_file(split_dir / "val_ids.txt")
    test_ids = read_id_file(split_dir / "test_ids.txt")

    assert set(train_ids).isdisjoint(set(val_ids)), "Leakage: train_ids and val_ids overlap!"
    assert set(train_ids).isdisjoint(set(test_ids)), "Leakage: train_ids and test_ids overlap!"
    assert set(val_ids).isdisjoint(set(test_ids)), "Leakage: val_ids and test_ids overlap!"

    df = load_metadata(cfg, require_images=require_images)
    id_to_row = df.set_index("image_id")

    train_df = id_to_row.loc[train_ids].reset_index()
    val_df = id_to_row.loc[val_ids].reset_index()

    assert set(train_df["lesion_id"]).isdisjoint(
        set(val_df["lesion_id"])
    ), "Leakage: lesion_id overlap between frozen train and val splits!"

    # Test rows are intentionally NEVER indexed or returned while data.test_locked is true.
    return train_df, val_df, len(test_ids)


def build_clinical_features(
    train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: dict
) -> tuple[np.ndarray, np.ndarray, ColumnTransformer]:
    """Fit clinical preprocessing strictly on train_df, then transform train_df and val_df."""
    clin_cfg = cfg["data"]["clinical_columns"]
    num_cols = clin_cfg["numeric"]
    cat_cols = clin_cfg["categorical"]

    prep = ColumnTransformer(
        [
            (
                "age",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy=clin_cfg.get("numeric_imputer", "median"))),
                        ("sc", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )
    cols = num_cols + cat_cols
    X_train = prep.fit_transform(train_df[cols]).astype(np.float32)
    X_val = prep.transform(val_df[cols]).astype(np.float32)

    if cfg["model"].get("clinical_mode", "real") == "zeros":  # ablation A1: keep the interface, remove the information
        X_train, X_val = np.zeros_like(X_train), np.zeros_like(X_val)

    expected_dim = int(clin_cfg["expected_encoded_dim"])
    assert (
        X_train.shape[1] == expected_dim and X_val.shape[1] == expected_dim
    ), f"Expected {expected_dim} clinical features, got train={X_train.shape[1]}, val={X_val.shape[1]}"
    return X_train, X_val, prep


def build_transforms(cfg: dict):
    """Build train and validation torchvision transforms strictly from config.yaml."""
    from torchvision import transforms

    p = cfg["preprocess"]
    size = int(p["image_size"])
    mean = p["imagenet_mean"]
    std = p["imagenet_std"]

    eval_ops = [
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
    train_ops = [transforms.Resize((size, size))]
    if p.get("aug_hflip", False):
        train_ops.append(transforms.RandomHorizontalFlip(p=float(p.get("aug_hflip_prob", 0.5))))
    if p.get("aug_vflip", False):
        train_ops.append(transforms.RandomVerticalFlip(p=float(p.get("aug_vflip_prob", 0.5))))
    if p.get("aug_rot", False):
        train_ops.append(transforms.RandomRotation(degrees=float(p.get("aug_rot_degrees", 20))))
    train_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def load_image_cache(cfg: dict):
    """Open the resized train+val photos written by make_cache.py, or return None to read the JPEGs."""
    folder = cfg["data"].get("image_cache")
    if not folder or not (Path(folder) / "trainval_224.npy").exists():
        return None
    ids = read_id_file(Path(folder) / "trainval_ids.txt")
    return {k: i for i, k in enumerate(ids)}, np.load(Path(folder) / "trainval_224.npy", mmap_mode="r")


def make_skin_dataset(img_paths, X_clin, y, tf, cache=None):
    """Instantiate a PyTorch Dataset for multimodal image + clinical features."""
    from torch.utils.data import Dataset

    class SkinDataset(Dataset):
        def __init__(self, paths, clin, labels, transform):
            self.paths = list(paths)
            self.X = np.asarray(clin, dtype=np.float32)
            self.y = np.asarray(labels, dtype=np.int64)
            self.tf = transform

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            if cache is not None:  # already resized to 224 x 224, so tf's Resize leaves it unchanged
                img = self.tf(Image.fromarray(np.array(cache[1][cache[0][Path(self.paths[i]).stem]])))
            else:
                with Image.open(self.paths[i]) as im:
                    img = self.tf(im.convert("RGB"))
            return img, self.X[i], self.y[i]

    return SkinDataset(img_paths, X_clin, y, tf)
