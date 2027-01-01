# Fixed split `v1`

One photo ID per line. The split was made once in W05 and never changed.

| File | Photos | Lesions |
|---|---|---|
| `train_ids.txt` | 8,008 | 5,975 |
| `val_ids.txt` | 1,001 | 747 |
| `test_ids.txt` | 1,002 | 748 |

1. We started with 10,015 photos and removed 2 exact copies (`ISIC_0029861`, `ISIC_0029938`) and 2 almost identical copies (`ISIC_0030079`, `ISIC_0030973`).
2. `StratifiedGroupKFold` with seed 42 grouped the photos by `lesion_id`, so no lesion is in two parts.

`make_splits.py` in the main folder holds the code. `manifest.json` holds the counts and the MD5 of the metadata file.
