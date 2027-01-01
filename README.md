# Skin lesion classification with photos and clinical data

**Course:** AI Applications (CIFC.7.01), Syrian Private University
**Team:** Wadih Al-Ahmar and Hussein Sandooq

The model names one of 7 skin lesion types (`nv, mel, bkl, bcc, akiec, vasc, df`) from a photo, the age, the sex and the body site. It joins a DenseNet-121 (photo) and a small network (clinical data) by late fusion. This folder holds the code of the final experiments (W11) and their saved outputs.

## Main result

Test set: 1,002 photos of 748 lesions. Main metric: balanced accuracy. Mean ± SD of five training runs (seeds 42 to 46), with a 95% bootstrap interval by lesion.

| System | Balanced accuracy | 95% interval | Seeds 42, 43, 44, 45, 46 |
|---|---|---|---|
| Full model (photo + clinical data) | 0.687 ± 0.045 | 0.641 to 0.743 | .644 .731 .684 .733 .640 |
| A1: no clinical data | 0.704 ± 0.012 | 0.656 to 0.758 | .722 .695 .706 .706 .690 |
| A2: no class weights | 0.649 ± 0.024 | 0.608 to 0.719 | .670 .646 .646 .613 .670 |
| A3: no pretraining | 0.576 ± 0.012 | 0.523 to 0.652 | .574 .561 .572 .592 .581 |
| B1: logistic regression, clinical data only | 0.285 | 0.204 to 0.380 | one run, always the same |
| B0: always answers `nv` | 0.143 | | |

The full model is clearly better than the baseline B1. We found no clear benefit from the clinical data.

## 1. Quick check (no GPU, no photos)

This calculates the table above again from the saved outputs in `outputs/`:

```bash
python -m pip install numpy scipy
python analyze.py --split test
```

It takes a few seconds. The warning `Mean of empty slice` is normal: some bootstrap samples have no photo of a rare class.

## 2. Install everything

Python 3.11 or newer (we used 3.14) and an NVIDIA GPU. We used an RTX 4060 Laptop GPU with 8 GB.

```bash
python -m pip install -r requirements.txt
```

## 3. Data

The photos are not in this repository. Download the ISIC 2018 Task 3 training photos and the metadata from https://challenge.isic-archive.com/data/#2018 (licence CC BY-NC 4.0) and put them **next to** this folder:

```text
some_folder/
├── final_code/        (this folder)
├── challenge-2018-task-3-training_metadata_2026-10-09.csv
└── ISIC2018_Task3_Training_Input/
    └── ISIC_*.jpg
```

- Metadata file: downloaded on 9 October 2026, 10,015 rows, MD5 `f6e5776406f1083030f76a45f813c35c`.
- 4 photos are left out (2 exact copies and 2 almost identical copies), so 10,011 remain.
- The split in `splits/v1/` is fixed: 8,008 training, 1,001 validation and 1,002 test photos. All photos of one lesion are in the same part. Do not split again.
- `python check_split.py` prints the share of each disease in the three parts and checks the lesions again. It needs only the metadata file, no photos and no GPU.

## 4. Repeat all experiments

**Do this in a copy of this folder, and empty the `outputs/` folder in the copy first.** The files in `outputs/` belong to our single test run. While they are there, `lock.py` and `predict.py --split test` stop on purpose.

```bash
python train.py --config configs/baseline_logreg.yaml --seed 42
python run_all.py --workers 2
python predict.py --split val
python lock.py --cfn 10 --cfp 1
python predict.py --split test
python analyze.py --split test
```

| Step | What it does |
|---|---|
| 1 | Trains the baseline B1 (a few seconds) |
| 2 | Trains 4 systems with 5 seeds each, 20 runs (3.2 hours on our laptop) |
| 3 | Saves the outputs on the validation photos |
| 4 | Fixes the temperature and the alarm threshold, with validation photos only |
| 5 | Scores the test photos once. It needs the file from step 4 |
| 6 | Calculates all results |

Optional: `python make_cache.py` before step 2 saves small copies of the training and validation photos (1.3 GB). It makes training faster.

Another GPU can give other scores for the same seed. This is why we report the mean and SD of five seeds.

## 5. Files

| File | Purpose |
|---|---|
| `src/data.py` | Loads the split and the clinical data, checks that no lesion is in two parts |
| `src/model.py` | The model: DenseNet-121 + clinical network + late fusion |
| `src/seed.py`, `src/metrics.py`, `src/config_io.py` | Fixed seeds, validation metrics, reading the settings |
| `train.py` | Trains one system with one seed |
| `run_all.py` | Starts all 20 training runs |
| `predict.py` | Saves the outputs on validation or test, with the test lock |
| `lock.py` | Fixes temperature and threshold before the test |
| `stats.py`, `analyze.py` | Metrics, calibration, bootstrap, McNemar test, all results |
| `figures.py`, `latency.py` | Figures and speed. Both need the trained models |
| `make_splits.py` | Shows how the split was made in W05. It does not overwrite the split |
| `check_split.py` | Shows that each disease has nearly the same share in the three parts |
| `make_cache.py` | Optional small copies of the photos |
| `configs/` | All settings, one file for each system |
| `PROTOCOL.md` | The plan, written before training and before the test |
| `outputs/` | Saved outputs, locked decisions and results of our test run |
| `run_logs/` | Settings, log and validation scores of each of our runs |

The trained models (553 MB) are not included.

## Notes

- **Test set:** the neural networks were scored on it once, on 27 December 2026 (`outputs/TEST_OPENED.log`). In W05 we had already scored one simple logistic regression on it. `PROTOCOL.md` explains this.
- **Code history:** this is the W11 code. For this folder we only changed default file names and help texts, and added `make_splits.py` and `requirements.txt` from our W10 pack. On 31 December 2026, after the test, we added `check_split.py`. It only reads the split and changes no result.
- This is a student project. It is not a medical device and must not be used for a diagnosis.
