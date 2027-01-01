# W11 protocol: written before training and before the test set is opened

Project: 7-class skin-lesion classification (CIFC.7.01). Written 26 December 2026.
This file extends the W07 Evaluation Plan (frozen 19 November 2026). Anything not listed under "Changes" stays as in W07.

## Changes from the W07 plan

1. **Seeds: 3 -> 5** (42, 43, 44, 45, 46). Reason: W11 requires at least 5 seeds.
2. **All five R02 seeds are trained again with the W10 `train.py`.** Reason: the W09 runs came from the notebook, which did not fix cuDNN or the data-loader generator. Adding two seeds from different code would mix two methods. The W09 validation result (0.8091 ± 0.0066, 3 seeds) stays in the report, whatever the new result is.
3. **Ablations A1 to A4 are added** (W11 requirement).

Unchanged: split `splits/v1` (8,008 / 1,001 / 1,002), primary metric, three secondary metrics, baseline B1 (balanced logistic regression, C = 0.01), R02 settings, early stopping on validation balanced accuracy, 15-epoch limit, success thresholds (at least 0.4500 statistical floor, at least 0.7500 project target).

The W11 code only adds switches and an image cache. For seed 42, two epochs gave identical logs and bit-identical weights to the W10 pack.

## Systems

| Name | One change from R02 | Trained? |
|---|---|---|
| R02 full | none | 5 seeds |
| A1 no clinical data | the 10 clinical features are replaced by zeros | 5 seeds |
| A2 no class weights | plain cross-entropy instead of class-weighted | 5 seeds |
| A3 no pretraining | random initial weights instead of ImageNet | 5 seeds |
| A4 no threshold tuning | malignant alarm at 0.50 instead of tau* | no, reuses R02 |
| B1 | frozen baseline (deterministic) | once |
| B0 | always predicts `nv` | once |

## Calibration and threshold (validation only)

- Temperature T: one value per trained model, chosen to minimise the unweighted negative log-likelihood on validation.
- ECE: top-label confidence, 10 equal-width bins, reported before and after T. T does not change the predicted class, so it cannot change balanced accuracy.
- Malignant alarm: p(malignant) = p(mel) + p(bcc) + p(akiec) after T. Alarm if p(malignant) >= tau.
- tau*: one value per trained model, chosen on validation to minimise C_FN x misses + C_FP x false alarms.
- **Cost ratio C_FN : C_FP = 10 : 1** (one missed malignant lesion costs as much as ten false alarms). Decided by the team during training, before any threshold was fitted and before the test set was opened. It is also written in `outputs/locked.json`.
- B1 gets the same T and tau* procedure, so the baseline is not disadvantaged.

## Test set: opened once

- **Earlier use, found on 26 December 2026 before locking:** the W05 notebook (`W05.ipynb`, section 7) already scored a balanced logistic regression (C = 1, 10 clinical features) on these same 1,002 photos: balanced accuracy 0.289, macro-F1 0.1672. W07 then froze the split and tuned C on validation only. No neural network has been scored on these photos before W11. So W11 is the first and only test of the neural networks, but not the first use of the test set, and the report must say so. The W07, W09 and W10 wording "never loaded" or "locked" is not fully correct.

- One script scores every system above on the 1,002 test photos in a single pass and saves the raw outputs. It refuses to run without `outputs/locked.json` and refuses to run a second time.
- All results come from those saved outputs. No model, T, tau or metric changes afterwards.

## Statistics

- Headline: mean ± sample SD over the 5 seeds.
- 95% confidence intervals: percentile bootstrap, B = 1,000, resampling **lesions** (all photos of a lesion move together), as in W07. For each resample the metric is averaged over the 5 seeds.
- Main comparison: R02 minus B1 in balanced accuracy, paired bootstrap on the same resamples, two-sided p. The gain is claimed only if the 95% interval excludes 0.
- Also reported: McNemar test on raw accuracy for each seed. It treats photos as independent, so the lesion bootstrap is the main test.
- Ablations: paired bootstrap interval for (variant minus R02). An effect is claimed only if the interval excludes 0. These are secondary comparisons without correction for multiple testing, and the report says so.
- Confusion matrix on the test split (requested by the instructor): R02 full, rows = true class, columns = predicted class, averaged over the 5 single models. It is not an ensemble, so its recalls match the headline balanced accuracy. It uses the outputs saved in the single test pass.
- Latency: median time for one photo (read, resize, model), batch size 1, on the RTX 4060 with nothing else running.

## Reported even if they look bad

- Histopathology-only balanced accuracy, because validation showed much lower `nv` recall on biopsied moles.
- Any seed whose best epoch is 15, the limit.
- Any ablation that matches or beats the full system.
