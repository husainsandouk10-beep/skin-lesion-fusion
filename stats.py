"""Metrics, calibration, bootstrap and McNemar used by lock.py and analyze.py."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
MALIGNANT = [CLASSES.index(c) for c in ("mel", "bcc", "akiec")]
RARE = [CLASSES.index(c) for c in ("df", "vasc")]
K = len(CLASSES)


def load_predictions(split: str) -> tuple[dict, dict]:
    z = np.load(Path("outputs") / f"predictions_{split}.npz")
    info = {k: z[k] for k in z.files if not k.startswith("logits__")}
    return info, {k[8:]: z[k] for k in z.files if k.startswith("logits__")}


def softmax(logits, T=1.0):
    a = logits / T
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits, y) -> float:
    """T that minimises the unweighted negative log-likelihood."""
    def nll(log_t):
        a = logits / np.exp(log_t)
        a = a - a.max(axis=1, keepdims=True)
        return float(np.mean(np.log(np.exp(a).sum(axis=1)) - a[np.arange(len(y)), y]))
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded", options={"xatol": 1e-6}).x))


def ece_bins(p, y, bins=10):
    """Per-bin (count, accuracy, confidence) for the predicted class, equal-width bins."""
    conf, right = p.max(axis=1), p.argmax(axis=1) == y
    b = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    n = np.bincount(b, minlength=bins)
    with np.errstate(invalid="ignore"):
        return n, np.bincount(b, right, bins) / n, np.bincount(b, conf, bins) / n


def ece(p, y, bins=10) -> float:
    n, acc, conf = ece_bins(p, y, bins)
    m = n > 0
    return float(np.sum(n[m] * np.abs(acc[m] - conf[m])) / n.sum())


def p_malignant(p):
    return p[:, MALIGNANT].sum(axis=1)


def best_threshold(pm, malignant, c_fn, c_fp) -> float:
    """Cheapest threshold on a 0.01 grid; if several cost the same, the lowest one (misses fewer cancers)."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    cost = [c_fn * np.sum(malignant & (pm < t)) + c_fp * np.sum(~malignant & (pm >= t)) for t in grid]
    return float(grid[int(np.argmin(cost))])


def confusion(y, pred, w=None):
    return np.bincount(y * K + pred, weights=w, minlength=K * K).reshape(K, K).astype(float)


def from_confusion(cm) -> dict:
    """Balanced accuracy, macro-F1, rare recall and accuracy from a (weighted) confusion matrix."""
    tp, true, pred = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = tp / true
        f1 = np.where(true + pred > 0, 2 * tp / (true + pred), 0.0)
    return {"bal_acc": np.nanmean(rec), "macro_f1": f1.mean(), "rare_recall": np.nanmean(rec[RARE]), "acc": tp.sum() / cm.sum()}


def alarm_metrics(alarm, malignant, w=None) -> dict:
    w = np.ones(len(alarm)) if w is None else w
    tp, fn, fp = w[alarm & malignant].sum(), w[~alarm & malignant].sum(), w[alarm & ~malignant].sum()
    return {"mal_recall": tp / (tp + fn), "mal_precision": tp / (tp + fp) if tp + fp else np.nan}


def lesion_weights(lesion_id, B=1000, seed=2026):
    """B bootstrap weight vectors: lesions are drawn with replacement and all their photos move together."""
    _, idx = np.unique(lesion_id, return_inverse=True)
    n, rng = idx.max() + 1, np.random.default_rng(seed)
    for _ in range(B):
        yield np.bincount(rng.integers(0, n, n), minlength=n)[idx].astype(float)


def interval(samples):
    return [float(v) for v in np.nanpercentile(samples, [2.5, 97.5])]


def two_sided_p(diff) -> float:
    """Bootstrap p for 'difference = 0'; the +1 keeps it from being reported as exactly zero."""
    d = np.asarray(diff)
    return float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))


def mcnemar(right_a, right_b) -> dict:
    """Slide 8 formula with continuity correction. a = baseline, b = model."""
    n01, n10 = int(np.sum(~right_a & right_b)), int(np.sum(right_a & ~right_b))
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return {"fixed": n01, "broken": n10, "chi2": float(stat), "p": float(chi2.sf(stat, 1))}
