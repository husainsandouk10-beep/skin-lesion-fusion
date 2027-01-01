"""Frozen W07/W09 evaluation metrics (primary: balanced accuracy)."""

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score


def compute_all_val_metrics(
    y_true_idx,
    y_pred_idx,
    classes: list[str],
    rare_classes: list[str],
    histo_mask=None,
) -> dict:
    """Compute primary (val_bal_acc) and secondary validation metrics."""
    y_true_idx = np.asarray(y_true_idx)
    y_pred_idx = np.asarray(y_pred_idx)
    labels = np.arange(len(classes))

    per_class_rec = recall_score(
        y_true_idx, y_pred_idx, average=None, labels=labels, zero_division=0
    )
    rare_indices = [classes.index(c) for c in rare_classes]
    rare_rec = float(np.mean([per_class_rec[i] for i in rare_indices]))

    histo_bal = (
        float(balanced_accuracy_score(y_true_idx[histo_mask], y_pred_idx[histo_mask]))
        if (histo_mask is not None and np.any(histo_mask))
        else float("nan")
    )

    return {
        "val_bal_acc": float(balanced_accuracy_score(y_true_idx, y_pred_idx)),
        "val_macro_f1": float(
            f1_score(y_true_idx, y_pred_idx, average="macro", labels=labels, zero_division=0)
        ),
        "val_rare_recall": rare_rec,
        "val_histo_bal_acc": histo_bal,
        "val_acc": float(accuracy_score(y_true_idx, y_pred_idx)),
    }
