"""Classification metrics and rotation-angle analysis."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def classification_metrics(y_true, y_pred, angles=None, top5_correct=None):
    """Compute global and per-angle classification metrics."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "top1_accuracy": float(accuracy_score(y_true, y_pred)),
        "top5_accuracy": float(np.mean(top5_correct)) if top5_correct is not None else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }
    if angles is not None:
        result["accuracy_by_angle"] = {
            str(int(a)): float(
                np.mean(
                    np.asarray(y_true)[np.asarray(angles) == a]
                    == np.asarray(y_pred)[np.asarray(angles) == a]
                )
            )
            for a in sorted(set(angles))
        }
    return result
