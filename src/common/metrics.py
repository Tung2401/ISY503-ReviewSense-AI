"""Common binary sentiment metrics with JSON-serializable results."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
    roc_auc_score,
)

LABELS = [0, 1]
NAMES = ["negative", "positive"]


def _binary(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or not np.isin(values, LABELS).all():
        raise ValueError(f"{name} must be a nonempty 1-D array of labels 0/1")
    return values.astype(int)


def _summary(y_true, y_pred):
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]),
                   "f1": float(f[i]), "support": int(support[i])}
            for i, name in enumerate(NAMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def evaluate_predictions(y_true, y_pred, positive_scores=None, categories=None):
    """Evaluate aligned labels, optional class-1 scores in [0,1], and domains.

    Confusion matrix: rows=true labels, columns=predicted labels, order [0,1].
    ROC-AUC is None if scores are absent or the true labels contain one class.
    Macro averages always use both labels, with undefined precision/recall set to 0.
    Convert PyTorch tensors to CPU NumPy arrays before passing them here.
    """
    y_true = _binary(y_true, "y_true")
    y_pred = _binary(y_pred, "y_pred")
    if len(y_true) != len(y_pred):
        raise ValueError("Prediction count does not match labels")
    result = _summary(y_true, y_pred)
    result["roc_auc"] = None
    if positive_scores is not None:
        scores = np.asarray(positive_scores, dtype=float)
        if (scores.shape != y_true.shape or not np.isfinite(scores).all()
                or not ((scores >= 0) & (scores <= 1)).all()):
            raise ValueError("positive_scores must be aligned finite class-1 scores in [0,1]")
        if len(np.unique(y_true)) == 2:
            result["roc_auc"] = float(roc_auc_score(y_true, scores))
    if categories is not None:
        domains = np.asarray(categories, dtype=str)
        if domains.shape != y_true.shape or not np.all(np.char.str_len(domains) > 0):
            raise ValueError("categories must contain one nonempty domain per prediction")
        result["per_domain"] = {
            str(domain): _summary(y_true[domains == domain], y_pred[domains == domain])
            for domain in np.unique(domains)
        }
    return result
