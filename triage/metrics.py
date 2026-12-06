"""Classification metrics shared by both classifiers (L2 validation, L4b per-class
evaluation, L7 abstention threshold)."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from .config import LABEL_TO_ID, LABELS

INSUFFICIENT = LABEL_TO_ID["insufficient_evidence"]
THRESHOLD_GRID = [0.0, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]


def apply_threshold(probs, threshold):
    """argmax, but a top score below the threshold becomes insufficient_evidence
    (the app then asks a follow-up question instead of committing to a direction)."""
    pred = probs.argmax(axis=1)
    pred[probs.max(axis=1) < threshold] = INSUFFICIENT
    return pred


def choose_threshold(probs, y_true):
    """Pick the threshold on the VALIDATION set: highest Macro F1, smallest threshold on ties."""
    scores = [(f1_score(y_true, apply_threshold(probs, t), average="macro", labels=range(len(LABELS)),
                        zero_division=0), -t, t) for t in THRESHOLD_GRID]
    best = max(scores)
    return best[2], best[0]


def report(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(LABELS)))
    recalls = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    insufficient = y_true == INSUFFICIENT
    definite = ~insufficient
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "recall": {LABELS[i]: float(recalls[i]) for i in labels},
        # L4b / RAI: how often a snapshot WITHOUT enough evidence is pushed to a confident direction
        "insufficient_called_definite": float((y_pred[insufficient] != INSUFFICIENT).mean()) if insufficient.any() else None,
        # ...and how often the system asks for more data although the evidence was there
        "definite_called_insufficient": float((y_pred[definite] == INSUFFICIENT).mean()) if definite.any() else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
