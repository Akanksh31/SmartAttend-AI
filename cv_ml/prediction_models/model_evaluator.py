"""
Model Evaluator  —  Traditional Machine Learning
=================================================
Pure Python + NumPy implementation of binary classification evaluation
metrics. Implemented explicitly without scikit-learn for educational
clarity and oral examination (viva) readiness.
"""

from __future__ import annotations
import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Compute 2x2 confusion matrix:
        [[ True Negatives (TN) , False Positives (FP) ],
         [ False Negatives (FN), True Positives (TP)  ]]

    Parameters
    ----------
    y_true : binary labels {0, 1}
    y_pred : predicted binary labels {0, 1}

    Returns
    -------
    np.ndarray of shape (2, 2)
    """
    y_true = np.asarray(y_true, dtype=int).flatten()
    y_pred = np.asarray(y_pred, dtype=int).flatten()

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    return np.array([[tn, fp], [fn, tp]], dtype=int)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Accuracy = (TP + TN) / (TP + TN + FP + FN)
    """
    y_true = np.asarray(y_true, dtype=int).flatten()
    y_pred = np.asarray(y_pred, dtype=int).flatten()
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Precision = TP / (TP + FP)
    Answers: 'Of all students predicted as Safe, how many were actually Safe?'
    """
    cm = confusion_matrix(y_true, y_pred)
    tp = cm[1, 1]
    fp = cm[0, 1]
    denom = tp + fp
    return float(tp / denom) if denom > 0 else 0.0


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Recall (Sensitivity) = TP / (TP + FN)
    Answers: 'Of all students who were actually Safe, how many did we correctly identify?'
    """
    cm = confusion_matrix(y_true, y_pred)
    tp = cm[1, 1]
    fn = cm[1, 0]
    denom = tp + fn
    return float(tp / denom) if denom > 0 else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    F1 Score = 2 * (Precision * Recall) / (Precision + Recall)
    Harmonic mean balancing precision and recall.
    """
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    denom = p + r
    return float(2 * (p * r) / denom) if denom > 0 else 0.0


def roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Compute Area Under the Receiver Operating Characteristic Curve (ROC-AUC).
    Uses the Wilcoxon-Mann-Whitney rank-sum statistic in pure NumPy:
        AUC = (sum(ranks of positive examples) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    Measures the probability that a randomly chosen positive instance (Safe)
    receives a higher predicted score than a randomly chosen negative instance (Shortage).
    """
    y_true = np.asarray(y_true, dtype=int).flatten()
    y_prob = np.asarray(y_prob, dtype=float).flatten()

    pos_mask = (y_true == 1)
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(y_true) - n_pos)

    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Compute fractional ranks for probability scores
    order = np.argsort(y_prob)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_prob) + 1)

    # Average ranks for ties
    sorted_probs = y_prob[order]
    unique_vals, unique_indices, unique_counts = np.unique(
        sorted_probs, return_index=True, return_counts=True
    )
    for idx, count in zip(unique_indices, unique_counts):
        if count > 1:
            tie_rank = float(np.mean(np.arange(idx + 1, idx + count + 1)))
            ranks[order[idx : idx + count]] = tie_rank

    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def evaluate_model(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None
) -> dict:
    """
    Compute full suite of classification metrics.

    Parameters
    ----------
    y_true : 1D array of ground truth binary labels {0, 1}
    y_pred : 1D array of predicted binary labels {0, 1}
    y_prob : optional 1D array of predicted probabilities P(y=1) for ROC-AUC

    Returns
    -------
    dict with accuracy, precision, recall, f1_score, roc_auc, and confusion_matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    res = {
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "precision": round(precision(y_true, y_pred), 4),
        "recall": round(recall(y_true, y_pred), 4),
        "f1_score": round(f1_score(y_true, y_pred), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }
    if y_prob is not None:
        res["roc_auc"] = round(roc_auc(y_true, y_prob), 4)
    return res
