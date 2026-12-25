"""
academic_evaluator.py
=====================
Pure Python + NumPy implementation of regression evaluation metrics for the
academic performance prediction module:
- MAE  (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R²   (Coefficient of Determination)

Designed for mathematical clarity and oral examination (viva) readiness.
"""

from __future__ import annotations
import numpy as np


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Mean Absolute Error (MAE):
        MAE = (1 / N) * Σ |y_i - y_hat_i|

    Interpretation:
    Average magnitude of prediction errors in the original target units
    (grade points on a 0–20 scale). Lower is better.
    """
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Root Mean Squared Error (RMSE):
        RMSE = sqrt((1 / N) * Σ (y_i - y_hat_i)^2)

    Interpretation:
    Square root of mean squared deviations. Penalizes large outlier errors
    more heavily than MAE due to squaring. Lower is better.
    """
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()
    if len(y_true) == 0:
        return 0.0
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Coefficient of Determination (R²):
        R² = 1 - (SS_res / SS_tot)
        where SS_res = Σ (y_i - y_hat_i)^2
              SS_tot = Σ (y_i - y_mean)^2

    Interpretation:
    Proportion of variance in final marks explained by model features.
    1.0 = perfect prediction; 0.0 = performance equivalent to predicting mean;
    negative values = model performs worse than the simple sample mean.
    """
    y_true = np.asarray(y_true, dtype=np.float64).flatten()
    y_pred = np.asarray(y_pred, dtype=np.float64).flatten()
    if len(y_true) == 0:
        return 0.0
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute full suite of regression metrics.

    Returns
    -------
    dict with mae, rmse, and r2.
    """
    mae_val = mean_absolute_error(y_true, y_pred)
    rmse_val = root_mean_squared_error(y_true, y_pred)
    r2_val = r2_score(y_true, y_pred)
    return {
        "mae": round(mae_val, 4),
        "rmse": round(rmse_val, 4),
        "r2": round(r2_val, 4),
    }
