"""
Attendance Predictor  —  Traditional Machine Learning
====================================================
End-to-end Logistic Regression pipeline trained with Gradient Descent.
Predicts the probability of a student completing the semester with >= 75%
attendance based on attendance history signals.

Features Used:
1. current_percentage  — attendance rate up to mid-semester
2. classes_remaining   — total classes minus conducted so far
3. recent_trend        — attendance rate over the last 14 days
4. absence_streak      — maximum consecutive classes missed
5. day_of_week_pattern — fraction of absences on Monday / Friday
"""

from __future__ import annotations
import os
import json
import datetime
import numpy as np

from .gradient_descent import GradientDescent
from .feature_engineering import (
    FEATURE_NAMES,
    build_features,
    normalise,
    train_test_split,
)
from .model_evaluator import evaluate_model

MODEL_DIR = os.path.join(os.path.dirname(__file__), "saved_models")
DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, "logistic_model.json")


class AttendancePredictor:
    """
    Logistic Regression classifier pipeline for student attendance risk.
    """

    RISK_THRESHOLDS = {"high": 0.30, "medium": 0.60}  # P(Safe) thresholds

    def __init__(
        self,
        learning_rate: float = 0.05,
        max_iterations: int = 1500,
        batch_size: int | None = 16,
        tolerance: float = 1e-6,
    ):
        self.optimiser = GradientDescent(
            learning_rate=learning_rate,
            max_iterations=max_iterations,
            batch_size=batch_size,
            tolerance=tolerance,
            random_state=42,
        )
        self.model_version: str = "untrained"
        self._is_trained: bool = False

        # Z-score normalization parameters (computed strictly on training split)
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_std_: np.ndarray | None = None
        self.evaluation_metrics_: dict = {}
        self.trained_at_: str | None = None

        os.makedirs(MODEL_DIR, exist_ok=True)

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    # ── Training ──────────────────────────────────────────────────────

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict:
        """
        Train the Logistic Regression model using Gradient Descent.

        Parameters
        ----------
        X : np.ndarray of shape (N, 5)
        y : np.ndarray of shape (N,) — binary target: 1 = Safe (>=75%), 0 = Shortage (<75%)
        test_size : float (default 0.2)
        random_state : int (default 42)

        Returns
        -------
        dict of evaluation metrics on test set.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).flatten()

        if len(X) < 10:
            raise ValueError(
                f"Insufficient training samples: {len(X)} provided. "
                "Minimum 10 samples required for train/test split."
            )

        # 1. Train/Test split BEFORE preprocessing to prevent data leakage
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # 2. Fit Z-score normalizer strictly on X_train
        X_train_norm, self.scaler_mean_, self.scaler_std_ = normalise(X_train)

        # 3. Transform X_test using training parameters
        X_test_norm, _, _ = normalise(
            X_test, mean=self.scaler_mean_, std=self.scaler_std_
        )

        # 4. Train Gradient Descent optimiser
        self.optimiser.run(X_train_norm, y_train)

        # 5. Evaluate predictions on test set
        y_test_pred = self.optimiser.predict(X_test_norm, threshold=0.5)
        y_test_prob = self.optimiser.predict_proba(X_test_norm)
        metrics = evaluate_model(y_test, y_test_pred, y_test_prob)

        self._is_trained = True
        self.model_version = "LogisticRegression_GD_v1"
        self.trained_at_ = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.evaluation_metrics_ = {
            "test_size": len(y_test),
            "train_size": len(y_train),
            **metrics,
        }

        return self.evaluation_metrics_

    # ── Inference ────────────────────────────────────────────────────

    def predict_from_features(self, feature_values: dict | list | np.ndarray) -> dict:
        """
        Predict attendance risk from raw feature values.

        Parameters
        ----------
        feature_values : dict, list, or 1-D np.ndarray matching FEATURE_NAMES.

        Returns
        -------
        dict with p_safe, p_risk, risk_level, and model metadata.
        """
        if isinstance(feature_values, dict):
            feat_vec = np.array(
                [float(feature_values.get(name, 0.0)) for name in FEATURE_NAMES],
                dtype=np.float64,
            )
        else:
            feat_vec = np.asarray(feature_values, dtype=np.float64).flatten()

        if len(feat_vec) != len(FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(FEATURE_NAMES)} features, got {len(feat_vec)}."
            )

        if not self._is_trained:
            return {
                "model_available": False,
                "status": "untrained",
                "message": "ML model has not been trained yet. Using rule-based analytics.",
                "input_features": {
                    name: round(float(val), 2)
                    for name, val in zip(FEATURE_NAMES, feat_vec)
                },
            }

        # Normalize with stored training scaler
        norm_feat, _, _ = normalise(
            feat_vec.reshape(1, -1),
            mean=self.scaler_mean_,
            std=self.scaler_std_,
        )

        p_safe = float(self.optimiser.predict_proba(norm_feat)[0])
        p_risk = float(1.0 - p_safe)
        risk_level = self._assign_risk(p_safe)

        risk_labels = {
            "low": "Safe (Likely to finish >= 75%)",
            "medium": "Moderate Risk (Needs regular attendance)",
            "high": "High Risk (Likely to fall below 75%)",
        }

        coefficients = {
            name: round(float(w), 4)
            for name, w in zip(FEATURE_NAMES, self.optimiser.weights_)
        }

        return {
            "model_available": True,
            "status": "trained",
            "p_safe": round(p_safe, 4),
            "p_risk": round(p_risk, 4),
            "ml_risk_level": risk_level,
            "ml_risk_label": risk_labels[risk_level],
            "model_version": self.model_version,
            "weights": coefficients,
            "bias": round(float(self.optimiser.bias_), 4),
            "input_features": {
                name: round(float(val), 2)
                for name, val in zip(FEATURE_NAMES, feat_vec)
            },
        }

    def _assign_risk(self, p_safe: float) -> str:
        """Map P(Safe) to a risk level."""
        if p_safe >= self.RISK_THRESHOLDS["medium"]:
            return "low"
        if p_safe >= self.RISK_THRESHOLDS["high"]:
            return "medium"
        return "high"

    # ── Persistence (Save / Load) ────────────────────────────────────

    def save(self, filepath: str = DEFAULT_MODEL_PATH) -> str:
        """Serialize model weights and scaler statistics to portable JSON."""
        if not self._is_trained:
            raise RuntimeError("Cannot save an untrained model.")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        payload = {
            "model_version": self.model_version,
            "trained_at": self.trained_at_,
            "feature_names": FEATURE_NAMES,
            "weights": self.optimiser.weights_.tolist(),
            "bias": float(self.optimiser.bias_),
            "scaler_mean": self.scaler_mean_.tolist(),
            "scaler_std": self.scaler_std_.tolist(),
            "evaluation_metrics": self.evaluation_metrics_,
            "loss_history": self.optimiser.loss_history_[-10:],
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return filepath

    def load(self, filepath: str = DEFAULT_MODEL_PATH) -> bool:
        """Load trained model weights from JSON file if present."""
        if not os.path.exists(filepath):
            self._is_trained = False
            return False

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                payload = json.load(f)

            self.model_version = payload.get("model_version", "LogisticRegression_GD_v1")
            self.trained_at_ = payload.get("trained_at")
            self.optimiser.weights_ = np.array(payload["weights"], dtype=np.float64)
            self.optimiser.bias_ = float(payload["bias"])
            self.scaler_mean_ = np.array(payload["scaler_mean"], dtype=np.float64)
            self.scaler_std_ = np.array(payload["scaler_std"], dtype=np.float64)
            self.evaluation_metrics_ = payload.get("evaluation_metrics", {})
            self._is_trained = True
            return True
        except Exception:
            self._is_trained = False
            return False
