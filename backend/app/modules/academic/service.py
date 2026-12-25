"""
service.py
==========
Core business logic and inference service for the Academic Performance Prediction Module.

Focused strictly on Academic & Attendance Metrics:
  - G1 (First Period Grade, 0-20)
  - G2 (Second Period Grade, 0-20)
  - absences (Number of class absences, 0-93)
  - failures (Past class failures, 0-4)
  - studytime (Weekly study time, 1-4)

Eliminates noisy demographic, personal, and lifestyle features to ensure honest,
transparent, and leak-free machine learning regression.
"""

from __future__ import annotations

import os
import json
import math
import joblib
import pandas as pd
from typing import Any, Dict, List, Optional

# Base project paths
_current_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_current_dir, "../../../../"))
SAVED_MODELS_DIR = os.path.join(PROJECT_ROOT, "cv_ml", "academic_models", "saved_models")

# Feature schema specifications (Four-feature Academic Model: G1, G2, studytime, failures)
NUMERICAL_SPEC_EARLY: Dict[str, Dict[str, Any]] = {
    "studytime": {"min": 1, "max": 4, "type": "int", "label": "Weekly Study Time (1: <2h, 4: >10h)"},
    "failures": {"min": 0, "max": 4, "type": "int", "label": "Past Class Failures (0-4)"},
}

NUMERICAL_SPEC_MID: Dict[str, Dict[str, Any]] = {
    "G1": {"min": 0.0, "max": 20.0, "type": "float", "label": "First Period Examination Grade (0-20)"},
    "G2": {"min": 0.0, "max": 20.0, "type": "float", "label": "Second Period Examination Grade (0-20)"},
    "studytime": {"min": 1, "max": 4, "type": "int", "label": "Weekly Study Time (1: <2h, 4: >10h)"},
    "failures": {"min": 0, "max": 4, "type": "int", "label": "Past Class Failures (0-4)"},
}

# No categorical demographic/lifestyle features required
CATEGORICAL_SPEC: Dict[str, List[str]] = {}

PROHIBITED_TARGET_KEYS = {"g3", "g3_grade", "final_grade", "target", "y", "label"}


class AcademicModelService:
    """Singleton service to load, cache, and query academic performance models."""

    def __init__(self, models_dir: str = SAVED_MODELS_DIR):
        self.models_dir = models_dir
        self._pipelines: Dict[str, Any] = {}
        self._comparison_report: Optional[Dict[str, Any]] = None
        self._feature_importances: Dict[str, List[Dict[str, Any]]] = {}

    def get_pipeline(self, mode: str):
        """Lazy loader for trained pipeline by mode ('early' or 'mid')."""
        if mode not in ("early", "mid"):
            raise ValueError(f"Invalid mode '{mode}'. Choose 'early' or 'mid'.")

        if mode not in self._pipelines:
            filename = "setting_a_best_model.joblib" if mode == "mid" else "setting_b_best_model.joblib"
            filepath = os.path.join(self.models_dir, filename)
            if not os.path.exists(filepath):
                raise FileNotFoundError(
                    f"Trained model artifact '{filename}' not found in {self.models_dir}. "
                    "Please run train_academic_models.py first."
                )
            self._pipelines[mode] = joblib.load(filepath)

        return self._pipelines[mode]

    def get_comparison_report(self) -> Dict[str, Any]:
        """Load and cache the benchmark comparison report."""
        if self._comparison_report is None:
            filepath = os.path.join(self.models_dir, "academic_model_comparison.json")
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Academic comparison report not found at {filepath}.")
            with open(filepath, "r", encoding="utf-8") as f:
                self._comparison_report = json.load(f)
        return self._comparison_report

    def calculate_relative_coefficients(self, mode: str) -> List[Dict[str, Any]]:
        """
        Calculate relative absolute standardized coefficients directly from the
        actual fitted Linear Regression pipeline and its feature order.
        """
        try:
            pipeline = self.get_pipeline(mode=mode)
            regressor = pipeline.named_steps.get("regressor")
            preprocessor = pipeline.named_steps.get("preprocessor")

            if regressor is not None and preprocessor is not None and hasattr(regressor, "coef_"):
                feature_names = [
                    f.replace("num__", "")
                    for f in preprocessor.get_feature_names_out().tolist()
                ]
                coefs = regressor.coef_
                abs_coefs = [abs(float(c)) for c in coefs]
                total_abs = sum(abs_coefs)

                results = []
                for feat, coef, abs_c in zip(feature_names, coefs, abs_coefs):
                    rel_mag = round(abs_c / total_abs, 4) if total_abs > 0 else 0.0
                    results.append({
                        "feature": feat,
                        "importance": rel_mag,
                        "coefficient": round(float(coef), 4),
                        "abs_coefficient": round(float(abs_c), 4),
                        "direction": "positive" if float(coef) >= 0 else "negative",
                        "method": "relative_absolute_standardized_coefficient",
                    })
                results.sort(key=lambda x: x["importance"], reverse=True)
                return results
        except Exception:
            pass

        # Fallback to saved JSON file if pipeline inspection fails
        filename = "setting_a_feature_importance.json" if mode == "mid" else "setting_b_feature_importance.json"
        filepath = os.path.join(self.models_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def get_feature_importances(self, mode: str) -> List[Dict[str, Any]]:
        """Retrieve and cache relative coefficient magnitudes from the fitted model."""
        if mode not in self._feature_importances:
            self._feature_importances[mode] = self.calculate_relative_coefficients(mode=mode)
        return self._feature_importances[mode]

    def validate_and_clean_payload(self, raw_data: Dict[str, Any], mode: str) -> Dict[str, Any]:
        """
        Validate inputs against the feature schema for Academic & Attendance Metrics.
        Strictly prevents data leakage and ensures domain-consistent values.
        """
        if not isinstance(raw_data, dict):
            raise ValueError("Payload must be a valid JSON object.")

        # 1. Leakage Guard: Check for target variable
        for key in raw_data.keys():
            if key.strip().lower() in PROHIBITED_TARGET_KEYS:
                raise ValueError(
                    f"Target variable '{key}' is strictly prohibited as an input feature to prevent data leakage."
                )

        # 2. Mode consistency check
        if mode == "early":
            # G1 and G2 must NOT be provided
            for grade_key in ("G1", "g1", "G2", "g2"):
                if grade_key in raw_data and raw_data[grade_key] is not None and str(raw_data[grade_key]).strip() != "":
                    raise ValueError(
                        f"Examination mark '{grade_key}' is not allowed in early-semester prediction mode. "
                        "Use mid-semester mode if previous assessment marks are known."
                    )
            num_spec = NUMERICAL_SPEC_EARLY
        elif mode == "mid":
            num_spec = NUMERICAL_SPEC_MID
        else:
            raise ValueError(f"Invalid mode '{mode}'. Choose 'early' or 'mid'.")

        cleaned = {}

        # 3. Numerical validation for Academic & Attendance Metrics
        for num_col, spec in num_spec.items():
            if num_col not in raw_data or raw_data[num_col] is None or str(raw_data[num_col]).strip() == "":
                raise ValueError(f"Missing required numerical field: '{num_col}'.")
            try:
                raw_num = float(raw_data[num_col])
            except (ValueError, TypeError):
                raise ValueError(f"Field '{num_col}' must be a valid number, got '{raw_data[num_col]}'.")

            if raw_num < spec["min"] or raw_num > spec["max"]:
                raise ValueError(
                    f"Field '{num_col}' must be between {spec['min']} and {spec['max']}, got {raw_num}."
                )

            cleaned[num_col] = int(raw_num) if spec["type"] == "int" else float(raw_num)

        return cleaned

    def predict(self, raw_data: Dict[str, Any], mode: str = "mid") -> Dict[str, Any]:
        """
        Execute forward inference through the loaded scikit-learn regression pipeline.

        Returns
        -------
        dict containing predicted_grade, percentage, qualitative_band, expected_error,
        model_metadata, top_features, and educational viva notice.
        """
        cleaned_features = self.validate_and_clean_payload(raw_data, mode=mode)
        pipeline = self.get_pipeline(mode=mode)

        # Build single-row DataFrame with expected column order
        cols_order = (
            ["G1", "G2", "studytime", "failures"]
            if mode == "mid"
            else ["studytime", "failures"]
        )
        ordered_data = {c: [cleaned_features[c]] for c in cols_order}
        df = pd.DataFrame(ordered_data)

        # Scikit-learn forward inference
        pred_raw = float(pipeline.predict(df)[0])
        if not math.isfinite(pred_raw):
            raise ValueError("Model prediction yielded a non-finite numerical value.")

        # Clamp to theoretical exam scale [0.0, 20.0]
        clamped_pred = round(max(0.0, min(20.0, pred_raw)), 2)
        percentage = round((clamped_pred / 20.0) * 100.0, 1)

        # Qualitative Portuguese grading band
        if clamped_pred >= 16.0:
            band = "Excellent (16–20)"
            band_css = "success"
        elif clamped_pred >= 14.0:
            band = "Good (14–15)"
            band_css = "primary"
        elif clamped_pred >= 12.0:
            band = "Satisfactory (12–13)"
            band_css = "info"
        elif clamped_pred >= 10.0:
            band = "Sufficient / Pass (10–11)"
            band_css = "warning"
        else:
            band = "Academic Risk / Fail (<10)"
            band_css = "danger"

        # Model comparison statistics
        report = self.get_comparison_report()
        scen_key = "setting_a_mid_semester" if mode == "mid" else "setting_b_early_semester"
        scen_info = report["scenarios"][scen_key]
        
        # Match expected error to the actual best model in this scenario
        best_model_name = scen_info.get("best_model", "Linear Regression")
        chosen_model_key = None
        for k, m in scen_info.get("models", {}).items():
            if m.get("model_name") == best_model_name:
                chosen_model_key = k
                break
        if chosen_model_key is None:
            chosen_model_key = "Linear_Regression" if "Linear" in best_model_name else "Random_Forest"

        model_metrics = scen_info["models"].get(chosen_model_key, scen_info["models"].get("Linear_Regression"))

        top_features = self.get_feature_importances(mode=mode)

        return {
            "mode": mode,
            "mode_name": scen_info["name"],
            "predicted_grade": clamped_pred,
            "raw_grade": round(pred_raw, 3),
            "percentage": percentage,
            "qualitative_band": band,
            "band_css": band_css,
            "model_name": scen_info["best_model"],
            "expected_error": {
                "test_mae": model_metrics["test_mae"],
                "test_rmse": model_metrics["test_rmse"],
                "test_r2": model_metrics["test_r2"],
                "cv_mae": model_metrics["cv_mae_mean"],
            },
            "top_features": top_features,
            "disclaimer": (
                "EDUCATIONAL BENCHMARK NOTICE: Trained on the official UCI Mathematics Student Performance dataset "
                "(Cortez & Silva, 2008) using strictly Academic features (G1, G2, studytime, failures). Predictions "
                "are scaled on the 0–20 Portuguese secondary-school standard. This model serves as an academic machine "
                "learning demonstration and is NOT calibrated or validated for RV University autonomous engineering "
                "grading standards (CIE/SEE 10-point scale)."
            ),
        }

    def get_metadata(self) -> Dict[str, Any]:
        """Return form metadata, feature specifications, and model comparison stats."""
        report = self.get_comparison_report()
        return {
            "numerical_spec_early": NUMERICAL_SPEC_EARLY,
            "numerical_spec_mid": NUMERICAL_SPEC_MID,
            "scenarios": report["scenarios"],
            "notice": report["notice"],
            "dataset_source": report["dataset_source"],
            "target": report["target"],
        }


# Singleton service instance
academic_service = AcademicModelService()
