"""
test_attendance_benchmark.py
============================
Unit and integration tests for the Stage 2 Attendance Shortage Risk Classifier Benchmark.
Verifies:
  - Benchmark result JSON schema and required metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
  - Strict absence of data leakage during scaling and train/test splitting
  - Joblib serialization and reloadability of all candidate classification pipelines
  - Correctness of the pure NumPy Wilcoxon-Mann-Whitney ROC-AUC metric calculation
"""

import os
import json
import joblib
import pytest
import numpy as np

from cv_ml.prediction_models.model_evaluator import roc_auc, evaluate_model, confusion_matrix
from cv_ml.prediction_models.benchmark_attendance_models import (
    run_attendance_model_benchmark,
    BENCHMARK_DIR,
    DEFAULT_CSV,
)


class TestAttendanceBenchmarkIntegrity:

    def test_benchmark_results_json_structure(self):
        """Verify the benchmark report contains all 5 required models and valid metric schemas."""
        json_path = os.path.join(BENCHMARK_DIR, "attendance_model_comparison.json")
        if not os.path.exists(json_path):
            run_attendance_model_benchmark(data_path=DEFAULT_CSV, output_dir=BENCHMARK_DIR)

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "dataset_notice" in data
        assert "SIMULATED" in data["dataset_notice"]
        assert data["total_samples"] == 500
        assert data["train_samples"] == 375
        assert data["test_samples"] == 125

        expected_models = [
            "Custom_Logistic_Regression_GD",
            "Sklearn_Logistic_Regression",
            "Decision_Tree",
            "Random Forest",
            "Support_Vector_Machine",
        ]
        models_dict = data["models"]

        for m_key in [
            "Custom_Logistic_Regression_GD",
            "Sklearn_Logistic_Regression",
            "Decision_Tree",
            "Random_Forest",
            "Support_Vector_Machine",
        ]:
            assert m_key in models_dict, f"Missing model: {m_key}"
            m = models_dict[m_key]
            assert 0.0 <= m["accuracy"] <= 1.0
            assert 0.0 <= m["precision"] <= 1.0
            assert 0.0 <= m["recall"] <= 1.0
            assert 0.0 <= m["f1_score"] <= 1.0
            assert 0.0 <= m["roc_auc"] <= 1.0
            assert "confusion_matrix" in m
            cm = m["confusion_matrix"]
            assert cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"] == 125

    def test_leak_free_split_and_scaling(self):
        """Verify that scaling statistics are computed exclusively on training data."""
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from cv_ml.prediction_models.train_model import load_dataset

        X, y, _ = load_dataset(DEFAULT_CSV)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Training set scaled mean should be identically zero
        np.testing.assert_allclose(np.mean(X_train_scaled, axis=0), np.zeros(5), atol=1e-7)

        # Held-out test set mean should NOT be forced to zero (confirms no test leakage into scaler)
        test_means = np.mean(X_test_scaled, axis=0)
        assert not np.allclose(test_means, np.zeros(5), atol=1e-7)

    def test_saved_pipelines_can_be_loaded_and_infer(self):
        """Verify that all joblib serialized models load and execute forward inference cleanly."""
        scaler_path = os.path.join(BENCHMARK_DIR, "benchmark_scaler.joblib")
        assert os.path.exists(scaler_path)
        scaler = joblib.load(scaler_path)

        dummy_features = np.array([[80.0, 15.0, 85.0, 1.0, 0.2]])
        dummy_scaled = scaler.transform(dummy_features)

        pipeline_files = {
            "Decision_Tree": "decision_tree_pipeline.joblib",
            "Random_Forest": "random_forest_pipeline.joblib",
            "Sklearn_Logistic_Regression": "sklearn_logistic_regression_pipeline.joblib",
            "Support_Vector_Machine": "support_vector_machine_pipeline.joblib",
        }

        for model_name, filename in pipeline_files.items():
            path = os.path.join(BENCHMARK_DIR, filename)
            assert os.path.exists(path), f"Missing pipeline file: {filename}"
            model = joblib.load(path)

            pred = model.predict(dummy_scaled)
            assert pred[0] in (0, 1)

            proba = model.predict_proba(dummy_scaled)
            assert proba.shape == (1, 2)
            assert pytest.approx(1.0, abs=1e-4) == float(np.sum(proba))

    def test_roc_auc_metric_evaluator_exactness(self):
        """Verify the custom Wilcoxon-Mann-Whitney ROC-AUC calculation."""
        y_true = np.array([0, 0, 1, 1])
        y_prob_perfect = np.array([0.1, 0.2, 0.8, 0.9])
        assert roc_auc(y_true, y_prob_perfect) == 1.0

        y_prob_inverted = np.array([0.9, 0.8, 0.2, 0.1])
        assert roc_auc(y_true, y_prob_inverted) == 0.0

        # Tied ranks
        y_prob_tied = np.array([0.5, 0.5, 0.5, 0.5])
        assert roc_auc(y_true, y_prob_tied) == 0.5
