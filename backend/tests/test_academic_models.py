"""
test_academic_models.py
=======================
Unit and integration tests for the Academic Performance Regression Module
trained strictly on Academic & Attendance Metrics:
  - G1, G2, studytime, failures, absences

Verifies:
  - Pure NumPy mathematical exactness in academic_evaluator.py (MAE, RMSE, R²)
  - UCI Mathematics dataset loading and feature integrity
  - Strict leakage prevention: complete exclusion of G1, G2, G3 in Setting B
  - Cross-validation and held-out test schema in academic_model_comparison.json
  - Joblib pipeline loading and forward inference predictions (0 <= y_hat <= 20)
  - Feature importance ordering and persistence
"""

import os
import json
import joblib
import pytest
import numpy as np
import pandas as pd

from cv_ml.academic_models.academic_evaluator import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    evaluate_regression,
)
from cv_ml.academic_models.train_academic_models import (
    load_academic_dataset,
    build_feature_matrices,
    build_preprocessor,
    CSV_PATH,
    SAVED_DIR,
    NUMERICAL_FEATURES_EARLY,
    NUMERICAL_FEATURES_ACADEMIC,
    TARGET_VARIABLE,
)


class TestAcademicEvaluator:
    """Test pure NumPy regression evaluation formulas and edge cases."""

    def test_mean_absolute_error_exact(self):
        y_true = np.array([10.0, 15.0, 20.0])
        y_pred = np.array([12.0, 14.0, 18.0])
        mae = mean_absolute_error(y_true, y_pred)
        assert pytest.approx(mae, abs=1e-4) == 5.0 / 3.0

    def test_root_mean_squared_error_exact(self):
        y_true = np.array([10.0, 15.0, 20.0])
        y_pred = np.array([12.0, 14.0, 18.0])
        rmse = root_mean_squared_error(y_true, y_pred)
        assert pytest.approx(rmse, abs=1e-4) == np.sqrt(3.0)

    def test_r2_score_perfect(self):
        y_true = np.array([5.0, 10.0, 15.0, 20.0])
        y_pred = np.array([5.0, 10.0, 15.0, 20.0])
        assert r2_score(y_true, y_pred) == 1.0

    def test_r2_score_baseline_mean(self):
        y_true = np.array([5.0, 10.0, 15.0, 20.0])
        mean_val = float(np.mean(y_true))
        y_pred = np.array([mean_val, mean_val, mean_val, mean_val])
        assert pytest.approx(r2_score(y_true, y_pred), abs=1e-5) == 0.0

    def test_r2_score_worse_than_mean(self):
        y_true = np.array([10.0, 10.0, 12.0, 14.0])
        y_pred = np.array([100.0, -50.0, 200.0, 0.0])
        assert r2_score(y_true, y_pred) < 0.0

    def test_empty_and_zero_variance_inputs(self):
        assert mean_absolute_error([], []) == 0.0
        assert root_mean_squared_error([], []) == 0.0
        assert r2_score([], []) == 0.0
        assert r2_score([10.0, 10.0, 10.0], [10.0, 12.0, 8.0]) == 0.0

    def test_evaluate_regression_dict_structure(self):
        y_true = np.array([12.0, 14.0, 16.0])
        y_pred = np.array([11.5, 14.2, 15.8])
        res = evaluate_regression(y_true, y_pred)
        assert set(res.keys()) == {"mae", "rmse", "r2"}
        assert all(isinstance(v, float) for v in res.values())


class TestAcademicDatasetAndLeakagePrevention:
    """Verify dataset loading, scenario definitions, and zero target leakage."""

    def test_dataset_loading_and_row_count(self):
        assert os.path.exists(CSV_PATH), f"UCI math dataset missing at {CSV_PATH}"
        rows = load_academic_dataset(CSV_PATH)
        assert len(rows) == 395, f"Expected 395 students in student-mat.csv, got {len(rows)}"

    def test_target_variable_distribution(self):
        rows = load_academic_dataset(CSV_PATH)
        g3_vals = [float(r[TARGET_VARIABLE]) for r in rows]
        assert min(g3_vals) == 0.0
        assert max(g3_vals) == 20.0
        assert sum(1 for v in g3_vals if v == 0.0) == 38

    def test_setting_a_feature_matrix_composition(self):
        rows = load_academic_dataset(CSV_PATH)
        X_dict, y, num_cols, cat_cols = build_feature_matrices(rows, scenario="mid")
        assert len(X_dict) == 395
        assert len(y) == 395
        assert "G1" in num_cols
        assert "G2" in num_cols
        assert "absences" not in num_cols
        assert "failures" in num_cols
        assert "studytime" in num_cols
        assert TARGET_VARIABLE not in num_cols
        assert len(num_cols) == 4
        assert len(cat_cols) == 0

    def test_setting_b_strict_leakage_exclusion(self):
        """Setting B must NOT include G1, G2, G3, or absences."""
        rows = load_academic_dataset(CSV_PATH)
        X_dict, y, num_cols, cat_cols = build_feature_matrices(rows, scenario="early")
        assert len(X_dict) == 395
        assert len(y) == 395
        assert "G1" not in num_cols
        assert "G2" not in num_cols
        assert "G3" not in num_cols
        assert "absences" not in num_cols
        assert TARGET_VARIABLE not in num_cols
        assert len(num_cols) == 2
        assert len(cat_cols) == 0

    def test_preprocessor_dimensions(self):
        rows = load_academic_dataset(CSV_PATH)
        # Mid-semester (4 features)
        X_dict_a, _, num_a, _ = build_feature_matrices(rows, scenario="mid")
        df_a = pd.DataFrame(X_dict_a)
        prep_a = build_preprocessor(num_a)
        X_trans_a = prep_a.fit_transform(df_a)
        assert X_trans_a.shape == (395, 4)

        # Early-semester (2 features)
        X_dict_b, _, num_b, _ = build_feature_matrices(rows, scenario="early")
        df_b = pd.DataFrame(X_dict_b)
        prep_b = build_preprocessor(num_b)
        X_trans_b = prep_b.fit_transform(df_b)
        assert X_trans_b.shape == (395, 2)


class TestAcademicBenchmarkArtifacts:
    """Verify saved models, metadata JSON, and metric ranges."""

    @pytest.fixture
    def comparison_report(self):
        report_path = os.path.join(SAVED_DIR, "academic_model_comparison.json")
        assert os.path.exists(report_path), f"Comparison report missing at {report_path}"
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_report_metadata_and_notice(self, comparison_report):
        assert "EDUCATIONAL BENCHMARK NOTICE" in comparison_report["notice"]
        assert "NOT representative of RV University" in comparison_report["notice"]
        assert comparison_report["total_records"] == 395
        assert comparison_report["train_samples"] == 316
        assert comparison_report["test_samples"] == 79
        assert comparison_report["split_ratio"] == "80/20"
        assert comparison_report["random_state"] == 42
        assert comparison_report["cv_folds"] == 5

    def test_setting_a_metrics(self, comparison_report):
        scen_a = comparison_report["scenarios"]["setting_a_mid_semester"]
        assert scen_a["best_model"] in ["Linear Regression", "Random Forest Regressor"]
        models = scen_a["models"]
        for key in ["Linear_Regression", "Decision_Tree", "Random_Forest"]:
            assert key in models
            m = models[key]
            assert 0.0 < m["cv_mae_mean"] < 5.0
            assert 0.0 < m["test_mae"] < 5.0
            assert 0.0 < m["test_rmse"] < 6.0
            assert 0.7 < m["test_r2"] <= 1.0

        assert models["Linear_Regression"]["cv_mae_mean"] < 1.5
        assert models["Random_Forest"]["test_mae"] < 1.3

    def test_setting_b_metrics(self, comparison_report):
        scen_b = comparison_report["scenarios"]["setting_b_early_semester"]
        assert scen_b["best_model"] in ["Linear Regression", "Random Forest Regressor"]
        models = scen_b["models"]
        for key in ["Linear_Regression", "Decision_Tree", "Random_Forest"]:
            assert key in models
            m = models[key]
            assert 1.0 < m["cv_mae_mean"] < 6.0
            assert 1.0 < m["test_mae"] < 6.0
            assert 1.0 < m["test_rmse"] < 8.0

    def test_saved_joblib_pipelines_and_inference(self):
        pipe_a_path = os.path.join(SAVED_DIR, "setting_a_best_model.joblib")
        pipe_b_path = os.path.join(SAVED_DIR, "setting_b_best_model.joblib")
        assert os.path.exists(pipe_a_path)
        assert os.path.exists(pipe_b_path)

        pipe_a = joblib.load(pipe_a_path)
        pipe_b = joblib.load(pipe_b_path)

        rows = load_academic_dataset(CSV_PATH)
        X_dict_a, _, _, _ = build_feature_matrices(rows[:5], scenario="mid")
        X_dict_b, _, _, _ = build_feature_matrices(rows[:5], scenario="early")

        df_a = pd.DataFrame(X_dict_a)
        df_b = pd.DataFrame(X_dict_b)

        preds_a = pipe_a.predict(df_a)
        preds_b = pipe_b.predict(df_b)

        assert len(preds_a) == 5
        assert len(preds_b) == 5
        for p in preds_a:
            assert 0.0 <= p <= 20.0, f"Predicted grade out of bounds: {p}"
        for p in preds_b:
            assert 0.0 <= p <= 20.0, f"Predicted grade out of bounds: {p}"

    def test_feature_importance_order(self):
        with open(os.path.join(SAVED_DIR, "setting_a_feature_importance.json"), "r") as f:
            fi_a = json.load(f)
        with open(os.path.join(SAVED_DIR, "setting_b_feature_importance.json"), "r") as f:
            fi_b = json.load(f)

        assert len(fi_a) == 4
        assert len(fi_b) == 2

        # Setting A: Linear Regression relative absolute standardized coefficients
        expected_features_a = ["G2", "G1", "failures", "studytime"]
        assert [x["feature"] for x in fi_a] == expected_features_a

        # Top feature G2 > 80% relative coefficient magnitude
        assert fi_a[0]["feature"] == "G2"
        assert fi_a[0]["importance"] == pytest.approx(0.8091, abs=0.01)

        # G1 reflects linear contribution (~10.4%), not RF MDI masking (~1.9%)
        assert fi_a[1]["feature"] == "G1"
        assert fi_a[1]["importance"] == pytest.approx(0.1035, abs=0.01)

        # Sum of relative magnitudes must equal approximately 1.0 (100%)
        sum_a = sum(x["importance"] for x in fi_a)
        assert sum_a == pytest.approx(1.0, abs=0.005)

        # Setting B: features are failures and studytime summing to 100%
        features_b = [x["feature"] for x in fi_b]
        assert "failures" in features_b
        assert "studytime" in features_b
        sum_b = sum(x["importance"] for x in fi_b)
        assert sum_b == pytest.approx(1.0, abs=0.005)

    def test_linear_regression_coefficient_derivation(self):
        """Verify that feature importances strictly derive from the fitted Linear Regression pipeline."""
        pipe_path = os.path.join(SAVED_DIR, "setting_a_best_model.joblib")
        pipe = joblib.load(pipe_path)
        reg = pipe.named_steps["regressor"]
        prep = pipe.named_steps["preprocessor"]

        feature_names = [f.replace("num__", "") for f in prep.get_feature_names_out()]
        assert set(feature_names) == {"G1", "G2", "studytime", "failures"}

        abs_coefs = [abs(float(c)) for c in reg.coef_]
        tot_abs = sum(abs_coefs)
        rel_mags = {feat: round(c / tot_abs, 4) for feat, c in zip(feature_names, abs_coefs)}

        with open(os.path.join(SAVED_DIR, "setting_a_feature_importance.json"), "r") as f:
            fi_a = json.load(f)

        for item in fi_a:
            feat = item["feature"]
            assert item["importance"] == pytest.approx(rel_mags[feat], abs=0.001)
