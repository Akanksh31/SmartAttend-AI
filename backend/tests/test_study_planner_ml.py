"""
test_study_planner_ml.py
========================
Automated unit and integration test suite for the Study Planner Decision Tree ML model:
  - Dataset generation, feature schema, boundaries, and class distribution
  - Missing quiz score handling and ordinal confidence encoding
  - Saved model pipeline integrity and serialization via joblib
  - Prediction accuracy and classification behavior for High, Medium, and Low archetypes
  - Generalization gap, overfitting assessment, and baseline superiority checks
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import pytest

DATASET_PATH = os.path.join("cv_ml", "study_planner_data", "study_priority_data.csv")
MODEL_PATH = os.path.join("cv_ml", "study_planner_models", "saved_models", "decision_tree_priority.joblib")
METRICS_PATH = os.path.join("cv_ml", "study_planner_models", "saved_models", "decision_tree_metrics.json")

EXPECTED_FEATURES = ["days_until_exam", "syllabus_completion", "confidence_level", "quiz_score", "weak_topics_count"]
EXPECTED_CLASSES = {"High", "Medium", "Low"}


@pytest.fixture(scope="module")
def loaded_model():
    assert os.path.exists(MODEL_PATH), f"Saved model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def metrics():
    assert os.path.exists(METRICS_PATH), f"Metrics file not found at {METRICS_PATH}"
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ── 1. Dataset Quality & Schema Tests ──────────────────────────────────────

class TestDatasetQualityAndSchema:
    """Validate integrity, ranges, and hygiene of the synthetic priority dataset."""

    def test_dataset_exists_and_non_empty(self):
        assert os.path.exists(DATASET_PATH), f"Dataset not found at {DATASET_PATH}"
        df = pd.read_csv(DATASET_PATH)
        assert len(df) >= 1000, f"Expected at least 1000 records, got {len(df)}"

    def test_columns_and_target_schema(self):
        df = pd.read_csv(DATASET_PATH)
        for feat in EXPECTED_FEATURES:
            assert feat in df.columns, f"Missing feature column '{feat}'"
        assert "priority" in df.columns, "Missing target column 'priority'"
        unique_targets = set(df["priority"].unique())
        assert unique_targets == EXPECTED_CLASSES, f"Unexpected classes: {unique_targets}"

    def test_no_exact_duplicate_feature_rows(self):
        df = pd.read_csv(DATASET_PATH)
        dupes = df.duplicated(subset=EXPECTED_FEATURES).sum()
        assert dupes == 0, f"Found {dupes} duplicate rows in dataset"

    def test_feature_ranges_and_constraints(self):
        df = pd.read_csv(DATASET_PATH)
        # days_until_exam >= 0
        assert (df["days_until_exam"] >= 0).all()
        assert (df["days_until_exam"] <= 60).all()

        # syllabus_completion in [0, 100]
        assert (df["syllabus_completion"] >= 0.0).all()
        assert (df["syllabus_completion"] <= 100.0).all()

        # confidence_level in allowed set
        valid_conf = {"low", "medium", "high"}
        assert set(df["confidence_level"].unique()).issubset(valid_conf)

        # weak_topics_count >= 0
        assert (df["weak_topics_count"] >= 0).all()

        # quiz_score either NaN or in [0, 100]
        valid_quiz = df["quiz_score"].dropna()
        assert (valid_quiz >= 0.0).all()
        assert (valid_quiz <= 100.0).all()
        # Verify optional quiz scores have missing values to test imputer
        assert df["quiz_score"].isna().sum() > 0, "Expected some missing quiz scores in dataset"

    def test_class_balance_presence(self):
        df = pd.read_csv(DATASET_PATH)
        counts = df["priority"].value_counts()
        for cls in EXPECTED_CLASSES:
            # Each class should have at least 15% representation
            prop = counts[cls] / len(df)
            assert prop >= 0.15, f"Class '{cls}' underrepresented: {prop*100:.1f}%"


# ── 2. Model Pipeline & Prediction Tests ────────────────────────────────────

class TestDecisionTreePipeline:
    """Validate saved pipeline deserialization, preprocessing, and inference."""

    def test_pipeline_structure(self, loaded_model):
        assert hasattr(loaded_model, "named_steps"), "Loaded object is not a scikit-learn Pipeline"
        assert "preprocessor" in loaded_model.named_steps
        assert "classifier" in loaded_model.named_steps

    def test_predict_crisis_example_yields_high(self, loaded_model):
        """Urgent exam (1 day), lagging syllabus, low confidence -> High priority."""
        sample = pd.DataFrame([{
            "days_until_exam": 1,
            "syllabus_completion": 30.0,
            "confidence_level": "low",
            "quiz_score": 45.0,
            "weak_topics_count": 4,
        }])
        pred = loaded_model.predict(sample)[0]
        assert pred == "High"

    def test_predict_distant_prepared_example_yields_low(self, loaded_model):
        """Distant exam (45 days), high syllabus, high confidence -> Low priority."""
        sample = pd.DataFrame([{
            "days_until_exam": 45,
            "syllabus_completion": 88.0,
            "confidence_level": "high",
            "quiz_score": 92.0,
            "weak_topics_count": 0,
        }])
        pred = loaded_model.predict(sample)[0]
        assert pred == "Low"

    def test_predict_moderate_exam_yields_medium(self, loaded_model):
        """Midterm in 7 days, 55% syllabus, medium confidence -> Medium priority."""
        sample = pd.DataFrame([{
            "days_until_exam": 7,
            "syllabus_completion": 55.0,
            "confidence_level": "medium",
            "quiz_score": 65.0,
            "weak_topics_count": 2,
        }])
        pred = loaded_model.predict(sample)[0]
        assert pred == "Medium"

    def test_handles_missing_quiz_score_gracefully(self, loaded_model):
        """Pipeline must handle None / NaN in quiz_score via median imputer."""
        sample = pd.DataFrame([{
            "days_until_exam": 2,
            "syllabus_completion": 40.0,
            "confidence_level": "low",
            "quiz_score": None,  # Missing
            "weak_topics_count": 3,
        }])
        pred = loaded_model.predict(sample)[0]
        assert pred in EXPECTED_CLASSES
        probs = loaded_model.predict_proba(sample)[0]
        assert np.isclose(probs.sum(), 1.0)

    def test_predict_proba_dimensions_and_sum(self, loaded_model):
        sample = pd.DataFrame([
            {"days_until_exam": 3, "syllabus_completion": 50.0, "confidence_level": "medium", "quiz_score": 60.0, "weak_topics_count": 2},
            {"days_until_exam": 35, "syllabus_completion": 80.0, "confidence_level": "high", "quiz_score": 85.0, "weak_topics_count": 1},
        ])
        probs = loaded_model.predict_proba(sample)
        assert probs.shape == (2, 3)
        assert np.allclose(probs.sum(axis=1), 1.0)


# ── 3. Metrics Artifact & Generalization Verification ───────────────────────

class TestModelEvaluationMetrics:
    """Verify saved metrics artifact, benchmark superiority, and overfitting bounds."""

    def test_benchmark_superiority(self, metrics):
        test_acc = metrics["test_performance"]["accuracy"]
        baseline_acc = metrics["baseline_comparison"]["most_frequent_dummy"]["accuracy"]
        assert test_acc > 0.80, f"Test accuracy ({test_acc:.3f}) below 80% threshold"
        assert test_acc > baseline_acc + 0.35, "Model failed to significantly outperform dummy baseline"

    def test_low_overfitting_generalization_gap(self, metrics):
        train_acc = metrics["train_performance"]["accuracy"]
        test_acc = metrics["test_performance"]["accuracy"]
        gap = train_acc - test_acc
        assert gap < 0.10, f"Generalization gap too wide ({gap:.4f}); model may be overfitting"

    def test_per_class_f1_scores(self, metrics):
        per_class = metrics["per_class_metrics"]
        for cls in EXPECTED_CLASSES:
            f1 = per_class[cls]["f1_score"]
            assert f1 > 0.75, f"F1-score for class '{cls}' ({f1:.3f}) below 0.75 threshold"

    def test_methodology_disclosures_present(self, metrics):
        meta = metrics["metadata"]
        assert meta["scaling_applied"] is False
        assert "scale-invariant" in meta["scaling_justification"]
        assert "disclosure" in meta
        assert "rule-based" in meta["disclosure"] or "formula" in meta["disclosure"]
