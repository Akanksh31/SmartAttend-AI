"""
test_learnmap.py
================
Comprehensive test suite for the LearnMap AI module:
- Dataset verification (5-feature schema, synthetic disclosure)
- Model artifact loading and K-Means pipeline properties (K=4, StandardScaler)
- Supportive cluster profiles and natural language recommendations
- Input validation, feature boundaries, and student-friendly error messages
- Helpful contextual tips triggers
- Flask API endpoints (/api/learnmap/analyze, /api/learnmap/metadata)
- Web UI page route (/learnmap) and sidebar link verification
- Regression isolation checks ensuring existing systems remain unaffected
"""

import json
import os
import joblib
import pandas as pd
import pytest
from backend.app import create_app
from backend.app.config.settings import DevelopmentSQLiteConfig
from backend.app.modules.learnmap.service import learnmap_service, LearnMapService


@pytest.fixture(scope="module")
def app():
    """Create test application instance with SQLite configuration."""
    application = create_app(DevelopmentSQLiteConfig)
    application.config["TESTING"] = True
    return application


@pytest.fixture
def client(app):
    return app.test_client()


# ── 1. Dataset Verification ───────────────────────────────────────────────────

class TestLearnMapDataset:
    """Verify synthetic study behaviour dataset integrity and 5-feature schema."""

    def test_dataset_exists_and_dimensions(self):
        csv_path = os.path.join("cv_ml", "learnmap_data", "study_behaviour_data.csv")
        assert os.path.exists(csv_path), f"Dataset file not found at {csv_path}"
        df = pd.read_csv(csv_path)
        assert len(df) >= 500, f"Expected at least 500 records, got {len(df)}"
        expected_cols = [
            "study_hours_per_week",
            "revision_frequency",
            "practical_frequency",
            "attendance_percentage",
            "current_marks",
            "ground_truth_archetype",
        ]
        assert list(df.columns) == expected_cols
        assert "learning_preference" not in df.columns
        assert "ai_tools_usage" not in df.columns

    def test_no_null_values(self):
        csv_path = os.path.join("cv_ml", "learnmap_data", "study_behaviour_data.csv")
        df = pd.read_csv(csv_path)
        assert df.isnull().sum().sum() == 0, "Dataset contains unexpected null values"

    def test_no_demographic_or_personal_features(self):
        csv_path = os.path.join("cv_ml", "learnmap_data", "study_behaviour_data.csv")
        df = pd.read_csv(csv_path)
        prohibited = ["age", "sex", "gender", "address", "famsize", "medu", "fedu", "mjob", "fjob", "income"]
        for col in df.columns:
            assert col.lower() not in prohibited, f"Prohibited demographic column found: {col}"

    def test_readme_synthetic_disclosure(self):
        readme_path = os.path.join("cv_ml", "learnmap_data", "README.md")
        assert os.path.exists(readme_path), "Dataset README.md missing"
        with open(readme_path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "SYNTHETIC" in content.upper()
        assert "RV UNIVERSITY" in content.upper()


# ── 2. Model Artifacts Verification ──────────────────────────────────────────

class TestLearnMapModelArtifacts:
    """Verify serialized pipeline, cluster profiles, and evaluation metrics."""

    def test_artifacts_exist(self):
        base_dir = os.path.join("cv_ml", "learnmap_models", "saved_models")
        assert os.path.exists(os.path.join(base_dir, "kmeans_pipeline.joblib"))
        assert os.path.exists(os.path.join(base_dir, "cluster_profiles.json"))
        assert os.path.exists(os.path.join(base_dir, "clustering_metrics.json"))

    def test_pipeline_structure(self):
        pipeline_path = os.path.join("cv_ml", "learnmap_models", "saved_models", "kmeans_pipeline.joblib")
        pipeline = joblib.load(pipeline_path)
        assert hasattr(pipeline, "named_steps")
        assert "scaler" in pipeline.named_steps
        assert "kmeans" in pipeline.named_steps
        km = pipeline.named_steps["kmeans"]
        assert km.n_clusters == 4

    def test_cluster_profiles_completeness(self):
        profiles_path = os.path.join("cv_ml", "learnmap_models", "saved_models", "cluster_profiles.json")
        with open(profiles_path, "r", encoding="utf-8") as f:
            profiles = json.load(f)
        assert len(profiles) == 4
        required_keys = [
            "cluster_id", "name", "badge_class", "explanation",
            "key_observations", "practical_recommendations", "weekly_study_plan",
            "centroid_stats",
        ]
        for c_id, prof in profiles.items():
            for key in required_keys:
                assert key in prof, f"Missing key '{key}' in cluster {c_id}"

        # Verify supportive, non-stigmatizing cluster labels
        names = [p["name"] for p in profiles.values()]
        assert "Consistent Learners" in names
        assert "Hands-on Learners" in names
        assert "Students Who Need a Revision Plan" in names
        assert "Students Who May Benefit from Extra Support" in names

    def test_clustering_metrics_evaluation(self):
        metrics_path = os.path.join("cv_ml", "learnmap_models", "saved_models", "clustering_metrics.json")
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        assert metrics["optimal_k"] == 4
        assert "silhouette_score" in metrics
        assert metrics["silhouette_score"] > 0.25
        assert "inertia" in metrics
        assert len(metrics["k_evaluation"]["k_values"]) >= 4
        assert len(metrics["features"]) == 5


# ── 3. LearnMapService Validation & Recommendation Logic ──────────────────────

class TestLearnMapService:
    """Verify 5-feature input validation, inference, and recommendation generation."""

    def test_successful_analysis(self):
        payload = {
            "study_hours_per_week": 22.0,
            "revision_frequency": 4,
            "practical_frequency": 3,
            "attendance_percentage": 90.0,
            "current_marks": 85.0,
        }
        res = learnmap_service.analyze_student(payload)
        assert "learning_group" in res
        assert "cluster_id" in res["learning_group"]
        assert res["learning_group"]["cluster_id"] in [0, 1, 2, 3]
        assert "name" in res["learning_group"]
        assert "match_percentage" in res["learning_group"]
        assert "study_pattern_summary" in res
        assert "key_observations" in res
        assert isinstance(res["key_observations"], list)
        assert "practical_recommendations" in res
        assert len(res["practical_recommendations"]) == 3
        assert "weekly_study_plan" in res
        assert len(res["weekly_study_plan"]) >= 2
        assert "helpful_tips" in res
        assert "metric_comparison" in res
        assert "student_inputs" in res
        assert res["student_inputs"]["study_hours_per_week"] == 22.0

    def test_string_mapped_frequencies(self):
        payload = {
            "study_hours_per_week": 18.0,
            "revision_frequency": "weekly",
            "practical_frequency": "daily",
            "attendance_percentage": 80.0,
            "current_marks": 75.0,
        }
        res = learnmap_service.analyze_student(payload)
        assert res["student_inputs"]["revision_frequency"] == 3
        assert res["student_inputs"]["practical_frequency"] == 4

    def test_missing_field_raises_value_error(self):
        payload = {
            "study_hours_per_week": 15.0,
            # missing revision_frequency
            "practical_frequency": 2,
            "attendance_percentage": 85.0,
            "current_marks": 70.0,
        }
        with pytest.raises(ValueError, match="Please select how often you review course material."):
            learnmap_service.analyze_student(payload)

    def test_missing_study_hours(self):
        payload = {
            "revision_frequency": 2,
            "practical_frequency": 2,
            "attendance_percentage": 85.0,
            "current_marks": 70.0,
        }
        with pytest.raises(ValueError, match="Please provide your weekly study hours outside of class."):
            learnmap_service.analyze_student(payload)

    def test_out_of_bounds_study_hours(self):
        payload = {
            "study_hours_per_week": 120.0,  # exceeds 80 max
            "revision_frequency": 2,
            "practical_frequency": 2,
            "attendance_percentage": 85.0,
            "current_marks": 70.0,
        }
        with pytest.raises(ValueError, match="between 0 and 80 hours per week"):
            learnmap_service.analyze_student(payload)

    def test_negative_study_hours(self):
        payload = {
            "study_hours_per_week": -5.0,
            "revision_frequency": 2,
            "practical_frequency": 2,
            "attendance_percentage": 85.0,
            "current_marks": 70.0,
        }
        with pytest.raises(ValueError, match="between 0 and 80 hours per week"):
            learnmap_service.analyze_student(payload)

    def test_out_of_bounds_attendance(self):
        payload = {
            "study_hours_per_week": 15.0,
            "revision_frequency": 2,
            "practical_frequency": 2,
            "attendance_percentage": 105.0,
            "current_marks": 70.0,
        }
        with pytest.raises(ValueError, match="between 0% and 100%"):
            learnmap_service.analyze_student(payload)

    def test_out_of_bounds_marks(self):
        payload = {
            "study_hours_per_week": 15.0,
            "revision_frequency": 2,
            "practical_frequency": 2,
            "attendance_percentage": 85.0,
            "current_marks": -10.0,
        }
        with pytest.raises(ValueError, match="between 0% and 100%"):
            learnmap_service.analyze_student(payload)

    def test_helpful_tips_attendance_trigger(self):
        payload = {
            "study_hours_per_week": 14.0,
            "revision_frequency": 3,
            "practical_frequency": 3,
            "attendance_percentage": 68.0,  # Below 75%
            "current_marks": 65.0,
        }
        res = learnmap_service.analyze_student(payload)
        tips_text = " ".join(res["helpful_tips"])
        assert "Attendance Tip" in tips_text
        assert "75%" in tips_text

    def test_helpful_tips_revision_trigger(self):
        payload = {
            "study_hours_per_week": 14.0,
            "revision_frequency": 1,  # Rarely
            "practical_frequency": 3,
            "attendance_percentage": 80.0,
            "current_marks": 60.0,
        }
        res = learnmap_service.analyze_student(payload)
        tips_text = " ".join(res["helpful_tips"])
        assert "Revision Tip" in tips_text

    def test_helpful_tips_study_hours_trigger(self):
        payload = {
            "study_hours_per_week": 5.0,  # Below 8 hours
            "revision_frequency": 3,
            "practical_frequency": 3,
            "attendance_percentage": 80.0,
            "current_marks": 60.0,
        }
        res = learnmap_service.analyze_student(payload)
        tips_text = " ".join(res["helpful_tips"])
        assert "Study Habit Tip" in tips_text

    def test_key_observations_match_submitted_values(self):
        """Verify that Key Observations accurately reflect the student's actual inputs."""
        payload = {
            "study_hours_per_week": 23.0,
            "revision_frequency": 4,
            "practical_frequency": 3,
            "attendance_percentage": 82.0,
            "current_marks": 74.0,
        }
        res = learnmap_service.analyze_student(payload)
        obs_text = " ".join(res["key_observations"])

        # Must contain user's submitted values
        assert "23" in obs_text or "23.0" in obs_text
        assert "82%" in obs_text or "82.0%" in obs_text
        assert "74%" in obs_text or "74.0%" in obs_text

        # Group comparison benchmarks must be clearly identified
        assert "learning group average" in obs_text

    def test_key_observations_update_dynamically_when_inputs_change(self):
        """Verify observations update whenever a user provides different inputs."""
        # Submission A
        res_a = learnmap_service.analyze_student({
            "study_hours_per_week": 24.0,
            "revision_frequency": 4,
            "practical_frequency": 4,
            "attendance_percentage": 88.0,
            "current_marks": 85.0,
        })
        obs_a = " ".join(res_a["key_observations"])
        assert "24" in obs_a
        assert "88%" in obs_a
        assert "85%" in obs_a

        # Submission B: completely different values
        res_b = learnmap_service.analyze_student({
            "study_hours_per_week": 11.5,
            "revision_frequency": 1,
            "practical_frequency": 2,
            "attendance_percentage": 67.0,
            "current_marks": 52.0,
        })
        obs_b = " ".join(res_b["key_observations"])
        assert "11.5" in obs_b
        assert "67%" in obs_b
        assert "52%" in obs_b

        # Observations must differ between inputs
        assert obs_a != obs_b

    def test_get_metadata_schema(self):
        meta = learnmap_service.get_metadata()
        assert meta["module_name"] == "LearnMap AI"
        assert len(meta["features"]) == 5
        feature_names = [f["name"] for f in meta["features"]]
        assert feature_names == [
            "study_hours_per_week",
            "revision_frequency",
            "practical_frequency",
            "attendance_percentage",
            "current_marks",
        ]
        assert "learning_preference" not in feature_names
        assert "ai_tools_usage" not in feature_names
        assert "cluster_profiles" in meta
        assert "clustering_metrics" in meta


# ── 4. API Endpoints Integration ──────────────────────────────────────────────

class TestLearnMapApiEndpoints:
    """Verify HTTP API endpoints mounted at /api/learnmap."""

    def test_metadata_endpoint_success(self, client):
        res = client.get("/api/learnmap/metadata")
        assert res.status_code == 200
        data = res.get_json()
        assert data["status"] == "success"
        assert data.get("success") is True
        assert "features" in data["data"]
        assert len(data["data"]["features"]) == 5

    def test_analyze_endpoint_success(self, client):
        payload = {
            "study_hours_per_week": 20.0,
            "revision_frequency": 3,
            "practical_frequency": 4,
            "attendance_percentage": 85.0,
            "current_marks": 80.0,
        }
        res = client.post("/api/learnmap/analyze", json=payload)
        assert res.status_code == 200
        data = res.get_json()
        assert data["status"] == "success"
        assert data.get("success") is True
        assert data.get("message") == "Study behaviour analysis completed successfully."
        assert "learning_group" in data["data"]
        assert "key_observations" in data["data"]
        obs_text = " ".join(data["data"]["key_observations"])
        assert "20" in obs_text
        assert "85%" in obs_text
        assert "80%" in obs_text
        assert "practical_recommendations" in data["data"]
        assert len(data["data"]["practical_recommendations"]) == 3

    def test_analyze_endpoint_nested_data(self, client):
        payload = {
            "data": {
                "study_hours_per_week": 12.0,
                "revision_frequency": 2,
                "practical_frequency": 2,
                "attendance_percentage": 78.0,
                "current_marks": 68.0,
            }
        }
        res = client.post("/api/learnmap/analyze", json=payload)
        assert res.status_code == 200
        data = res.get_json()
        assert data["status"] == "success"
        assert data.get("success") is True

    def test_analyze_endpoint_rejects_non_json(self, client):
        res = client.post("/api/learnmap/analyze", data="plain text", content_type="text/plain")
        assert res.status_code == 400
        data = res.get_json()
        assert data["status"] == "error"
        assert data.get("success") is False

    def test_analyze_endpoint_validation_failure(self, client):
        payload = {
            "study_hours_per_week": 20.0,
            # missing revision_frequency
            "practical_frequency": 2,
            "attendance_percentage": 80.0,
            "current_marks": 70.0,
        }
        res = client.post("/api/learnmap/analyze", json=payload)
        assert res.status_code == 400
        data = res.get_json()
        assert data["status"] == "error"
        assert data.get("success") is False
        assert "review course material" in data["message"]


# ── 5. Page Route & UI Integration ────────────────────────────────────────────

class TestLearnMapPage:
    """Verify HTML template rendering and navigation integration."""

    def test_learnmap_page_renders_200(self, client):
        res = client.get("/learnmap")
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert "LearnMap AI" in html
        assert "field-study-hours" in html
        assert "field-revision-freq" in html
        assert "field-practical-freq" in html
        assert "field-attendance" in html
        assert "field-marks" in html
        assert "btn-analyze" in html
        assert "state-success" in html
        assert "state-error" in html
        assert "res-group-name" in html
        assert "res-recommendations-list" in html
        assert "res-plan-list" in html
        assert "metric-bars-container" in html

    def test_removed_features_not_in_page(self, client):
        res = client.get("/learnmap")
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert "field-learning-pref" not in html
        assert "field-ai-tools" not in html
        assert "learning_preference" not in html
        assert "ai_tools_usage" not in html

    def test_sidebar_contains_learnmap_link(self, client):
        res = client.get("/dashboard")
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert "/learnmap" in html
        assert "LearnMap AI" in html

    def test_no_demo_profile_buttons(self, client):
        res = client.get("/learnmap")
        html = res.data.decode("utf-8")
        assert "Quick Load Demo Profile" not in html
        assert "demo-profile" not in html.lower()


# ── 6. Regression Isolation Checks ────────────────────────────────────────────

class TestRegressionIsolation:
    """Verify existing modules and database remain unaffected."""

    def test_academic_performance_model_unchanged(self):
        academic_model_path = os.path.join("cv_ml", "academic_models", "saved_models", "setting_a_best_model.joblib")
        assert os.path.exists(academic_model_path)
        model = joblib.load(academic_model_path)
        assert hasattr(model, "predict")

    def test_attendance_prediction_model_unchanged(self):
        logistic_path = os.path.join("cv_ml", "prediction_models", "saved_models", "logistic_model.json")
        assert os.path.exists(logistic_path)
        with open(logistic_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "weights" in data or "coefficients" in data or "scaler" in data
