"""
test_academic_api.py
====================
Unit and integration tests for the Academic Performance API endpoints and HTML page.
Verifies:
  - GET /api/academic/metadata returns valid schema and numerical specs
  - GET /api/academic/benchmark returns multi-scenario comparison data
  - POST /api/academic/predict works with strictly Academic & Attendance features
  - Target leakage prevention: strict 400 rejection of G3 and derived target keys
  - Temporal leakage prevention: strict 400 rejection of G1/G2 in early mode
  - Comprehensive input validation: missing fields, out-of-bounds numbers
  - HTML page route /academic-performance loads with status 200
  - Model caching and error isolation
"""

import json
import pytest
from unittest.mock import patch
from backend.app import create_app
from backend.app.config.settings import DevelopmentSQLiteConfig


@pytest.fixture(scope="module")
def app():
    """Create test application instance with SQLite config."""
    application = create_app(DevelopmentSQLiteConfig)
    application.config["TESTING"] = True
    return application


@pytest.fixture
def client(app):
    return app.test_client()


class TestAcademicMetadataAndBenchmarkEndpoints:
    """Verify metadata and benchmark information routes."""

    def test_metadata_endpoint_success(self, client):
        res = client.get("/api/academic/metadata")
        assert res.status_code == 200
        data = res.get_json()
        assert data["status"] == "success"
        payload = data["data"]
        assert "numerical_spec_early" in payload
        assert "numerical_spec_mid" in payload
        assert "scenarios" in payload
        assert "failures" in payload["numerical_spec_early"]
        assert "studytime" in payload["numerical_spec_early"]
        assert "absences" not in payload["numerical_spec_early"]
        assert "G1" in payload["numerical_spec_mid"]
        assert "G2" in payload["numerical_spec_mid"]
        assert "absences" not in payload["numerical_spec_mid"]

    def test_benchmark_endpoint_success(self, client):
        res = client.get("/api/academic/benchmark")
        assert res.status_code == 200
        data = res.get_json()
        assert data["status"] == "success"
        payload = data["data"]
        assert "EDUCATIONAL BENCHMARK NOTICE" in payload["notice"]
        assert "scenarios" in payload
        assert "setting_a_mid_semester" in payload["scenarios"]
        assert "setting_b_early_semester" in payload["scenarios"]


class TestAcademicPredictionMetricsOnly:
    """Verify prediction using strictly 4 Academic Metrics (G1, G2, studytime, failures)."""

    def test_predict_success(self, client):
        payload = {
            "G1": 13.0,
            "G2": 14.0,
            "failures": 0,
            "studytime": 2,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["status"] == "success"
        res_data = data["data"]
        assert 0.0 <= res_data["predicted_grade"] <= 20.0
        assert 0.0 <= res_data["percentage"] <= 100.0
        assert "qualitative_band" in res_data
        assert "expected_error" in res_data
        assert res_data["expected_error"]["test_mae"] < 2.0
        assert "top_features" in res_data
        assert len(res_data["top_features"]) == 4
        # Verify features derive from Linear Regression relative standardized coefficients
        feature_names = [f["feature"] for f in res_data["top_features"]]
        assert feature_names == ["G2", "G1", "failures", "studytime"]
        assert res_data["top_features"][0]["importance"] == pytest.approx(0.8091, abs=0.01)
        assert res_data["top_features"][1]["importance"] == pytest.approx(0.1035, abs=0.01)
        # Sum of relative coefficient magnitudes must be approx 100%
        tot_importance = sum(f["importance"] for f in res_data["top_features"])
        assert tot_importance == pytest.approx(1.0, abs=0.01)
        assert "disclaimer" in res_data

    def test_predict_missing_g1_fails(self, client):
        payload = {
            "G2": 14.0,
            "failures": 0,
            "studytime": 2,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 400
        data = res.get_json()
        assert data["status"] == "error"
        assert "Missing required numerical field: 'G1'" in data["message"]

    def test_predict_g2_out_of_bounds(self, client):
        payload = {
            "G1": 12.0,
            "G2": 25.0,  # Max is 20
            "failures": 0,
            "studytime": 2,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 400
        data = res.get_json()
        assert "Field 'G2' must be between 0.0 and 20.0" in data["message"]

    def test_predict_out_of_bounds_failures_fails(self, client):
        payload = {
            "G1": 12.0,
            "G2": 14.0,
            "failures": 10,  # Max is 4
            "studytime": 2,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 400
        data = res.get_json()
        assert "Field 'failures' must be between 0 and 4" in data["message"]

    def test_predict_early_mode_success(self, client):
        payload = {
            "mode": "early",
            "failures": 2,
            "studytime": 1,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 200
        data = res.get_json()
        assert data["status"] == "success"
        res_data = data["data"]
        assert res_data["mode"] == "early"
        assert 0.0 <= res_data["predicted_grade"] <= 20.0
        assert len(res_data["top_features"]) == 2
        assert res_data["top_features"][0]["feature"] in ["failures", "studytime"]

    def test_predict_early_mode_rejects_g1(self, client):
        payload = {
            "mode": "early",
            "G1": 14.0,
            "failures": 2,
            "studytime": 1,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 400
        data = res.get_json()
        assert "not allowed in early-semester prediction mode" in data["message"]


class TestTargetLeakageAndValidation:
    """Verify strict prohibition of target variable G3 and input validation."""

    def test_reject_g3_target_in_payload(self, client):
        payload = {
            "G1": 13.0,
            "G2": 14.0,
            "G3": 15.0,  # Target variable
            "failures": 0,
            "studytime": 2,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 400
        data = res.get_json()
        assert "Target variable 'G3' is strictly prohibited" in data["message"]

    def test_reject_final_grade_synonym(self, client):
        payload = {
            "G1": 13.0,
            "G2": 14.0,
            "final_grade": 18.0,
            "failures": 0,
            "studytime": 2,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 400
        data = res.get_json()
        assert "strictly prohibited" in data["message"]

    def test_reject_non_json_payload(self, client):
        res = client.post(
            "/api/academic/predict",
            data="not json",
            content_type="text/plain"
        )
        assert res.status_code == 400
        data = res.get_json()
        assert "Request payload must be valid JSON" in data["message"]

    def test_reject_invalid_mode(self, client):
        payload = {
            "mode": "invalid_mode",
            "G1": 12.0,
            "G2": 13.0,
            "failures": 0,
            "studytime": 2,
        }
        res = client.post(
            "/api/academic/predict",
            data=json.dumps(payload),
            content_type="application/json"
        )
        assert res.status_code == 400
        data = res.get_json()
        assert "Invalid 'mode'" in data["message"]


class TestAcademicPerformancePage:
    """Verify HTML page rendering and sidebar integration."""

    def test_page_route_renders_200(self, client):
        res = client.get("/academic-performance")
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "Academic Performance Prediction" in html
        assert "Academic &amp; Attendance Metrics" in html
        assert "Predict Final Grade (G3)" in html
        assert "Relative Coefficient Magnitude" in html
        assert "Linear Regression (|&beta;*|)" in html
        assert "causation" in html
        assert "academic.js" in html

    def test_sidebar_has_academic_link(self, client):
        res = client.get("/dashboard")
        assert res.status_code == 200
        html = res.get_data(as_text=True)
        assert "/academic-performance" in html
        assert "Academic Marks" in html


class TestMockedModelBehavior:
    """Verify error handling and isolated pipeline prediction via mocks."""

    def test_missing_model_file_returns_503(self, client):
        payload = {
            "G1": 13.0,
            "G2": 14.0,
            "failures": 0,
            "studytime": 2,
        }
        with patch("backend.app.modules.academic.service.academic_service.get_pipeline", side_effect=FileNotFoundError("Model file missing")):
            res = client.post(
                "/api/academic/predict",
                data=json.dumps(payload),
                content_type="application/json"
            )
            assert res.status_code == 503
            data = res.get_json()
            assert data["status"] == "error"
            assert "Trained academic model artifacts not available" in data["message"]

    def test_isolated_mocked_pipeline_inference(self, client):
        payload = {
            "G1": 13.0,
            "G2": 14.0,
            "failures": 0,
            "studytime": 2,
        }

        class MockPipeline:
            def predict(self, df):
                return [17.5]

        with patch("backend.app.modules.academic.service.academic_service.get_pipeline", return_value=MockPipeline()):
            res = client.post(
                "/api/academic/predict",
                data=json.dumps(payload),
                content_type="application/json"
            )
            assert res.status_code == 200
            data = res.get_json()
            assert data["status"] == "success"
            assert data["data"]["predicted_grade"] == 17.5
            assert data["data"]["percentage"] == 87.5
            assert "Excellent" in data["data"]["qualitative_band"]
            assert data["data"]["band_css"] == "success"
