"""
test_prediction.py  —  Feature 6: Attendance Prediction & What-If Calculator
===========================================================================
Tests for:
  - Attendance percentage calculations (attended / total_conducted * 100)
  - Risk classification (low / medium / high / no_data)
  - Shortage recovery math (consecutive classes needed to reach 75%)
  - Buffer math (classes student can safely miss while remaining >= 75%)
  - Mathematical impossibility detection under semester constraints
  - What-if simulation for future attendance scenarios
  - REST API contracts (/predict, /what-if, /options, /train)
  - Edge cases (0 classes, 100% attendance, invalid inputs, missing student/subject)
"""

import datetime
import json
import pytest
import numpy as np

from backend.app.config.database import db
from backend.app.models.student import Student
from backend.app.models.subject import Subject
from backend.app.models.attendance_record import AttendanceRecord
from backend.app.modules.prediction.service import calculate_metrics, predict_attendance, what_if_prediction


# ── Helpers ──────────────────────────────────────────────────────────────────

def _create_student(client, student_id="STU_PRED_1", name="Prediction Student"):
    student = Student(
        student_id=student_id,
        name=name,
        department="Computer Science",
        semester=3,
        is_active=True,
    )
    db.session.add(student)
    db.session.commit()
    return student


def _create_subject(client, code="CS_PRED_1", name="Prediction Subject", total_classes=40):
    subject = Subject(
        subject_code=code,
        subject_name=name,
        department="Computer Science",
        semester=3,
        total_classes=total_classes,
        is_active=True,
    )
    db.session.add(subject)
    db.session.commit()
    return subject


def _record_attendance_entries(student_id, subject_id, count_present, count_absent):
    """Create a series of distinct attendance records."""
    base_date = datetime.date(2026, 9, 1)
    # Present records
    for i in range(count_present):
        d = base_date + datetime.timedelta(days=i)
        rec = AttendanceRecord(
            student_id=student_id,
            subject_id=subject_id,
            session_date=d,
            session_slot="09:00-10:00",
            status="present",
        )
        db.session.add(rec)

    # Absent records
    for j in range(count_absent):
        d = base_date + datetime.timedelta(days=count_present + j)
        rec = AttendanceRecord(
            student_id=student_id,
            subject_id=subject_id,
            session_date=d,
            session_slot="09:00-10:00",
            status="absent",
        )
        db.session.add(rec)

    db.session.commit()


# ── Mathematical Unit Tests ──────────────────────────────────────────────────

class TestPredictionMath:

    def test_zero_classes_conducted_safe_defaults(self):
        m = calculate_metrics(attended=0, total_conducted=0, planned_classes=40)
        assert m["current_percentage"] == 0.0
        assert m["has_data"] is False
        assert m["risk_level"] == "no_data"
        assert m["classes_needed_for_75"] == 0
        assert m["classes_can_afford_to_miss"] == 0
        assert m["is_mathematically_possible"] is True

    def test_exact_75_percent(self):
        # 3 out of 4 classes = 75.0%
        m = calculate_metrics(attended=3, total_conducted=4)
        assert m["current_percentage"] == 75.0
        assert m["risk_level"] == "low"
        assert m["risk_label"] == "Safe"
        assert m["classes_needed_for_75"] == 0
        # Can afford to miss: floor((4*3 - 3*4)/3) = 0
        assert m["classes_can_afford_to_miss"] == 0

    def test_above_75_percent_with_buffer(self):
        # 9 out of 10 classes = 90.0%
        m = calculate_metrics(attended=9, total_conducted=10)
        assert m["current_percentage"] == 90.0
        assert m["risk_level"] == "low"
        assert m["classes_needed_for_75"] == 0
        # Can afford to miss: floor((4*9 - 3*10)/3) = floor(6/3) = 2 classes
        assert m["classes_can_afford_to_miss"] == 2

    def test_medium_risk_shortage_recovery(self):
        # 7 out of 10 classes = 70.0% (Medium risk)
        # Needed: 3*10 - 4*7 = 30 - 28 = 2 consecutive classes
        m = calculate_metrics(attended=7, total_conducted=10)
        assert m["current_percentage"] == 70.0
        assert m["risk_level"] == "medium"
        assert m["risk_label"] == "Shortage Warning"
        assert m["classes_needed_for_75"] == 2
        assert m["classes_can_afford_to_miss"] == 0
        assert m["is_mathematically_possible"] is True

    def test_high_risk_shortage_recovery(self):
        # 5 out of 10 classes = 50.0% (High risk)
        # Needed: 3*10 - 4*5 = 30 - 20 = 10 consecutive classes
        # Proof: (5+10) / (10+10) = 15/20 = 75%
        m = calculate_metrics(attended=5, total_conducted=10)
        assert m["current_percentage"] == 50.0
        assert m["risk_level"] == "high"
        assert m["risk_label"] == "Critical Shortage"
        assert m["classes_needed_for_75"] == 10

    def test_impossible_to_reach_75_under_semester_cap(self):
        # Semester cap: 40 classes total.
        # Held so far: 35 classes. Attended: 5.
        # Remaining: 5 classes.
        # Max possible attended: 5 + 5 = 10. Max % = 10/40 = 25% < 75%.
        m = calculate_metrics(attended=5, total_conducted=35, planned_classes=40)
        assert m["is_mathematically_possible"] is False
        assert m["max_achievable_percentage"] == 25.0
        assert "impossible" in m["explanation"].lower()


# ── Integration API Tests (/api/prediction/predict) ──────────────────────────

class TestPredictEndpoint:

    def test_predict_with_existing_records(self, client):
        stu = _create_student(client, student_id="STU_PR_API_1")
        sub = _create_subject(client, code="CS_PR_API_1", total_classes=40)

        # 7 present, 3 absent -> 70.0% (Medium risk)
        _record_attendance_entries(stu.id, sub.id, count_present=7, count_absent=3)

        res = client.get(f"/api/prediction/predict?student_id={stu.student_id}&subject_id={sub.id}")
        assert res.status_code == 200
        data = res.get_json()["data"]

        assert data["student"]["student_id"] == "STU_PR_API_1"
        assert data["subject"]["subject_code"] == "CS_PR_API_1"
        assert data["attended_classes"] == 7
        assert data["total_conducted"] == 10
        assert data["current_percentage"] == 70.0
        assert data["risk_level"] == "medium"
        assert data["classes_needed_for_75"] == 2
        assert len(data["trend"]) == 10
        assert len(data["subject_wise"]) >= 1

    def test_predict_lookup_by_institutional_id_string(self, client):
        stu = _create_student(client, student_id="1RUA25CSE7777")
        sub = _create_subject(client, code="CS7777")

        res = client.get(f"/api/prediction/predict?student_id=1RUA25CSE7777&subject_id=CS7777")
        assert res.status_code == 200
        data = res.get_json()["data"]
        assert data["student"]["student_id"] == "1RUA25CSE7777"
        assert data["subject"]["subject_code"] == "CS7777"

    def test_predict_zero_classes_returns_safe_response(self, client):
        stu = _create_student(client, student_id="STU_PR_ZERO")
        sub = _create_subject(client, code="CS_PR_ZERO")

        res = client.get(f"/api/prediction/predict?student_id={stu.id}&subject_id={sub.id}")
        assert res.status_code == 200
        data = res.get_json()["data"]
        assert data["attended_classes"] == 0
        assert data["total_conducted"] == 0
        assert data["current_percentage"] == 0.0
        assert data["risk_level"] == "no_data"

    def test_predict_missing_parameters_returns_400(self, client):
        res1 = client.get("/api/prediction/predict")
        assert res1.status_code == 400
        res2 = client.get("/api/prediction/predict?student_id=1")
        assert res2.status_code == 400

    def test_predict_unknown_student_returns_404(self, client):
        sub = _create_subject(client, code="CS_PR_404")
        res = client.get(f"/api/prediction/predict?student_id=NONEXISTENT_STU&subject_id={sub.id}")
        assert res.status_code == 404

    def test_predict_unknown_subject_returns_404(self, client):
        stu = _create_student(client, student_id="STU_PR_404")
        res = client.get(f"/api/prediction/predict?student_id={stu.id}&subject_id=999999")
        assert res.status_code == 404


# ── What-If Simulation API Tests (/api/prediction/what-if) ───────────────────

class TestWhatIfEndpoint:

    def test_whatif_attending_more_classes_improves_attendance(self, client):
        stu = _create_student(client, student_id="STU_WHATIF_1")
        sub = _create_subject(client, code="CS_WHATIF_1")

        # Currently 5 present, 5 absent -> 50.0% (5/10)
        _record_attendance_entries(stu.id, sub.id, count_present=5, count_absent=5)

        # Simulate attending 10 more classes -> (5+10)/(10+10) = 15/20 = 75.0%
        res = client.get(f"/api/prediction/what-if?student_id={stu.id}&subject_id={sub.id}&extra_classes=10")
        assert res.status_code == 200
        data = res.get_json()["data"]

        assert data["current_percentage"] == 50.0
        assert data["predicted_percentage"] == 75.0
        assert data["projected_attended"] == 15
        assert data["projected_conducted"] == 20
        assert data["new_risk_level"] == "low"
        assert data["new_classes_needed_for_75"] == 0
        assert "75.0%" in data["message"]

    def test_whatif_missing_classes_drops_attendance(self, client):
        stu = _create_student(client, student_id="STU_WHATIF_2")
        sub = _create_subject(client, code="CS_WHATIF_2")

        # Currently 8 present, 2 absent -> 80.0% (8/10)
        _record_attendance_entries(stu.id, sub.id, count_present=8, count_absent=2)

        # Missing 2 classes -> 8/12 = 66.7%
        res = client.get(f"/api/prediction/what-if?student_id={stu.id}&subject_id={sub.id}&extra_classes=0&missed_classes=2")
        assert res.status_code == 200
        data = res.get_json()["data"]

        assert data["current_percentage"] == 80.0
        assert data["predicted_percentage"] == 66.7
        assert data["projected_conducted"] == 12
        assert data["new_risk_level"] == "medium"

    def test_whatif_negative_classes_returns_400(self, client):
        stu = _create_student(client, student_id="STU_WHATIF_NEG")
        sub = _create_subject(client, code="CS_WHATIF_NEG")

        res = client.get(f"/api/prediction/what-if?student_id={stu.id}&subject_id={sub.id}&extra_classes=-5")
        assert res.status_code == 400


# ── Options & Training Assessment Endpoints ──────────────────────────────────

class TestOptionsAndTrain:

    def test_options_endpoint_returns_lists(self, client):
        _create_student(client, student_id="STU_OPT_1")
        _create_subject(client, code="CS_OPT_1")

        res = client.get("/api/prediction/options")
        assert res.status_code == 200
        data = res.get_json()["data"]
        assert len(data["students"]) >= 1
        assert len(data["subjects"]) >= 1

    def test_train_endpoint_reports_status(self, client):
        res = client.post("/api/prediction/train")
        assert res.status_code == 200
        data = res.get_json()["data"]
        assert isinstance(data["is_trained"], bool)
        assert "calculator_status" in data
        assert "minimum_required_records" in data


# ── ML Unit Tests: Gradient Descent, Features & Pipeline ─────────────────────

class TestGradientDescentMath:

    def test_sigmoid_numerical_stability(self):
        import numpy as np
        from cv_ml.prediction_models.gradient_descent import sigmoid

        # Zero input should produce exactly 0.5
        assert sigmoid(np.array([0.0]))[0] == pytest.approx(0.5, abs=1e-6)

        # Extreme values should not overflow or produce NaN
        large_pos = sigmoid(np.array([1000.0]))[0]
        large_neg = sigmoid(np.array([-1000.0]))[0]
        assert np.isfinite(large_pos)
        assert np.isfinite(large_neg)
        assert large_pos > 0.999
        assert large_neg < 0.001

    def test_binary_cross_entropy_loss(self):
        import numpy as np
        from cv_ml.prediction_models.gradient_descent import binary_cross_entropy

        y_true = np.array([1.0, 0.0])
        # Near-perfect predictions -> near-zero loss
        y_pred_good = np.array([0.99, 0.01])
        loss_good = binary_cross_entropy(y_true, y_pred_good)
        assert loss_good < 0.05

        # Inverted predictions -> high loss
        y_pred_bad = np.array([0.01, 0.99])
        loss_bad = binary_cross_entropy(y_true, y_pred_bad)
        assert loss_bad > 2.0

    def test_gradient_descent_convergence_on_separable_data(self):
        import numpy as np
        from cv_ml.prediction_models.gradient_descent import GradientDescent

        # Simple 1-D linearly separable dataset
        X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]], dtype=np.float64)
        y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)

        gd = GradientDescent(learning_rate=0.2, max_iterations=200, batch_size=None, tolerance=1e-6)
        gd.run(X, y)

        # Training loss should have dropped
        assert gd.loss_history_[-1] < gd.loss_history_[0]
        # Weight on X should be positive (larger X -> higher P(y=1))
        assert gd.weights_[0] > 0.0

        # Predictions should match ground truth
        preds = gd.predict(X)
        np.testing.assert_array_equal(preds, y)


class TestFeatureEngineeringPipeline:

    def test_feature_extraction_values(self):
        import numpy as np
        from cv_ml.prediction_models.feature_engineering import build_features

        # 4 records: 3 present, 1 absent on a Friday
        recs = [
            {"session_date": "2026-09-01", "status": "present"},  # Tuesday
            {"session_date": "2026-09-02", "status": "present"},  # Wednesday
            {"session_date": "2026-09-04", "status": "absent"},   # Friday
            {"session_date": "2026-09-07", "status": "present"},  # Monday
        ]
        feats = build_features(recs, total_classes=40, reference_date=datetime.date(2026, 9, 8))

        assert len(feats) == 5
        # 1. current_percentage: 3/4 = 75.0%
        assert feats[0] == pytest.approx(75.0, abs=1e-4)
        # 2. classes_remaining: 40 - 4 = 36
        assert feats[1] == 36.0
        # 3. recent_trend: all 4 are within 14 days -> 75.0%
        assert feats[2] == pytest.approx(75.0, abs=1e-4)
        # 4. absence_streak: max consecutive absent = 1
        assert feats[3] == 1.0
        # 5. day_of_week_pattern: 1 absence on Friday -> 1/1 = 1.0
        assert feats[4] == pytest.approx(1.0, abs=1e-4)

    def test_normalization_avoids_data_leakage(self):
        import numpy as np
        from cv_ml.prediction_models.feature_engineering import normalise

        train_data = np.array([[10.0, 20.0], [20.0, 40.0]], dtype=np.float64)
        test_data = np.array([[15.0, 30.0]], dtype=np.float64)

        train_norm, mean, std = normalise(train_data)
        # Mean of train_norm should be ~0, std ~1
        np.testing.assert_allclose(np.mean(train_norm, axis=0), [0.0, 0.0], atol=1e-7)

        # Scale test_data using train's mean and std
        test_norm, _, _ = normalise(test_data, mean=mean, std=std)
        # (15 - 15) / 5 = 0.0
        assert test_norm[0, 0] == pytest.approx(0.0, abs=1e-6)

    def test_model_evaluator_metrics(self):
        import numpy as np
        from cv_ml.prediction_models.model_evaluator import evaluate_model

        y_true = np.array([1, 1, 0, 0, 1])
        y_pred = np.array([1, 1, 0, 1, 1])  # 1 false positive

        metrics = evaluate_model(y_true, y_pred)
        assert metrics["accuracy"] == pytest.approx(0.80, abs=1e-4)
        assert metrics["recall"] == pytest.approx(1.0, abs=1e-4)  # 3/3 true positives identified
        assert metrics["precision"] == pytest.approx(0.75, abs=1e-4)  # 3/4 predicted positives correct
        assert "confusion_matrix" in metrics

        # With probability scores
        y_prob = np.array([0.9, 0.8, 0.1, 0.7, 0.95])
        metrics_prob = evaluate_model(y_true, y_pred, y_prob)
        assert "roc_auc" in metrics_prob
        assert metrics_prob["roc_auc"] > 0.80


class TestAttendancePredictorPipeline:

    def test_untrained_predictor_reports_model_available_false(self):
        from cv_ml.prediction_models.attendance_predictor import AttendancePredictor

        predictor = AttendancePredictor()
        res = predictor.predict_from_features([75.0, 20.0, 75.0, 1.0, 0.2])
        assert res["model_available"] is False
        assert res["status"] == "untrained"
        assert "input_features" in res
        assert res["input_features"]["current_percentage"] == 75.0

    def test_predictor_train_and_json_roundtrip(self, tmp_path):
        import numpy as np
        from cv_ml.prediction_models.attendance_predictor import AttendancePredictor

        # Synthetic 20 samples (10 safe, 10 shortage)
        np.random.seed(42)
        X_safe = np.column_stack([
            np.random.uniform(75, 95, 10),  # current_percentage
            np.random.uniform(5, 20, 10),   # classes_remaining
            np.random.uniform(75, 100, 10), # recent_trend
            np.random.uniform(0, 1, 10),    # absence_streak
            np.random.uniform(0, 0.3, 10),  # day_of_week_pattern
        ])
        X_short = np.column_stack([
            np.random.uniform(40, 65, 10),
            np.random.uniform(5, 20, 10),
            np.random.uniform(30, 60, 10),
            np.random.uniform(2, 5, 10),
            np.random.uniform(0.4, 0.9, 10),
        ])
        X = np.vstack([X_safe, X_short])
        y = np.array([1.0] * 10 + [0.0] * 10)

        predictor = AttendancePredictor(learning_rate=0.1, max_iterations=500)
        metrics = predictor.train(X, y, test_size=0.25, random_state=42)
        assert predictor.is_trained is True
        assert "accuracy" in metrics

        # Predict with trained model
        safe_sample = [90.0, 10.0, 95.0, 0.0, 0.1]
        res = predictor.predict_from_features(safe_sample)
        assert res["model_available"] is True
        assert res["p_safe"] > 0.50
        assert res["ml_risk_level"] == "low"

        # Save and reload
        save_file = str(tmp_path / "test_model.json")
        predictor.save(save_file)

        loaded_predictor = AttendancePredictor()
        assert loaded_predictor.load(save_file) is True
        assert loaded_predictor.is_trained is True

        res_loaded = loaded_predictor.predict_from_features(safe_sample)
        assert res_loaded["p_safe"] == pytest.approx(res["p_safe"], abs=1e-4)

    def test_predict_endpoint_contains_ml_prediction(self, client):
        stu = _create_student(client, student_id="STU_ML_API_1")
        sub = _create_subject(client, code="CS_ML_API_1")

        _record_attendance_entries(stu.id, sub.id, count_present=4, count_absent=1)

        res = client.get(f"/api/prediction/predict?student_id={stu.id}&subject_id={sub.id}")
        assert res.status_code == 200
        data = res.get_json()["data"]

        assert "ml_prediction" in data
        ml_res = data["ml_prediction"]
        assert "model_available" in ml_res
        assert "input_features" in ml_res
        assert ml_res["input_features"]["current_percentage"] == 80.0


# ── Prediction Consistency & Robustness Tests ─────────────────────────────────

class TestPredictionConsistency:

    def test_feature_scaling_uses_training_statistics(self):
        """Verify that inference strictly scales inputs with stored scaler statistics."""
        from cv_ml.prediction_models.attendance_predictor import AttendancePredictor, DEFAULT_MODEL_PATH
        from cv_ml.prediction_models.gradient_descent import sigmoid

        predictor = AttendancePredictor()
        if not predictor.load(DEFAULT_MODEL_PATH):
            pytest.skip("Trained model JSON not available")

        # Passing the exact scaler mean vector should result in normalized z = 0, so p_safe = sigmoid(bias)
        mean_features = predictor.scaler_mean_.tolist()
        res = predictor.predict_from_features(mean_features)
        expected_p_safe = float(sigmoid(np.array([predictor.optimiser.bias_]))[0])
        assert res["p_safe"] == pytest.approx(expected_p_safe, abs=1e-3)

    def test_probability_to_label_mapping(self):
        """Verify that risk levels and descriptive labels map monotonically with p_safe."""
        from cv_ml.prediction_models.attendance_predictor import AttendancePredictor

        predictor = AttendancePredictor()
        # Verify direct threshold mapping logic
        assert predictor._assign_risk(0.95) == "low"
        assert predictor._assign_risk(0.60) == "low"
        assert predictor._assign_risk(0.59) == "medium"
        assert predictor._assign_risk(0.30) == "medium"
        assert predictor._assign_risk(0.29) == "high"
        assert predictor._assign_risk(0.01) == "high"

    def test_critically_low_attendance_unrecorded_sessions_consistency(self, client):
        """
        Verify that when a cohort has 6 conducted sessions and a student only attended 2
        (unrecorded in the other 4 sessions), both rule-based metrics and ML feature extraction
        consistently evaluate 33.3% attendance and classify the student as high risk.
        """
        from cv_ml.prediction_models.attendance_predictor import DEFAULT_MODEL_PATH
        import os

        # Create two students and a shared subject
        stu_active = _create_student(client, student_id="STU_ACTIVE_COHORT")
        stu_absent = _create_student(client, student_id="STU_CRITICALLY_LOW")
        sub = _create_subject(client, code="CS_CRIT_COHORT", total_classes=40)

        # 6 sessions conducted for this subject across dates/slots
        base_date = datetime.date(2026, 10, 1)
        slots = ["09:00-10:00", "13:00-14:00"]
        for day in range(3):
            d = base_date + datetime.timedelta(days=day)
            for slot in slots:
                # Active student attended all 6 sessions
                rec1 = AttendanceRecord(
                    student_id=stu_active.id,
                    subject_id=sub.id,
                    session_date=d,
                    session_slot=slot,
                    status="present",
                )
                db.session.add(rec1)

        # Critically low student only attended the 2 sessions on day 2
        d_attended = base_date + datetime.timedelta(days=1)
        for slot in slots:
            rec2 = AttendanceRecord(
                student_id=stu_absent.id,
                subject_id=sub.id,
                session_date=d_attended,
                session_slot=slot,
                status="present",
            )
            db.session.add(rec2)
        db.session.commit()

        res = client.get(f"/api/prediction/predict?student_id={stu_absent.id}&subject_id={sub.id}")
        assert res.status_code == 200
        data = res.get_json()["data"]

        # Rule-based calculations: 2 attended out of 6 conducted = 33.3%
        assert data["total_conducted"] == 6
        assert data["attended_classes"] == 2
        assert data["absent_count"] == 4
        assert data["current_percentage"] == pytest.approx(33.3, abs=0.1)
        assert data["risk_level"] == "high"
        assert data["risk_label"] == "Critical Shortage"

        # ML prediction consistency: feature current_percentage must match rule-based 33.3%, NOT 100%
        ml_res = data["ml_prediction"]
        assert ml_res["input_features"]["current_percentage"] == pytest.approx(33.33, abs=0.1)
        assert ml_res["input_features"]["absence_streak"] >= 1.0

        if os.path.exists(DEFAULT_MODEL_PATH):
            assert ml_res["status"] == "trained"
            assert ml_res["p_safe"] < 0.10  # Low probability of being safe
            assert ml_res["p_risk"] > 0.90  # High risk of shortage
            assert ml_res["ml_risk_level"] == "high"

    def test_safe_attendance_high_attendance_consistency(self, client):
        """
        Verify that a student with 100% attendance receives consistent Safe classification
        across both rule-based metrics and the ML predictor.
        """
        from cv_ml.prediction_models.attendance_predictor import DEFAULT_MODEL_PATH
        import os

        stu = _create_student(client, student_id="STU_SAFE_HIGH")
        sub = _create_subject(client, code="CS_SAFE_HIGH", total_classes=40)

        # 8 sessions, all attended
        base_date = datetime.date(2026, 10, 1)
        for i in range(8):
            d = base_date + datetime.timedelta(days=i)
            rec = AttendanceRecord(
                student_id=stu.id,
                subject_id=sub.id,
                session_date=d,
                session_slot="09:00-10:00",
                status="present",
            )
            db.session.add(rec)
        db.session.commit()

        res = client.get(f"/api/prediction/predict?student_id={stu.id}&subject_id={sub.id}")
        assert res.status_code == 200
        data = res.get_json()["data"]

        assert data["total_conducted"] == 8
        assert data["attended_classes"] == 8
        assert data["absent_count"] == 0
        assert data["current_percentage"] == 100.0
        assert data["risk_level"] == "low"
        assert data["risk_label"] == "Safe"

        ml_res = data["ml_prediction"]
        assert ml_res["input_features"]["current_percentage"] == 100.0
        assert ml_res["input_features"]["absence_streak"] == 0.0

        if os.path.exists(DEFAULT_MODEL_PATH):
            assert ml_res["status"] == "trained"
            assert ml_res["p_safe"] > 0.80
            assert ml_res["ml_risk_level"] == "low"

