"""
test_analytics.py  —  Feature 5: Analytics and Dashboard API Tests
===================================================================
Tests for:
  - GET /api/analytics/overview (KPIs, weekly trend, distribution, recent activity)
  - Handling empty database states gracefully without errors or null division
  - Correct KPI counts (Total Students, Present Today, At-Risk Students, Active Subjects)
  - Attendance distribution tiers (Safe, Warning, Critical)
  - GET /api/analytics/at-risk (detection of students below 75% and recovery calculation)
  - GET /api/analytics/trend (chronological attendance velocity points)
  - GET /api/analytics/subject/<id> (per-student summary)
  - Department and semester filtering
"""

import datetime
import pytest

from backend.app.config.database import db
from backend.app.models.student import Student
from backend.app.models.subject import Subject
from backend.app.models.attendance_record import AttendanceRecord


@pytest.fixture(autouse=True)
def clean_tables(app):
    """Ensure each test in test_analytics starts and ends with a clean database."""
    with app.app_context():
        AttendanceRecord.query.delete()
        Student.query.delete()
        Subject.query.delete()
        db.session.commit()
    yield
    with app.app_context():
        AttendanceRecord.query.delete()
        Student.query.delete()
        Subject.query.delete()
        db.session.commit()


# ── Helpers ──────────────────────────────────────────────────────────────────

def _create_student(client, student_id="STU_ANALYTICS_1", name="Analytics Student", dept="Computer Science", sem=3):
    student = Student(
        student_id=student_id,
        name=name,
        department=dept,
        semester=sem,
        is_active=True,
    )
    db.session.add(student)
    db.session.commit()
    return student


def _create_subject(client, code="CS_ANA_1", name="Analytics Subject", dept="Computer Science", sem=3):
    subject = Subject(
        subject_code=code,
        subject_name=name,
        department=dept,
        semester=sem,
        total_classes=40,
        is_active=True,
    )
    db.session.add(subject)
    db.session.commit()
    return subject


def _record_attendance(student_id, subject_id, session_date, session_slot="09:00-10:00", status="present", confidence=0.85):
    rec = AttendanceRecord(
        student_id=student_id,
        subject_id=subject_id,
        session_date=session_date,
        session_slot=session_slot,
        status=status,
        confidence=confidence,
    )
    db.session.add(rec)
    db.session.commit()
    return rec


# ── Overview Endpoint Tests ──────────────────────────────────────────────────

class TestAnalyticsOverview:

    def test_overview_empty_db_returns_safe_defaults(self, client):
        res = client.get("/api/analytics/overview")
        assert res.status_code == 200
        data = res.get_json()["data"]

        # KPIs should be 0, not null or dash
        assert data["kpis"]["total_students"] == 0
        assert data["kpis"]["present_today"] == 0
        assert data["kpis"]["at_risk_students"] == 0
        assert data["kpis"]["active_subjects"] == 0

        # Weekly trend should have 6 days with 0.0 values
        assert len(data["weekly_trend"]["labels"]) == 6
        assert len(data["weekly_trend"]["data"]) == 6
        assert all(val == 0.0 for val in data["weekly_trend"]["data"])

        # Distribution should have 0 counts
        assert data["distribution"]["safe"] == 0
        assert data["distribution"]["warning"] == 0
        assert data["distribution"]["critical"] == 0

        # Recent activity empty
        assert data["recent_activity"] == []

    def test_overview_with_students_and_marked_attendance(self, client):
        stu1 = _create_student(client, student_id="STU_LIVE_1", name="Student One")
        stu2 = _create_student(client, student_id="STU_LIVE_2", name="Student Two")
        sub = _create_subject(client, code="CS_LIVE_1")

        today = datetime.date.today()
        yesterday = today - datetime.timedelta(days=1)

        # Mark both present today
        _record_attendance(stu1.id, sub.id, session_date=today, session_slot="09:00-10:00", confidence=0.88)
        _record_attendance(stu2.id, sub.id, session_date=today, session_slot="09:00-10:00", confidence=0.92)

        # Mark only stu1 present yesterday (slot 10:00-11:00)
        _record_attendance(stu1.id, sub.id, session_date=yesterday, session_slot="10:00-11:00", confidence=0.80)

        res = client.get("/api/analytics/overview")
        assert res.status_code == 200
        data = res.get_json()["data"]

        # KPI verifications
        assert data["kpis"]["total_students"] == 2
        assert data["kpis"]["active_subjects"] == 1
        assert data["kpis"]["present_today"] == 2

        # Student 1 attended 2/2 = 100% (Safe)
        # Student 2 attended 1/2 = 50% (Warning)
        assert data["distribution"]["safe"] == 1
        assert data["distribution"]["warning"] == 1
        assert data["distribution"]["critical"] == 0
        assert data["kpis"]["at_risk_students"] == 1

        # Recent activity contains 3 items, newest first
        assert len(data["recent_activity"]) == 3
        first_item = data["recent_activity"][0]
        assert first_item["student_id"] in ("STU_LIVE_1", "STU_LIVE_2")
        assert first_item["subject_code"] == "CS_LIVE_1"
        assert first_item["status"] == "present"
        assert first_item["confidence"] is not None

    def test_overview_filters_by_department(self, client):
        _create_student(client, student_id="STU_CS", dept="Computer Science")
        _create_student(client, student_id="STU_ME", dept="Mechanical")
        _create_subject(client, code="CS_SUB", dept="Computer Science")
        _create_subject(client, code="ME_SUB", dept="Mechanical")

        # Query only Computer Science
        res = client.get("/api/analytics/overview?department=Computer Science")
        assert res.status_code == 200
        data = res.get_json()["data"]

        assert data["kpis"]["total_students"] == 1
        assert data["kpis"]["active_subjects"] == 1


# ── At-Risk Endpoint Tests ───────────────────────────────────────────────────

class TestAtRiskEndpoint:

    def test_at_risk_empty_returns_empty_list(self, client):
        res = client.get("/api/analytics/at-risk")
        assert res.status_code == 200
        assert res.get_json()["data"] == []

    def test_at_risk_identifies_student_below_75(self, client):
        stu1 = _create_student(client, student_id="STU_SAFE_1")
        stu2 = _create_student(client, student_id="STU_RISK_1")
        sub = _create_subject(client, code="CS_RISK_SUB")

        base_date = datetime.date(2026, 9, 1)

        # 4 distinct sessions conducted:
        # stu1 attends all 4 (100%)
        # stu2 attends 2, absent 2 (50%)
        for i in range(4):
            d = base_date + datetime.timedelta(days=i)
            _record_attendance(stu1.id, sub.id, session_date=d, status="present")

        _record_attendance(stu2.id, sub.id, session_date=base_date, status="present")
        _record_attendance(stu2.id, sub.id, session_date=base_date + datetime.timedelta(days=1), status="present")
        _record_attendance(stu2.id, sub.id, session_date=base_date + datetime.timedelta(days=2), status="absent")
        _record_attendance(stu2.id, sub.id, session_date=base_date + datetime.timedelta(days=3), status="absent")

        res = client.get("/api/analytics/at-risk")
        assert res.status_code == 200
        at_risk = res.get_json()["data"]

        # Only stu2 should be at-risk
        assert len(at_risk) == 1
        assert at_risk[0]["student_id"] == "STU_RISK_1"
        assert at_risk[0]["percentage"] == 50.0
        # 4 conducted, 2 attended -> 3*4 - 4*2 = 12 - 8 = 4 consecutive classes needed
        assert at_risk[0]["classes_needed"] == 4
        assert at_risk[0]["risk"] == "Warning"


# ── Trend Endpoint Tests ─────────────────────────────────────────────────────

class TestTrendEndpoint:

    def test_trend_endpoint_returns_days_count(self, client):
        res = client.get("/api/analytics/trend?days=7")
        assert res.status_code == 200
        points = res.get_json()["data"]
        assert len(points) == 7
        assert "date" in points[0]
        assert "value" in points[0]

    def test_trend_reflects_marked_attendance(self, client):
        stu = _create_student(client, student_id="STU_TREND_1")
        sub = _create_subject(client, code="CS_TREND_SUB")

        today = datetime.date.today()
        _record_attendance(stu.id, sub.id, session_date=today, status="present")

        res = client.get("/api/analytics/trend?days=7")
        assert res.status_code == 200
        points = res.get_json()["data"]

        # Last point is today
        today_point = points[-1]
        assert today_point["date"] == today.strftime("%Y-%m-%d")
        assert today_point["value"] == 100.0
        assert today_point["count"] == 1


# ── Subject Analytics Endpoint Tests ─────────────────────────────────────────

class TestSubjectAnalyticsEndpoint:

    def test_subject_analytics_returns_summary(self, client):
        stu = _create_student(client, student_id="STU_SUBJ_ANA")
        sub = _create_subject(client, code="CS_SUBJ_ANA")

        _record_attendance(stu.id, sub.id, session_date=datetime.date.today())

        res = client.get(f"/api/analytics/subject/{sub.id}")
        assert res.status_code == 200
        data = res.get_json()["data"]
        assert "subject" in data
        assert "students" in data
        assert len(data["students"]) >= 1

    def test_subject_analytics_unknown_returns_404(self, client):
        res = client.get("/api/analytics/subject/999999")
        assert res.status_code == 404
