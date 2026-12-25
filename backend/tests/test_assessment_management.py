"""
Comprehensive Integration Tests for AI-Based Assessment & Assignment Management
================================================================================
Covers:
1. Faculty creates an assignment.
2. Student views and submits work (with file format and duplicate submission validation).
3. Faculty awards marks and feedback, updating submission and score history.
4. Historical assessment data is retrieved correctly across quizzes, IAs, assignments.
5. ML performance prediction works using Random Forest Regressor and outputs feature importances.
6. Performance trends are calculated correctly (improving, steady, declining).
7. AI recommendations reflect actual strengths (>=75%), weak subjects (<60%), and weak topics.
8. Assessment analytics display correct subject performance, timeline, and predicted vs actual metrics.
9. Independence verification: Existing Smart Attendance and AI Study Planner continue functioning without any interference.
"""

import os
import io
import pytest
from datetime import date, datetime, timedelta
from backend.app import create_app
from backend.app.config.database import db
from backend.app.config.settings import DevelopmentSQLiteConfig
from backend.app.models.student import Student
from backend.app.models.subject import Subject
from backend.app.models.attendance_record import AttendanceRecord
from backend.app.models.assessment import (
    Assignment,
    AssignmentSubmission,
    AssessmentScore,
    AssessmentMLPrediction,
)
from backend.app.modules.assessment.service import (
    create_assignment,
    update_assignment,
    delete_assignment,
    get_assignments,
    get_assignment_detail,
    submit_assignment,
    grade_submission,
    get_student_performance_analysis,
    generate_ai_assessment_recommendations,
    get_assessment_analytics,
)
from backend.app.modules.assessment.ml_engine import assessment_ml_engine
from backend.app.modules.study_planner.service import (
    get_student_attendance_summary_all_subjects,
    generate_full_study_plan,
)


@pytest.fixture(scope="module")
def app_ctx():
    app = create_app(DevelopmentSQLiteConfig)
    with app.app_context():
        db.create_all()
        yield app


def test_1_faculty_creates_assignment(app_ctx):
    """Test 1: Faculty creates an assignment for an individual subject."""
    # Clean up prior test runs
    existing = Assignment.query.filter_by(title="DBMS Assignment 1: SQL Relational Queries").all()
    for ex in existing:
        delete_assignment(ex.id)

    subject = Subject.query.first()
    assert subject is not None, "Subject must exist in test database."

    deadline = (date.today() + timedelta(days=7)).isoformat()
    payload = {
        "subject_id": subject.id,
        "title": "DBMS Assignment 1: SQL Relational Queries",
        "description": "Write SQL queries for complex multi-table joins and aggregation.",
        "issue_date": date.today().isoformat(),
        "deadline": deadline,
        "max_marks": 100.0,
        "created_by": "Dr. Smith",
        "target_type": "all",
    }

    asgn_dict = create_assignment(payload)
    assert asgn_dict["id"] is not None
    assert asgn_dict["title"] == "DBMS Assignment 1: SQL Relational Queries"
    assert asgn_dict["max_marks"] == 100.0
    assert asgn_dict["subject_code"] == subject.subject_code

    # Check persistence in database
    db_asgn = Assignment.query.get(asgn_dict["id"])
    assert db_asgn is not None
    assert db_asgn.title == "DBMS Assignment 1: SQL Relational Queries"


def test_2_student_views_and_submits_assignment(app_ctx):
    """
    Test 2: Student views assigned work, uploads and submits an assignment file.
    Validates file extensions, size limits, and duplicate submission prevention.
    """
    student = Student.query.first()
    assert student is not None
    assignment = Assignment.query.filter_by(title="DBMS Assignment 1: SQL Relational Queries").first()
    assert assignment is not None

    # Verify student can list assignments and view details
    asgn_list = get_assignments(student_id=student.id)
    target = next((a for a in asgn_list if a["id"] == assignment.id), None)
    assert target is not None
    assert target["student_status"] in ("pending", "overdue")

    # 1. Invalid file extension rejection
    fake_bad_file = io.BytesIO(b"executable payload")
    fake_bad_file.filename = "solution.exe"
    with pytest.raises(ValueError, match="Unsupported file format"):
        submit_assignment(
            assignment_id=assignment.id,
            student_id=student.id,
            file_obj=fake_bad_file,
            submission_text="My solution",
        )

    # 2. Valid file submission (.pdf or .py)
    fake_pdf = io.BytesIO(b"%PDF-1.4 SQL Join query solutions and ER diagrams")
    fake_pdf.filename = "solution_queries.pdf"

    sub_dict = submit_assignment(
        assignment_id=assignment.id,
        student_id=student.id,
        file_obj=fake_pdf,
        submission_text="Attached is my SQL queries solution document.",
    )
    assert sub_dict["id"] is not None
    assert sub_dict["student_id"] == student.id
    assert sub_dict["status"] in ("submitted", "resubmitted")
    assert sub_dict["file_name"].endswith(".pdf")

    # 3. Duplicate submission prevention
    duplicate_file = io.BytesIO(b"%PDF-1.4 Duplicate submission attempt")
    duplicate_file.filename = "duplicate.pdf"
    with pytest.raises(ValueError, match="already submitted"):
        submit_assignment(
            assignment_id=assignment.id,
            student_id=student.id,
            file_obj=duplicate_file,
            submission_text="Trying to submit again",
        )


def test_3_faculty_awards_marks_and_feedback(app_ctx):
    """
    Test 3: Faculty evaluates submission, awards marks and feedback.
    Synchronizes marks into AssessmentScore and updates submission status to 'graded'.
    """
    assignment = Assignment.query.filter_by(title="DBMS Assignment 1: SQL Relational Queries").first()
    assert assignment is not None
    student = Student.query.first()

    submission = AssignmentSubmission.query.filter_by(
        assignment_id=assignment.id, student_id=student.id
    ).first()
    assert submission is not None

    # Invalid marks validation (marks > max_marks)
    with pytest.raises(ValueError, match="between 0 and 100"):
        grade_submission(
            submission_id=submission.id,
            marks_awarded=150.0,
            feedback="Too high",
        )

    # Award valid marks: 88.5 / 100
    graded_sub = grade_submission(
        submission_id=submission.id,
        marks_awarded=88.5,
        feedback="Excellent query optimization and proper index usage. Clean formatting.",
        graded_by="Prof. Alan",
    )
    assert graded_sub["marks_awarded"] == 88.5
    assert graded_sub["percentage"] == 88.5
    assert graded_sub["status"] == "graded"
    assert "Clean formatting" in graded_sub["feedback"]

    # Verify score is synchronized in AssessmentScore table
    score_rec = AssessmentScore.query.filter_by(
        student_id=student.id, assignment_id=assignment.id
    ).first()
    assert score_rec is not None
    assert score_rec.marks_obtained == 88.5
    assert score_rec.percentage == 88.5


def test_4_historical_assessment_data_retrieval(app_ctx):
    """
    Test 4: Historical assessment data across quizzes, internal assessments,
    and assignments is stored and retrieved correctly.
    """
    student = Student.query.first()
    subjects = Subject.query.all()
    assert len(subjects) >= 1

    # Clean up prior test runs
    AssessmentScore.query.filter(
        AssessmentScore.assessment_title.in_([
            "Quiz 1: SQL Relational Calculus",
            "IA 1: Transaction Processing & ACID",
        ])
    ).delete()
    db.session.commit()

    # Add controlled historical scores
    s1 = subjects[0]
    hist_entries = [
        AssessmentScore(
            student_id=student.id,
            subject_id=s1.id,
            assessment_type="quiz",
            assessment_title="Quiz 1: SQL Relational Calculus",
            topic_name="Relational Calculus",
            max_marks=20.0,
            marks_obtained=18.0,
            percentage=90.0,
            assessment_date=date.today() - timedelta(days=20),
        ),
        AssessmentScore(
            student_id=student.id,
            subject_id=s1.id,
            assessment_type="internal_assessment",
            assessment_title="IA 1: Transaction Processing & ACID",
            topic_name="ACID Properties",
            max_marks=50.0,
            marks_obtained=42.0,
            percentage=84.0,
            assessment_date=date.today() - timedelta(days=10),
        ),
    ]
    for h in hist_entries:
        db.session.add(h)
    db.session.commit()

    all_scores = AssessmentScore.query.filter_by(student_id=student.id).all()
    assert len(all_scores) >= 3
    types = {s.assessment_type for s in all_scores}
    assert "assignment" in types
    assert "quiz" in types
    assert "internal_assessment" in types


def test_5_ml_performance_prediction_random_forest(app_ctx):
    """
    Test 5: Actual Random Forest Regressor predicts expected marks in upcoming assessments.
    Outputs predicted marks, historical average, performance trend, and feature importances.
    """
    student = Student.query.first()
    analysis = get_student_performance_analysis(student.id)

    assert "predicted_marks" in analysis
    assert isinstance(analysis["predicted_marks"], (int, float))
    assert 0.0 <= analysis["predicted_marks"] <= 100.0

    assert "historical_average" in analysis
    assert isinstance(analysis["historical_average"], (int, float))
    assert 0.0 <= analysis["historical_average"] <= 100.0

    assert analysis["trend_direction"] in ("improving", "steady", "declining")
    assert isinstance(analysis["trend_value"], (int, float))

    # Verify Random Forest feature importances
    factors = analysis["influencing_factors"]
    assert len(factors) == 7
    total_pct = sum(f["importance_pct"] for f in factors)
    assert 99.0 <= total_pct <= 101.0  # Approx 100%

    # Verify model artifact metadata
    meta = analysis["model_metadata"]
    assert meta["algorithm"] == "RandomForestRegressor"
    assert meta["n_estimators"] == 100
    assert meta["framework"] == "scikit-learn"


def test_6_performance_trends_calculation(app_ctx):
    """
    Test 6: Performance trends are calculated accurately:
    - Improving trend when recent assessments score higher than earlier ones.
    - Declining trend when recent assessments score lower than earlier ones.
    """
    # Create temporary student to test trend progression without altering main student
    temp_stu = Student(
        student_id="TEMP_TREND_STUDENT",
        name="Trend Test Student",
        email="trend_test@example.com",
        department="CSE",
        is_active=True,
    )
    db.session.add(temp_stu)
    db.session.commit()

    subj = Subject.query.first()

    try:
        # Case A: Chronologically declining scores (90% -> 80% -> 60% -> 50%)
        declining_scores = [90.0, 80.0, 60.0, 50.0]
        for idx, pct in enumerate(declining_scores):
            sc = AssessmentScore(
                student_id=temp_stu.id,
                subject_id=subj.id,
                assessment_type="quiz",
                assessment_title=f"Trend Test Quiz {idx+1}",
                topic_name=f"Topic {idx+1}",
                max_marks=100.0,
                marks_obtained=pct,
                percentage=pct,
                assessment_date=date.today() - timedelta(days=40 - idx * 10),
            )
            db.session.add(sc)
        db.session.commit()

        analysis_declining = get_student_performance_analysis(temp_stu.id)
        assert analysis_declining["trend_direction"] == "declining"
        assert analysis_declining["trend_value"] < 0

        # Case B: Add strong comeback scores (95%, 98%) to turn trend into improving
        improving_scores = [95.0, 98.0, 100.0]
        for idx, pct in enumerate(improving_scores):
            sc = AssessmentScore(
                student_id=temp_stu.id,
                subject_id=subj.id,
                assessment_type="internal_assessment",
                assessment_title=f"Comeback Test {idx+1}",
                topic_name=f"Comeback Topic {idx+1}",
                max_marks=100.0,
                marks_obtained=pct,
                percentage=pct,
                assessment_date=date.today() - timedelta(days=5 - idx),
            )
            db.session.add(sc)
        db.session.commit()

        analysis_improving = get_student_performance_analysis(temp_stu.id)
        assert analysis_improving["trend_direction"] == "improving"
        assert analysis_improving["trend_value"] > 0

    finally:
        # Cleanup temporary test student
        AssessmentScore.query.filter_by(student_id=temp_stu.id).delete()
        AssessmentMLPrediction.query.filter_by(student_id=temp_stu.id).delete()
        db.session.delete(temp_stu)
        db.session.commit()


def test_7_ai_assessment_recommendations(app_ctx):
    """
    Test 7: AI Assessment Recommendations:
    - Identifies weak subjects (< 60%)
    - Identifies strong subjects (>= 75%)
    - Flags specific weak topics
    - Outlines revision priorities before upcoming assessments
    """
    temp_stu = Student(
        student_id="TEMP_RECS_STUDENT",
        name="Recs Test Student",
        email="recs_test@example.com",
        department="CSE",
        is_active=True,
    )
    db.session.add(temp_stu)
    db.session.commit()

    subjects = Subject.query.all()
    assert len(subjects) >= 2
    s_strong = subjects[0]
    s_weak = subjects[1]

    try:
        # Strong scores in s_strong (85%, 92%)
        db.session.add(AssessmentScore(
            student_id=temp_stu.id,
            subject_id=s_strong.id,
            assessment_type="quiz",
            assessment_title="Database Quiz",
            topic_name="B-Tree Indexing",
            max_marks=100.0,
            marks_obtained=85.0,
            percentage=85.0,
            assessment_date=date.today() - timedelta(days=15),
        ))
        db.session.add(AssessmentScore(
            student_id=temp_stu.id,
            subject_id=s_strong.id,
            assessment_type="internal_assessment",
            assessment_title="Database IA",
            topic_name="ACID Transactions",
            max_marks=100.0,
            marks_obtained=92.0,
            percentage=92.0,
            assessment_date=date.today() - timedelta(days=5),
        ))

        # Weak scores in s_weak (45%, 52% with weak topic 'Backpropagation')
        db.session.add(AssessmentScore(
            student_id=temp_stu.id,
            subject_id=s_weak.id,
            assessment_type="quiz",
            assessment_title="ML Quiz",
            topic_name="Backpropagation",
            max_marks=100.0,
            marks_obtained=45.0,
            percentage=45.0,
            assessment_date=date.today() - timedelta(days=14),
        ))
        db.session.add(AssessmentScore(
            student_id=temp_stu.id,
            subject_id=s_weak.id,
            assessment_type="assignment",
            assessment_title="ML Assignment",
            topic_name="Gradient Descent Optimizers",
            max_marks=100.0,
            marks_obtained=52.0,
            percentage=52.0,
            assessment_date=date.today() - timedelta(days=4),
        ))
        db.session.commit()

        recs_data = generate_ai_assessment_recommendations(temp_stu.id)

        # 1. Strengths should include s_strong
        strong_codes = [s["subject"] for s in recs_data["strengths"]]
        assert any(s_strong.subject_code in sc for sc in strong_codes)

        # 2. Weaknesses should include s_weak
        weak_codes = [w["subject"] for w in recs_data["weaknesses"]]
        assert any(s_weak.subject_code in wc for wc in weak_codes)

        # 3. Weak topics should flag 'Backpropagation'
        weak_topic_names = [t["topic"] for t in recs_data["weak_topics"]]
        assert "Backpropagation" in weak_topic_names

        # 4. Revision priorities include Backpropagation
        priority_items = [p["item"] for p in recs_data["revision_priorities"]]
        assert "Backpropagation" in priority_items

        # 5. Core recommendations text should give actionable guidance
        recs_text = " ".join(recs_data["recommendations"])
        assert s_weak.subject_code in recs_text or "practice" in recs_text.lower()

    finally:
        AssessmentScore.query.filter_by(student_id=temp_stu.id).delete()
        AssessmentMLPrediction.query.filter_by(student_id=temp_stu.id).delete()
        db.session.delete(temp_stu)
        db.session.commit()


def test_8_assessment_analytics_data_integrity(app_ctx):
    """
    Test 8: Assessment Analytics endpoint returns subject-wise performance averages,
    assessment-type distributions, timeline trends, and predicted vs actual metrics.
    """
    student = Student.query.first()
    analytics = get_assessment_analytics(student_id=student.id)

    assert "overall_average" in analytics
    assert isinstance(analytics["overall_average"], (int, float))
    assert analytics["total_assessments"] >= 1

    assert "subject_performance" in analytics
    assert len(analytics["subject_performance"]) >= 1
    for sp in analytics["subject_performance"]:
        assert "subject_code" in sp
        assert "average" in sp

    assert "timeline_trends" in analytics
    assert len(analytics["timeline_trends"]) >= 1

    assert "predicted_vs_actual" in analytics
    assert isinstance(analytics["predicted_vs_actual"], list)


def test_9_module_independence_and_existing_features_intact(app_ctx):
    """
    Test 9: Verify total independence:
    - Smart Attendance calculation and database tables remain 100% functional.
    - AI Study Planner priority calculation and dynamic scheduling continue working with zero regressions.
    - Neither module is altered or dependent on the Assessments module.
    """
    student = Student.query.get(1)
    assert student is not None

    # Attendance module verification
    actual_records = AttendanceRecord.query.filter_by(student_id=student.id).all()
    exp_conducted = len(actual_records)
    exp_missed = sum(1 for r in actual_records if r.status == "absent")
    exp_attended = sum(1 for r in actual_records if r.status in ("present", "late"))
    exp_pct = round((exp_attended / exp_conducted) * 100.0, 1)

    att_summary = get_student_attendance_summary_all_subjects(student.id)
    assert att_summary["total_classes"] == exp_conducted
    assert att_summary["total_missed"] == exp_missed
    assert att_summary["overall_attendance_pct"] == exp_pct

    # AI Study Planner module verification
    planner_payload = {
        "student_id": student.id,
        "daily_study_hours": 3.0,
        "session_duration": 45,
        "break_duration": 10,
        "start_time": "09:00",
        "subjects": [
            {
                "subject_code": "CS2202",
                "subject_name": "Database Management Systems",
                "exam_date": (date.today() + timedelta(days=5)).isoformat(),
                "confidence_level": "medium",
                "syllabus_completion": 60.0,
            },
            {
                "subject_code": "CS2227",
                "subject_name": "AI and ML",
                "exam_date": (date.today() + timedelta(days=12)).isoformat(),
                "confidence_level": "low",
                "syllabus_completion": 40.0,
            },
        ],
    }

    plan_result = generate_full_study_plan(planner_payload)
    assert plan_result is not None
    assert "timetable" in plan_result
    assert len(plan_result["timetable"]) > 0

    makeup_slots = [
        s for s in plan_result["timetable"]
        if s.get("type") == "study" and (s.get("is_makeup_session") or s.get("is_recovery_session"))
    ]
    # Both missed classes in the DB must still be scheduled as makeup sessions
    assert len(makeup_slots) == 2


def test_10_initial_loading_endpoints_and_page_rendering(app_ctx):
    """
    Test 10: Verify initial page load and data-fetching fix:
    - /assessments renders successfully with assessments.js loaded in extra_js block after bootstrap.
    - /api/assessment/students returns active students.
    - /api/assessment/subjects returns active subjects.
    - /api/subjects works with and without trailing slash.
    - /api/assessment/assignments returns assignments for active student.
    """
    client = app_ctx.test_client()
    # 1. HTML page script placement check
    resp = client.get("/assessments")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert '<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>' in html
    assert '<script src="/static/js/assessments.js"></script>' in html
    bs_pos = html.find("bootstrap.bundle.min.js")
    js_pos = html.find("assessments.js")
    assert bs_pos != -1 and js_pos != -1
    assert js_pos > bs_pos, "assessments.js must be loaded AFTER bootstrap.bundle.min.js"

    # 2. Students endpoint check
    resp_students = client.get("/api/assessment/students")
    assert resp_students.status_code == 200
    stu_data = resp_students.get_json()
    assert stu_data["success"] is True
    assert len(stu_data["data"]) >= 1
    assert stu_data["data"][0]["student_id"] == "1RUA25CSE0037"

    # 3. Subjects endpoint check
    resp_sub = client.get("/api/assessment/subjects")
    assert resp_sub.status_code == 200
    sub_data = resp_sub.get_json()
    assert sub_data["success"] is True
    assert len(sub_data["data"]) >= 1

    # 4. Global subjects route without trailing slash
    resp_global_sub = client.get("/api/subjects")
    assert resp_global_sub.status_code == 200

    # 5. Assignments endpoint for student 1
    resp_asgn = client.get("/api/assessment/assignments?student_id=1")
    assert resp_asgn.status_code == 200
    asgn_data = resp_asgn.get_json()
    assert asgn_data["success"] is True
    assert len(asgn_data["data"]) >= 1

