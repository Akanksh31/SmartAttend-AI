"""
Tests for Bug 1 and Bug 2 Fixes in SmartAttend AI Study Planner:
================================================================
Test 1: Attendance percentage calculation and consistency with missed-class count.
Test 2: Missed portions included in generated timetable as makeup sessions.
Test 3: Changing normal inputs dynamically generates new timetable while retaining pending missed topics.
Test 4: Completed makeup topics are never scheduled again, while pending topics remain included.
Test 5: Zero overlapping sessions and strict adherence to daily study hour limit.
"""

import pytest
from datetime import date, datetime, timedelta
from backend.app import create_app
from backend.app.config.database import db
from backend.app.config.settings import DevelopmentSQLiteConfig
from backend.app.models.student import Student
from backend.app.models.subject import Subject
from backend.app.models.attendance_record import AttendanceRecord
from backend.app.models.study_plan import StudentStudyPlan, StudyTask
from backend.app.modules.study_planner.service import (
    get_student_attendance_summary_all_subjects,
    get_student_full_plan_details,
    generate_full_study_plan,
    mark_study_task_status,
    sync_student_missed_classes_to_tasks,
)


@pytest.fixture(scope="module")
def app_ctx():
    app = create_app(DevelopmentSQLiteConfig)
    with app.app_context():
        yield app


def test_scenario_1_attendance_percentage_and_missed_count(app_ctx):
    """
    Test 1: Formula (Classes Attended / Total Classes Conducted) * 100.
    Verify attendance % is calculated from actual records (not hardcoded 100%).
    Verify missed class count matches database absent records.
    """
    # 1. Student 1 in DB has 13 conducted, 11 attended (present/late), 2 absent
    stu = Student.query.get(1)
    assert stu is not None, "Student 1 must exist in test database"

    actual_records = AttendanceRecord.query.filter_by(student_id=stu.id).all()
    expected_conducted = len(actual_records)
    expected_attended = sum(1 for r in actual_records if r.status in ("present", "late"))
    expected_missed = sum(1 for r in actual_records if r.status == "absent")
    expected_pct = round((expected_attended / expected_conducted) * 100.0, 1)

    att_summary = get_student_attendance_summary_all_subjects(stu.id)
    total_conducted = att_summary["total_classes"]
    total_attended = att_summary["total_attended"]
    total_missed = att_summary["total_missed"]
    overall_pct = att_summary["overall_attendance_pct"]

    assert total_conducted == expected_conducted
    assert total_attended == expected_attended
    assert total_missed == expected_missed
    assert overall_pct == expected_pct
    assert overall_pct != 100.0

    # Verify plan details endpoint returns the exact same consistent values
    plan_details = get_student_full_plan_details(stu.id)
    assert plan_details["attendance_percentage"] == expected_pct
    assert plan_details["missed_classes_count"] == expected_missed
    assert plan_details["total_classes"] == expected_conducted
    assert plan_details["total_attended"] == expected_attended

    # Verify student with no attendance records returns None (never hardcoded 100%)
    dummy_student = None
    try:
        dummy_student = Student.query.filter_by(student_id="DUMMY_NO_ATT").first()
        if not dummy_student:
            dummy_student = Student(
                student_id="DUMMY_NO_ATT",
                name="Dummy No Att Student",
                email="dummy_no_att@example.com",
                department="CSE",
                semester=5,
                is_active=True,
            )
            db.session.add(dummy_student)
            db.session.commit()

        dummy_summary = get_student_attendance_summary_all_subjects(dummy_student.id)
        assert dummy_summary["total_classes"] == 0
        assert dummy_summary["total_attended"] == 0
        assert dummy_summary["total_missed"] == 0
        assert dummy_summary["overall_attendance_pct"] is None
    finally:
        if dummy_student and dummy_student.id:
            db.session.delete(dummy_student)
            db.session.commit()


def test_scenario_2_missed_topics_scheduled_as_makeup(app_ctx):
    """
    Test 2: When generating schedule, pending missed portions appear as makeup sessions:
    - is_makeup_session: True
    - focus_topic matches missed portion
    - class_number is populated
    """
    stu = Student.query.get(1)
    sync_student_missed_classes_to_tasks(stu.id)

    payload = {
        "student_id": stu.id,
        "daily_study_hours": 3.0,
        "session_duration": 45,
        "break_duration": 10,
        "start_time": "09:00",
        "subjects": [
            {
                "subject_code": "CS2202",
                "subject_name": "Database Management Systems",
                "exam_date": "2026-11-20",
                "confidence_level": "medium",
                "syllabus_completion": 60.0,
            },
            {
                "subject_code": "CS2227",
                "subject_name": "Machine Learning",
                "exam_date": "2026-11-25",
                "confidence_level": "low",
                "syllabus_completion": 40.0,
            },
        ],
    }

    result = generate_full_study_plan(payload)
    timetable = result["timetable"]
    assert len(timetable) > 0

    makeup_slots = [
        s for s in timetable
        if s.get("type") == "study" and (s.get("is_makeup_session") or s.get("is_recovery_session"))
    ]
    assert len(makeup_slots) >= 2, f"Expected at least 2 makeup slots, got {len(makeup_slots)}"

    makeup_topics = {s["focus_topic"] for s in makeup_slots}
    assert "SQL Joins" in makeup_topics
    assert "Linear & Logistic Regression with Gradient Descent" in makeup_topics

    # Check class number and guidance
    sql_slot = next(s for s in makeup_slots if s["focus_topic"] == "SQL Joins")
    assert sql_slot["class_number"] == 4
    assert sql_slot["is_makeup_session"] is True
    assert "Makeup Session" in sql_slot["action_guidance"]


def test_scenario_3_dynamic_inputs_with_pending_missed_portions(app_ctx):
    """
    Test 3: Changing normal inputs (exam date, confidence, syllabus %, quiz score, weak topics, daily hours)
    dynamically produces an updated timetable while continuing to include pending missed portions.
    """
    stu = Student.query.get(1)

    # Payload A: 2 hours, urgent CS2202 exam tomorrow
    payload_a = {
        "student_id": stu.id,
        "daily_study_hours": 2.0,
        "session_duration": 45,
        "break_duration": 10,
        "start_time": "10:00",
        "subjects": [
            {
                "subject_code": "CS2202",
                "subject_name": "Database Management Systems",
                "exam_date": (date.today() + timedelta(days=1)).isoformat(),
                "confidence_level": "low",
                "syllabus_completion": 20.0,
                "quiz_score": 45.0,
                "weak_topics": "Transaction ACID",
            },
            {
                "subject_code": "CS2227",
                "subject_name": "Machine Learning",
                "exam_date": (date.today() + timedelta(days=20)).isoformat(),
                "confidence_level": "high",
                "syllabus_completion": 90.0,
                "quiz_score": 95.0,
                "weak_topics": "",
            },
        ],
    }

    result_a = generate_full_study_plan(payload_a)
    study_slots_a = [s for s in result_a["timetable"] if s.get("type") == "study"]
    # In 2 hours with 45m sessions, max study slots is 2
    assert len(study_slots_a) == 2
    assert result_a["summary"]["schedule_start"] == "10:00"

    # Both study slots should be allocated to pending makeup portions
    makeup_topics_a = {s["focus_topic"] for s in study_slots_a if s.get("is_makeup_session")}
    assert "SQL Joins" in makeup_topics_a
    assert "Linear & Logistic Regression with Gradient Descent" in makeup_topics_a

    # Payload B: 4 hours, swapped urgency (CS2227 exam tomorrow, CS2202 far away)
    payload_b = {
        "student_id": stu.id,
        "daily_study_hours": 4.0,
        "session_duration": 45,
        "break_duration": 15,
        "start_time": "08:00",
        "subjects": [
            {
                "subject_code": "CS2202",
                "subject_name": "Database Management Systems",
                "exam_date": (date.today() + timedelta(days=30)).isoformat(),
                "confidence_level": "high",
                "syllabus_completion": 95.0,
                "quiz_score": 90.0,
                "weak_topics": "None",
            },
            {
                "subject_code": "CS2227",
                "subject_name": "Machine Learning",
                "exam_date": (date.today() + timedelta(days=1)).isoformat(),
                "confidence_level": "low",
                "syllabus_completion": 15.0,
                "quiz_score": 35.0,
                "weak_topics": "Neural Networks",
            },
        ],
    }

    result_b = generate_full_study_plan(payload_b)
    study_slots_b = [s for s in result_b["timetable"] if s.get("type") == "study"]
    # In 4 hours with 45m sessions, 5 study sessions (5 * 45 = 225m <= 240m)
    assert len(study_slots_b) == 5
    assert result_b["summary"]["schedule_start"] == "08:00"

    # Verify ranked order: ML should be ranked higher due to exam tomorrow & low confidence
    assert result_b["ranked_subjects"][0]["subject_code"] == "CS2227"
    assert result_b["ranked_subjects"][0]["priority_level"] == "High"

    # Timetable must still contain the pending makeup portions
    makeup_b = [s for s in study_slots_b if s.get("is_makeup_session")]
    makeup_topics_b = {s["focus_topic"] for s in makeup_b}
    assert "Linear & Logistic Regression with Gradient Descent" in makeup_topics_b
    assert "SQL Joins" in makeup_topics_b


def test_scenario_4_completed_makeup_task_not_rescheduled(app_ctx):
    """
    Test 4: When a student marks a makeup topic completed:
    - The task status is saved as 'completed'.
    - Generating the timetable again will NOT schedule that completed topic as a makeup session.
    - Other pending missed topics remain scheduled as makeup sessions.
    - When reopened, it is included again.
    """
    stu = Student.query.get(1)
    task_sql = StudyTask.query.filter_by(student_id=stu.id, topic_name="SQL Joins").first()
    assert task_sql is not None

    try:
        # Mark SQL Joins completed
        mark_study_task_status(task_id=task_sql.id, student_id=stu.id, new_status="completed")
        assert task_sql.status == "completed"

        payload = {
            "student_id": stu.id,
            "daily_study_hours": 3.0,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
            "subjects": [
                {
                    "subject_code": "CS2202",
                    "subject_name": "Database Management Systems",
                    "exam_date": "2026-11-20",
                    "confidence_level": "medium",
                    "syllabus_completion": 60.0,
                    "weak_topics": "Indexing",
                },
                {
                    "subject_code": "CS2227",
                    "subject_name": "Machine Learning",
                    "exam_date": "2026-11-25",
                    "confidence_level": "low",
                    "syllabus_completion": 40.0,
                    "weak_topics": "Gradient Descent",
                },
            ],
        }

        result = generate_full_study_plan(payload)
        study_slots = [s for s in result["timetable"] if s.get("type") == "study"]

        # Only ML should have a makeup session
        makeup_slots = [s for s in study_slots if s.get("is_makeup_session")]
        assert len(makeup_slots) == 1
        assert makeup_slots[0]["focus_topic"] == "Linear & Logistic Regression with Gradient Descent"

        # SQL Joins must NOT be a makeup session
        assert not any(s.get("focus_topic") == "SQL Joins" and s.get("is_makeup_session") for s in study_slots)

    finally:
        # Reopen to preserve original state
        mark_study_task_status(task_id=task_sql.id, student_id=stu.id, new_status="pending")
        assert task_sql.status == "pending"


def test_scenario_5_zero_overlap_and_daily_hours_strictly_respected(app_ctx):
    """
    Test 5: Verify no sessions overlap in the timetable, every session begins
    after the previous one ends, and total study minutes does not exceed daily limit.
    """
    stu = Student.query.get(1)
    daily_hours = 2.5
    session_dur = 45
    break_dur = 15

    payload = {
        "student_id": stu.id,
        "daily_study_hours": daily_hours,
        "session_duration": session_dur,
        "break_duration": break_dur,
        "start_time": "09:00",
        "subjects": [
            {
                "subject_code": "CS2202",
                "subject_name": "Database Management Systems",
                "exam_date": "2026-11-20",
                "confidence_level": "low",
                "syllabus_completion": 50.0,
            },
            {
                "subject_code": "CS2227",
                "subject_name": "Machine Learning",
                "exam_date": "2026-11-22",
                "confidence_level": "low",
                "syllabus_completion": 40.0,
            },
        ],
    }

    result = generate_full_study_plan(payload)
    timetable = result["timetable"]
    max_study_mins = int(daily_hours * 60)

    total_study_mins = 0
    prev_end_minutes = None

    def time_to_mins(t_str):
        h, m = map(int, t_str.split(":"))
        return h * 60 + m

    for item in timetable:
        s_mins = time_to_mins(item["start_time"])
        e_mins = time_to_mins(item["end_time"])

        assert e_mins > s_mins, f"Session end {item['end_time']} must be after start {item['start_time']}"
        assert e_mins - s_mins == item["duration_minutes"]

        if prev_end_minutes is not None:
            # No overlap! Current session must start exactly at or after previous end
            assert s_mins >= prev_end_minutes, (
                f"Overlap detected: session starts at {item['start_time']} "
                f"before previous ended at {timetable[timetable.index(item)-1]['end_time']}"
            )

        prev_end_minutes = e_mins

        if item.get("type") == "study":
            total_study_mins += item["duration_minutes"]

    assert total_study_mins <= max_study_mins, (
        f"Total study minutes {total_study_mins} exceeded daily allowance {max_study_mins}"
    )
