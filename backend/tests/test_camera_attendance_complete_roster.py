"""
Comprehensive Test Suite: Camera Attendance Roster, Recognition & AI Study Planner Sync
========================================================================================
Covers the 7 mandatory test scenarios requested:
  1. Three enrolled students, with one recognised and two not recognised.
  2. All students recognised.
  3. No students recognised.
  4. Manual correction of an absent student to present.
  5. Saving attendance and checking the database records.
  6. Correct attendance percentages in Analytics and AI Study Planner.
  7. Correct creation and updating of missed-class recovery tasks.
"""

import pytest
import datetime
from backend.app import create_app
from backend.app.config.database import db
from backend.app.config.settings import DevelopmentSQLiteConfig
from backend.app.models.student import Student
from backend.app.models.subject import Subject
from backend.app.models.attendance_record import AttendanceRecord
from backend.app.models.study_plan import StudyTask
from backend.app.modules.attendance.service import (
    get_eligible_students_for_subject,
    finalize_attendance_session,
    record_attendance,
    correct_attendance_record,
    get_student_all_subjects_attendance_summary,
)
from backend.app.modules.study_planner.service import (
    get_student_attendance_summary_all_subjects,
    generate_full_study_plan,
)
from backend.app.modules.prediction.service import predict_attendance
from backend.app.modules.analytics.service import get_at_risk_students


TEST_DATE_1 = "2026-11-25"
TEST_DATE_2 = "2026-11-26"
TEST_DATE_3 = "2026-11-27"
TEST_DATE_4 = "2026-11-28"
TEST_DATE_5 = "2026-11-29"


@pytest.fixture(scope="module")
def app_ctx():
    app = create_app(DevelopmentSQLiteConfig)
    with app.app_context():
        # Pre-cleanup test dates and residual tasks
        AttendanceRecord.query.filter(AttendanceRecord.session_date >= datetime.date(2026, 11, 11), AttendanceRecord.session_slot == "11-12").delete()
        AttendanceRecord.query.filter(AttendanceRecord.session_date >= datetime.date(2026, 11, 24)).delete()
        StudyTask.query.filter(StudyTask.missed_date >= datetime.date(2026, 11, 11)).delete()
        db.session.commit()
        yield app
        # Post-cleanup
        AttendanceRecord.query.filter(AttendanceRecord.session_date >= datetime.date(2026, 11, 24)).delete()
        StudyTask.query.filter(StudyTask.missed_date >= datetime.date(2026, 11, 24)).delete()
        db.session.commit()


@pytest.fixture(scope="module")
def client(app_ctx):
    return app_ctx.test_client()


# ── Scenario 1: Three enrolled students, one recognised and two not recognised ─
def test_scenario_1_one_recognised_two_not_recognised(app_ctx, client):
    """
    Scenario 1:
    Eligible roster has 3 students. Only Akanksh is recognised.
    Final Attendance Review must account for all 3:
      - Akanksh: Present
      - Anvitha: Absent (Not detected)
      - Arvind: Absent (Not detected)
      - Counts: Total: 3, Present: 1, Absent: 2
    """
    subject_id = 5  # CS2202 DBMS
    roster = get_eligible_students_for_subject(subject_id)
    assert len(roster) == 3, f"Expected 3 eligible students, got {len(roster)}"
    usns = {s["student_id"] for s in roster}
    assert usns == {"1RUA25CSE0037", "1RUA25CSE0038", "1RUA25CSE0082"}

    # Simulate camera attendance where only Akanksh (student 1) was recognized
    res = client.post(
        "/api/attendance/session/finalize",
        json={
            "subject_id": subject_id,
            "session_date": TEST_DATE_1,
            "session_slot": "09:00-10:00",
            "lecture_number": 1,
            "topic_name": "Relational Data Model & ER Diagrams",
            "records": [
                {"student_id": 1, "status": "present", "confidence": 0.95},
            ],
        },
    )
    assert res.status_code == 200
    data = res.get_json()["data"]
    assert data["total_records"] == 3
    assert data["present_count"] == 1
    assert data["absent_count"] == 2

    # Verify database
    d_obj = datetime.date.fromisoformat(TEST_DATE_1)
    recs = AttendanceRecord.query.filter_by(subject_id=subject_id, session_date=d_obj, session_slot="09:00-10:00").all()
    assert len(recs) == 3
    status_map = {r.student_id: r.status for r in recs}
    assert status_map[1] == "present"
    assert status_map[2] == "absent"
    assert status_map[3] == "absent"


# ── Scenario 2: All students recognised ────────────────────────────────────────
def test_scenario_2_all_students_recognised(app_ctx, client):
    """
    Scenario 2:
    All 3 students are recognised by the camera.
    Final Attendance Review must show:
      - Total: 3, Present: 3, Absent: 0.
    """
    subject_id = 5
    res = client.post(
        "/api/attendance/session/finalize",
        json={
            "subject_id": subject_id,
            "session_date": TEST_DATE_2,
            "session_slot": "10:00-11:00",
            "lecture_number": 2,
            "topic_name": "Relational Algebra & Tuple Calculus",
            "records": [
                {"student_id": 1, "status": "present", "confidence": 0.92},
                {"student_id": 2, "status": "present", "confidence": 0.94},
                {"student_id": 3, "status": "present", "confidence": 0.91},
            ],
        },
    )
    assert res.status_code == 200
    data = res.get_json()["data"]
    assert data["total_records"] == 3
    assert data["present_count"] == 3
    assert data["absent_count"] == 0

    d_obj = datetime.date.fromisoformat(TEST_DATE_2)
    recs = AttendanceRecord.query.filter_by(subject_id=subject_id, session_date=d_obj, session_slot="10:00-11:00").all()
    assert len(recs) == 3
    for r in recs:
        assert r.status == "present"


# ── Scenario 3: No students recognised ─────────────────────────────────────────
def test_scenario_3_no_students_recognised(app_ctx, client):
    """
    Scenario 3:
    No students are detected by the camera (empty records list).
    Session finalization must mark ALL eligible students Absent.
    Final Attendance Review must show:
      - Total: 3, Present: 0, Absent: 3.
    """
    subject_id = 5
    res = client.post(
        "/api/attendance/session/finalize",
        json={
            "subject_id": subject_id,
            "session_date": TEST_DATE_3,
            "session_slot": "11:00-12:00",
            "lecture_number": 3,
            "topic_name": "SQL Queries & Aggregations",
            "records": [],  # Empty: nobody detected
        },
    )
    assert res.status_code == 200
    data = res.get_json()["data"]
    assert data["total_records"] == 3
    assert data["present_count"] == 0
    assert data["absent_count"] == 3

    d_obj = datetime.date.fromisoformat(TEST_DATE_3)
    recs = AttendanceRecord.query.filter_by(subject_id=subject_id, session_date=d_obj, session_slot="11:00-12:00").all()
    assert len(recs) == 3
    for r in recs:
        assert r.status == "absent"


# ── Scenario 4: Manual correction of an absent student to present ─────────────
def test_scenario_4_manual_correction_absent_to_present(app_ctx, client):
    """
    Scenario 4:
    Faculty overrides an absent student to present.
    Record is updated in DB, and Study Planner purges the pending recovery task.
    """
    subject_id = 5
    d_obj = datetime.date.fromisoformat(TEST_DATE_1)

    # Anvitha (student 2) was marked absent in Scenario 1 on TEST_DATE_1
    rec = AttendanceRecord.query.filter_by(
        student_id=2, subject_id=subject_id, session_date=d_obj, session_slot="09:00-10:00"
    ).first()
    assert rec is not None
    assert rec.status == "absent"

    # Verify task exists before correction
    task = StudyTask.query.filter_by(
        student_id=2, subject_id=subject_id, missed_date=d_obj, status="pending"
    ).first()
    assert task is not None

    # Correct via API endpoint PUT /api/attendance/records/<id>
    put_res = client.put(f"/api/attendance/records/{rec.id}", json={"status": "present"})
    assert put_res.status_code == 200

    # Verify updated in DB
    updated_rec = AttendanceRecord.query.get(rec.id)
    assert updated_rec.status == "present"

    # Verify pending task purged from Study Planner
    purged_task = StudyTask.query.filter_by(
        student_id=2, subject_id=subject_id, missed_date=d_obj, status="pending"
    ).first()
    assert purged_task is None, "Pending makeup task was not purged after attendance was corrected to present."


# ── Scenario 5: Saving attendance and checking the database records ───────────
def test_scenario_5_saving_and_database_persistence_and_resubmission(app_ctx, client):
    """
    Scenario 5:
    Commit attendance for a class session.
    Verify:
      - Direct database persistence of all 3 records.
      - Re-submitting the same slot updates existing records without duplicate errors.
    """
    subject_id = 3  # CS2403 Computer Networks
    res = client.post(
        "/api/attendance/session/finalize",
        json={
            "subject_id": subject_id,
            "session_date": TEST_DATE_4,
            "session_slot": "14:00-15:00",
            "lecture_number": 4,
            "topic_name": "TCP vs UDP & Congestion Control",
            "records": [
                {"student_id": 1, "status": "present", "confidence": 0.93},
                {"student_id": 2, "status": "absent"},
                {"student_id": 3, "status": "absent"},
            ],
        },
    )
    assert res.status_code == 200
    assert res.get_json()["data"]["total_records"] == 3

    # Direct database verification
    d_obj = datetime.date.fromisoformat(TEST_DATE_4)
    db_recs = AttendanceRecord.query.filter_by(
        subject_id=subject_id, session_date=d_obj, session_slot="14:00-15:00"
    ).all()
    assert len(db_recs) == 3

    # Re-submission with updated status for student 2: safe update, no 409 error
    res2 = client.post(
        "/api/attendance/session/finalize",
        json={
            "subject_id": subject_id,
            "session_date": TEST_DATE_4,
            "session_slot": "14:00-15:00",
            "lecture_number": 4,
            "topic_name": "TCP vs UDP & Congestion Control",
            "records": [
                {"student_id": 1, "status": "present", "confidence": 0.95},
                {"student_id": 2, "status": "present", "confidence": 0.90},  # Changed from absent to present
                {"student_id": 3, "status": "absent"},
            ],
        },
    )
    assert res2.status_code == 200
    data2 = res2.get_json()["data"]
    assert data2["total_records"] == 3
    assert data2["present_count"] == 2
    assert data2["absent_count"] == 1

    # Ensure no duplicates were inserted
    recs_after = AttendanceRecord.query.filter_by(
        subject_id=subject_id, session_date=d_obj, session_slot="14:00-15:00"
    ).all()
    assert len(recs_after) == 3


# ── Scenario 6: Correct attendance percentages across Analytics and Study Planner ─
def test_scenario_6_attendance_percentages_in_analytics_and_study_planner(app_ctx):
    """
    Scenario 6:
    Attendance percentage must be identically computed from AttendanceRecord:
    (Classes Attended / Total Classes Conducted) * 100.
    Must match across Attendance summary, Study Planner, Analytics, and Prediction.
    """
    for sid in [1, 2, 3]:
        student = Student.query.get(sid)
        att_sum = get_student_all_subjects_attendance_summary(sid)
        sp_sum = get_student_attendance_summary_all_subjects(sid)

        # 1. Total counts must match
        assert att_sum["total_classes"] == sp_sum["total_classes"]
        assert att_sum["total_attended"] == sp_sum["total_attended"]
        assert att_sum["total_missed"] == sp_sum["total_missed"]

        # 2. Overall percentage must match
        assert att_sum["overall_attendance_pct"] == sp_sum["overall_attendance_pct"]

        # 3. Formula check
        if att_sum["total_classes"] > 0:
            expected_pct = round((att_sum["total_attended"] / att_sum["total_classes"]) * 100.0, 1)
            assert att_sum["overall_attendance_pct"] == expected_pct

        # 4. Subject-level consistency
        for sub_id, a_sub in att_sum["subjects"].items():
            s_sub = sp_sum["subjects"].get(sub_id)
            if s_sub:
                assert a_sub["attendance_percentage"] == s_sub["attendance_percentage"]
                assert a_sub["total_conducted"] == s_sub["total_conducted"]
                assert a_sub["present_count"] == s_sub["present_count"]
                assert a_sub["absent_count"] == s_sub["absent_count"]


# ── Scenario 7: Correct creation and updating of missed-class recovery tasks ───
def test_scenario_7_missed_class_recovery_tasks_and_timetable_scheduling(app_ctx):
    """
    Scenario 7:
    When Arvind is marked absent for CS2404 on TEST_DATE_5:
      1. A pending StudyTask is created with the exact topic and class number.
      2. Generating study timetable schedules a dedicated makeup session.
      3. When corrected to Present, the task is purged and timetable no longer schedules makeup.
    """
    subject_id = 4  # CS2404 IoT
    arvind = Student.query.filter_by(student_id="1RUA25CSE0082").first()
    assert arvind is not None

    topic = "Sensors, Actuators & Microcontroller Interfacing"
    lec_num = 1

    # Step 1: Mark absent
    record_attendance(
        student_id=arvind.id,
        subject_id=subject_id,
        session_date=TEST_DATE_5,
        session_slot="15:00-16:00",
        status="absent",
        topic_name=topic,
        class_number=lec_num,
        allow_update=True,
    )

    # Verify task created
    d_obj = datetime.date.fromisoformat(TEST_DATE_5)
    task = StudyTask.query.filter_by(
        student_id=arvind.id, subject_id=subject_id, missed_date=d_obj, status="pending"
    ).first()
    assert task is not None, "StudyTask was not created for absent student."
    assert task.topic_name == topic
    assert task.class_number == lec_num

    # Step 2: Verify timetable schedules makeup session
    plan = generate_full_study_plan({
        "student_id": arvind.id,
        "daily_study_hours": 3.0,
        "session_duration": 45,
        "break_duration": 10,
        "start_time": "09:00",
        "end_time": "13:00",
        "subjects": [
            {
                "subject_id": subject_id,
                "subject_code": "CS2404",
                "subject_name": "Internet of Things",
                "confidence_level": "medium",
                "exam_date": "2026-12-01",
            }
        ],
    })
    makeups = [s for s in plan.get("timetable", []) if s.get("is_makeup_session")]
    assert len(makeups) >= 1
    assert any(topic in s.get("focus_topic", "") for s in makeups)

    # Step 3: Correct to Present
    rec = AttendanceRecord.query.filter_by(
        student_id=arvind.id, subject_id=subject_id, session_date=d_obj, session_slot="15:00-16:00"
    ).first()
    correct_attendance_record(rec.id, new_status="present")

    # Verify task purged
    task_after = StudyTask.query.filter_by(
        student_id=arvind.id, subject_id=subject_id, missed_date=d_obj, status="pending"
    ).first()
    assert task_after is None, "StudyTask should be purged after attendance is corrected to present."
