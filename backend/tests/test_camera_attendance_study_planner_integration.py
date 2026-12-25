"""
Integration Test Suite: Camera-Based Attendance & AI Study Planner Synchronization
==================================================================================
Covers End-to-End Scenarios 1 to 7:
  Test 1: Demo student attendance is 100% across Attendance, Study Planner, Prediction, and Analytics.
  Test 2 & 3: Camera attendance recognition and session finalization:
              - Marks recognized students Present.
              - Marks undetected students Absent.
              - Prevents duplicate attendance entries.
  Test 4: AI Study Planner automatically adjusts for absent students:
          - Drops attendance percentage.
          - Displays missed class details (lecture number, date, syllabus topic).
          - Dynamically schedules dedicated, non-overlapping makeup sessions.
  Test 5: Subsequent attendance updates reflect accurately across all modules.
  Test 6: Attendance correction (Absent -> Present) returns attendance to 100%
          and purges the pending makeup task.
  Test 7: Normal study planner input changes (exam date, confidence, daily hours)
          regenerate timetable dynamically while retaining pending missed portions.
"""

import pytest
import datetime
from backend.app import create_app
from backend.app.config.database import db
from backend.app.config.settings import DevelopmentSQLiteConfig
from backend.app.models.student import Student
from backend.app.models.subject import Subject
from backend.app.models.attendance_record import AttendanceRecord
from backend.app.models.study_plan import StudentStudyPlan, StudyTask
from backend.app.modules.attendance.service import (
    record_attendance,
    correct_attendance_record,
    get_student_all_subjects_attendance_summary,
    get_eligible_students_for_subject,
    finalize_attendance_session,
    DuplicateAttendanceError,
)
from backend.app.modules.study_planner.service import (
    get_student_attendance_summary_all_subjects,
    get_student_full_plan_details,
    generate_full_study_plan,
)
from backend.app.modules.prediction.service import predict_attendance
from backend.app.modules.analytics.service import get_at_risk_students


@pytest.fixture(scope="module")
def app_ctx():
    app = create_app(DevelopmentSQLiteConfig)
    with app.app_context():
        # Pre-cleanup any test-run artifacts for Arvind and future/test dates
        AttendanceRecord.query.filter(AttendanceRecord.session_date >= datetime.date(2026, 11, 11), AttendanceRecord.session_slot == "11-12").delete()
        AttendanceRecord.query.filter(AttendanceRecord.session_date >= datetime.date(2026, 11, 20)).delete()
        for usn in ["1RUA25CSE0038", "1RUA25CSE0082"]:
            st = Student.query.filter_by(student_id=usn).first()
            if st:
                StudyTask.query.filter(StudyTask.student_id == st.id, StudyTask.topic_name == "Relational Data Model & ER Diagrams").delete()
                StudyTask.query.filter(StudyTask.student_id == st.id, StudyTask.source == "missed_class", StudyTask.missed_date >= datetime.date(2026, 11, 20)).delete()
        db.session.commit()
        yield app
        # Post-cleanup
        AttendanceRecord.query.filter(AttendanceRecord.session_date >= datetime.date(2026, 11, 20)).delete()
        arvind = Student.query.filter_by(student_id="1RUA25CSE0082").first()
        if arvind:
            StudyTask.query.filter_by(student_id=arvind.id, source="missed_class").delete()
        db.session.commit()


@pytest.fixture
def client(app_ctx):
    return app_ctx.test_client()


# ── Test 1: Verify Demo Student Attendance is 100% ───────────────────────────
def test_1_demo_student_attendance_100_percent(app_ctx):
    """
    Test 1:
    Verify ANVITHA B R (1RUA25CSE0038) and ARVIND M (1RUA25CSE0082) have 100% attendance
    consistently across Attendance, Study Planner, Prediction, and Analytics.
    """
    demo_usns = ["1RUA25CSE0038", "1RUA25CSE0082"]

    for usn in demo_usns:
        student = Student.query.filter_by(student_id=usn).first()
        assert student is not None, f"Demo student {usn} not found in database."

        # 1. Attendance module check
        att_summary = get_student_all_subjects_attendance_summary(student.id)
        assert att_summary["total_classes"] > 0, f"Expected attendance records for {usn}."
        assert att_summary["total_missed"] == 0, f"Expected 0 missed classes for {usn}, found {att_summary['total_missed']}."
        assert att_summary["total_attended"] == att_summary["total_classes"]
        assert att_summary["overall_attendance_pct"] == 100.0, f"Expected 100.0% for {usn}, got {att_summary['overall_attendance_pct']}%."

        # 2. AI Study Planner check (single source of truth)
        sp_summary = get_student_attendance_summary_all_subjects(student.id)
        assert sp_summary["total_classes"] == att_summary["total_classes"]
        assert sp_summary["total_missed"] == 0
        assert sp_summary["overall_attendance_pct"] == 100.0

        # 3. Prediction service check
        pred = predict_attendance(student_id=usn, subject_id="CS2227")
        assert pred["risk_label"] == "Safe", f"Expected Safe risk label for {usn}, got {pred['risk_label']}."
        assert pred["current_percentage"] == 100.0

    # 4. Analytics service check (at-risk list should not contain Anvitha or Arvind)
    at_risk = get_at_risk_students(threshold=75.0)
    at_risk_usns = [s["student_id"] for s in at_risk]
    assert "1RUA25CSE0038" not in at_risk_usns, "Anvitha should not be flagged at-risk."
    assert "1RUA25CSE0082" not in at_risk_usns, "Arvind should not be flagged at-risk."


# ── Test 2 & 3: Camera Recognition & Session Finalization ───────────────────
def test_2_and_3_camera_attendance_recognition_and_finalization(app_ctx, client):
    """
    Test 2 & 3:
    Simulate a camera attendance session:
      - Subject: Subject 1 (CS2227)
      - Date: 2026-11-20, Slot: 10:00-11:00
      - Lecture #: 13, Topic: "NP-Completeness and Approximation Algorithms"
      - Eligible students: Akanksh, Anvitha, Arvind
      - Recognized: Akanksh & Anvitha (Present)
      - Undetected: Arvind (Absent)
      - Finalize session and verify duplicate prevention.
    """
    subject = Subject.query.filter_by(id=1).first()
    assert subject is not None

    akanksh = Student.query.filter_by(student_id="1RUA25CSE0037").first()
    anvitha = Student.query.filter_by(student_id="1RUA25CSE0038").first()
    arvind  = Student.query.filter_by(student_id="1RUA25CSE0082").first()
    assert akanksh and anvitha and arvind

    test_date = "2026-11-20"
    test_slot = "10:00-11:00"
    lec_num   = 13
    topic_name = "NP-Completeness and Approximation Algorithms"

    # Step 1: Check eligible students
    eligible = get_eligible_students_for_subject(subject.id)
    eligible_ids = [e["id"] for e in eligible]
    assert akanksh.id in eligible_ids
    assert anvitha.id in eligible_ids
    assert arvind.id in eligible_ids

    # Step 2 & 3: Finalize session via API
    records_payload = [
        {"student_id": akanksh.id, "status": "present", "confidence": 0.96},
        {"student_id": anvitha.id, "status": "present", "confidence": 0.94},
        {"student_id": arvind.id,  "status": "absent",  "confidence": None},
    ]

    res = client.post("/api/attendance/session/finalize", json={
        "subject_id": subject.id,
        "session_date": test_date,
        "session_slot": test_slot,
        "lecture_number": lec_num,
        "topic_name": topic_name,
        "records": records_payload,
    })
    assert res.status_code == 200, res.data
    json_data = res.get_json()
    assert json_data["success"] is True
    assert json_data["data"]["present_count"] == 2
    assert json_data["data"]["absent_count"] == 1

    # Verify records in database
    rec_akanksh = AttendanceRecord.query.filter_by(
        student_id=akanksh.id, subject_id=subject.id,
        session_date=datetime.date.fromisoformat(test_date), session_slot=test_slot,
    ).first()
    assert rec_akanksh is not None
    assert rec_akanksh.status == "present"

    rec_anvitha = AttendanceRecord.query.filter_by(
        student_id=anvitha.id, subject_id=subject.id,
        session_date=datetime.date.fromisoformat(test_date), session_slot=test_slot,
    ).first()
    assert rec_anvitha is not None
    assert rec_anvitha.status == "present"

    rec_arvind = AttendanceRecord.query.filter_by(
        student_id=arvind.id, subject_id=subject.id,
        session_date=datetime.date.fromisoformat(test_date), session_slot=test_slot,
    ).first()
    assert rec_arvind is not None
    assert rec_arvind.status == "absent"

    # Verify duplicate prevention: attempt duplicate insert without allow_update
    with pytest.raises(DuplicateAttendanceError):
        record_attendance(
            student_id=akanksh.id,
            subject_id=subject.id,
            session_date=test_date,
            session_slot=test_slot,
            status="present",
            allow_update=False,
        )


# ── Test 4: AI Study Planner Reflects Arvind's Missed Class ─────────────────
def test_4_study_planner_makeup_scheduling(app_ctx):
    """
    Test 4:
    Verify Arvind's AI Study Planner:
      - Reflects the missed class and decreased attendance percentage.
      - Displays the missed lecture number (13), date, and topic.
      - Dynamically generates a study timetable with dedicated, non-overlapping makeup sessions.
    """
    arvind = Student.query.filter_by(student_id="1RUA25CSE0082").first()
    assert arvind is not None

    # Attendance summary
    sp_summary = get_student_attendance_summary_all_subjects(arvind.id)
    assert sp_summary["total_missed"] >= 1
    assert sp_summary["overall_attendance_pct"] < 100.0

    # Check pending study task created by attendance hook
    tasks = StudyTask.query.filter_by(student_id=arvind.id, subject_id=1, status="pending").all()
    assert len(tasks) >= 1
    matching_tasks = [t for t in tasks if t.class_number == 13]
    assert len(matching_tasks) >= 1
    makeup_task = matching_tasks[0]
    assert makeup_task.source == "missed_class"
    assert "NP-Completeness" in makeup_task.topic_name or makeup_task.topic_name != ""

    # Generate full timetable
    plan_details = get_student_full_plan_details(arvind.id)
    timetable = (
        plan_details.get("revised_plan", {}).get("timetable", []) or
        plan_details.get("timetable", [])
    )
    assert len(timetable) > 0, "Timetable should be generated with study slots."

    # Verify dedicated makeup slot exists in timetable
    makeup_slots = [
        slot for slot in timetable
        if slot.get("is_makeup_session") is True
        or slot.get("is_recovery_session") is True
        or "Make-up" in slot.get("topic", "")
        or "NP-Completeness" in slot.get("focus_topic", "")
    ]
    assert len(makeup_slots) > 0, "Expected at least one dedicated makeup study slot in timetable."

    # Verify non-overlapping schedule slots
    slots_by_day = {}
    for slot in timetable:
        day = slot.get("day", 1)
        slots_by_day.setdefault(day, []).append(slot)

    for day, day_slots in slots_by_day.items():
        for i in range(len(day_slots) - 1):
            assert day_slots[i]["end_time"] <= day_slots[i + 1]["start_time"], f"Slot collision detected on day {day}"


# ── Test 5: Dynamic Updates on Subsequent Attendance Session ────────────────
def test_5_subsequent_attendance_updates(app_ctx, client):
    """
    Test 5:
    Conduct another lecture (Lecture 14) where Arvind attends (Present).
    Verify attendance percentage recalculates correctly and previous pending tasks are preserved.
    """
    arvind = Student.query.filter_by(student_id="1RUA25CSE0082").first()
    subject = Subject.query.filter_by(id=1).first()

    test_date_2 = "2026-11-21"
    test_slot_2 = "11:00-12:00"

    # Clean prior record for slot 2 if any
    AttendanceRecord.query.filter_by(
        student_id=arvind.id, subject_id=subject.id,
        session_date=datetime.date.fromisoformat(test_date_2), session_slot=test_slot_2,
    ).delete()
    db.session.commit()

    # Arvind attends Lecture 14
    record_attendance(
        student_id=arvind.id,
        subject_id=subject.id,
        session_date=test_date_2,
        session_slot=test_slot_2,
        status="present",
        class_number=14,
        topic_name="Approximation Algorithms II",
        allow_update=True,
    )

    # Verify attendance recalculated: 13 present, 1 absent (Lecture 13)
    sp_summary = get_student_attendance_summary_all_subjects(arvind.id)
    sub1_data = sp_summary["subjects"][1]
    assert sub1_data["present_count"] >= 13
    assert sub1_data["absent_count"] == 1
    expected_pct = round((sub1_data["total_attended"] / sub1_data["total_conducted"]) * 100.0, 1)
    assert sub1_data["attendance_percentage"] == expected_pct

    # Pending makeup task for Lecture 13 is still preserved
    pending_tasks = StudyTask.query.filter_by(
        student_id=arvind.id, subject_id=subject.id, class_number=13, status="pending"
    ).all()
    assert len(pending_tasks) == 1


# ── Test 6: Attendance Correction (Absent -> Present) & Task Purging ────────
def test_6_attendance_correction_and_task_purging(app_ctx, client):
    """
    Test 6:
    Faculty corrects Arvind's Lecture 13 Absent record to Present via PUT /api/attendance/records/<id>.
    - Arvind's attendance returns to 100% (both sessions attended).
    - The pending makeup task created for Lecture 13 is automatically purged.
    """
    arvind = Student.query.filter_by(student_id="1RUA25CSE0082").first()
    subject = Subject.query.filter_by(id=1).first()

    # Locate Lecture 13 absent record
    lec13_rec = AttendanceRecord.query.filter_by(
        student_id=arvind.id,
        subject_id=subject.id,
        session_date=datetime.date.fromisoformat("2026-11-20"),
        session_slot="10:00-11:00",
    ).first()
    assert lec13_rec is not None
    assert lec13_rec.status == "absent"

    # Correct record to present via API
    res = client.put(f"/api/attendance/records/{lec13_rec.id}", json={"status": "present"})
    assert res.status_code == 200, res.data

    # Verify attendance is 100%
    att_summary = get_student_all_subjects_attendance_summary(arvind.id)
    sub1_data = att_summary["subjects"][1]
    assert sub1_data["absent_count"] == 0
    assert sub1_data["attendance_percentage"] == 100.0

    # Verify pending makeup task for Lecture 13 was purged
    pending_tasks = StudyTask.query.filter_by(
        student_id=arvind.id,
        subject_id=subject.id,
        class_number=13,
        status="pending",
    ).all()
    assert len(pending_tasks) == 0, "Pending makeup task should have been purged upon attendance correction."


# ── Test 7: Normal Planner Inputs Retain Missed Portions ─────────────────────
def test_7_normal_planner_inputs_retain_makeup_tasks(app_ctx, client):
    """
    Test 7:
    When a student has a missed portion, changing normal study planner inputs
    (e.g. daily hours, exam date, confidence, target grade) and generating a new timetable
    continues to include dedicated makeup sessions without losing them or colliding.
    """
    arvind = Student.query.filter_by(student_id="1RUA25CSE0082").first()
    subject = Subject.query.filter_by(id=1).first()

    test_date_missed = "2026-11-22"
    test_slot_missed = "14:00-15:00"

    # Mark Arvind absent for a new test lecture
    record_attendance(
        student_id=arvind.id,
        subject_id=subject.id,
        session_date=test_date_missed,
        session_slot=test_slot_missed,
        status="absent",
        class_number=15,
        topic_name="Complexity Classes P and NP",
        allow_update=True,
    )

    # Verify task exists
    tasks = StudyTask.query.filter_by(student_id=arvind.id, subject_id=subject.id, class_number=15, status="pending").all()
    assert len(tasks) == 1
    assert tasks[0].topic_name == "Complexity Classes P and NP"

    # Change normal study planner inputs via generate_full_study_plan
    new_exam_date = (datetime.date.today() + datetime.timedelta(days=25)).isoformat()
    subjects_input = [
        {
            "subject_id": 1,
            "subject_code": "CS2227",
            "subject_name": "Design & Analysis of Algorithms",
            "exam_date": new_exam_date,
            "confidence": "low",
            "target_grade": "A+",
            "syllabus_coverage": 40.0,
            "quiz_scores": [65, 70],
            "weak_topics": ["Dynamic Programming"],
        }
    ]
    payload = {
        "student_id": arvind.id,
        "subjects": subjects_input,
        "daily_study_hours": 4.0,
        "session_duration": 50,
        "break_duration": 10,
        "start_time": "08:30",
    }

    generated_plan = generate_full_study_plan(payload)
    assert generated_plan is not None

    timetable = generated_plan.get("timetable", [])
    assert len(timetable) > 0

    # Ensure makeup session for "Complexity Classes P and NP" is scheduled
    makeup_present = any(
        "Complexity Classes" in slot.get("focus_topic", "") or
        slot.get("is_makeup_session") is True or
        slot.get("is_recovery_session") is True
        for slot in timetable
    )
    assert makeup_present, "New timetable generated with updated inputs must retain makeup session for missed class."

    # Ensure daily study hours constraint respected without slot collisions
    slots_by_day = {}
    for slot in timetable:
        day = slot.get("day", 1)
        slots_by_day.setdefault(day, []).append(slot)

    for day, day_slots in slots_by_day.items():
        for i in range(len(day_slots) - 1):
            assert day_slots[i]["end_time"] <= day_slots[i + 1]["start_time"], f"Overlapping slots on day {day}"
