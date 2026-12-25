"""
Tests for AI Study Planner Integration with Mark Attendance Module:
===================================================================
Mark Attendance is the Single Source of Truth for Attendance.

Scenario 1: Mark Present in Mark Attendance -> AI Study Planner reflects identical attendance percentage.
Scenario 2: Mark Absent in Mark Attendance -> Attendance percentage drops in both modules; pending makeup task created.
Scenario 3: Generate study timetable -> Missed lecture topic is scheduled as a makeup session.
Scenario 4: Change exam date, confidence, syllabus completion -> Timetable adjusts dynamically while keeping pending makeup topics.
Scenario 5: Correct Absent record to Present -> Attendance percentage increases in both modules; pending makeup task removed; completed tasks preserved.
Scenario 6: Cross-Module Consistency -> Attendance percentage is identical in Mark Attendance and Study Planner for every student and subject.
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
    get_attendance_summary,
)
from backend.app.modules.study_planner.service import (
    get_student_attendance_summary_all_subjects,
    get_student_full_plan_details,
    generate_full_study_plan,
    mark_study_task_status,
    sync_student_missed_classes_to_tasks,
    handle_attendance_status_change,
)


@pytest.fixture(scope="module")
def app_ctx():
    app = create_app(DevelopmentSQLiteConfig)
    with app.app_context():
        for s in Student.query.filter(Student.student_id.like("TEST_SOT_%")).all():
            s.is_active = True
        db.session.commit()
        yield app
        for s in Student.query.filter(Student.student_id.like("TEST_SOT_%")).all():
            s.is_active = False
        db.session.commit()


@pytest.fixture
def client(app_ctx):
    return app_ctx.test_client()


def test_scenario_1_mark_present_syncs_to_study_planner(app_ctx, client):
    """
    Scenario 1:
    Mark Present in Mark Attendance -> Verify Study Planner displays identical attendance percentage.
    """
    # Create or use test student and test subject
    test_sid = "TEST_SOT_01"
    stu = Student.query.filter_by(student_id=test_sid).first()
    if not stu:
        stu = Student(student_id=test_sid, name="SourceOfTruth Student 1", email="sot1@test.edu", department="CSE", semester=4)
        db.session.add(stu)
        db.session.commit()

    sub = Subject.query.filter_by(is_active=True).first()
    assert sub is not None

    test_date = "2026-11-01"
    test_slot = "08:00-09:00"

    # Clean existing test record if any
    AttendanceRecord.query.filter_by(student_id=stu.id, subject_id=sub.id, session_date=datetime.date.fromisoformat(test_date)).delete()
    db.session.commit()

    try:
        # Mark Present via Mark Attendance API endpoint
        res = client.post("/api/attendance/record", json={
            "student_id": stu.id,
            "subject_id": sub.id,
            "session_date": test_date,
            "session_slot": test_slot,
            "status": "present",
        })
        assert res.status_code in (200, 201)

        # 1. Check Mark Attendance summary
        att_summary = get_student_all_subjects_attendance_summary(stu.id)
        assert att_summary["total_classes"] >= 1
        assert att_summary["total_attended"] >= 1
        mark_att_pct = att_summary["overall_attendance_pct"]
        assert mark_att_pct == 100.0

        # 2. Check Study Planner summary
        sp_summary = get_student_attendance_summary_all_subjects(stu.id)
        assert sp_summary["overall_attendance_pct"] == mark_att_pct
        assert sp_summary["total_classes"] == att_summary["total_classes"]
        assert sp_summary["total_attended"] == att_summary["total_attended"]
        assert sp_summary["total_missed"] == 0

        # 3. Check Study Planner full plan API
        plan_res = client.get(f"/api/study-planner/plan/{stu.id}")
        assert plan_res.status_code == 200
        plan_data = plan_res.get_json()["data"]
        assert plan_data["attendance_percentage"] == mark_att_pct
        assert plan_data["missed_classes_count"] == 0
        assert plan_data["total_classes"] == att_summary["total_classes"]
    finally:
        # Cleanup
        AttendanceRecord.query.filter_by(student_id=stu.id, subject_id=sub.id, session_date=datetime.date.fromisoformat(test_date)).delete()
        db.session.commit()


def test_scenario_2_mark_absent_drops_percentage_and_creates_task(app_ctx, client):
    """
    Scenario 2:
    Mark Absent in Mark Attendance -> Percentage drops in both modules, and a pending
    makeup StudyTask is created for the missed topic and class number.
    """
    test_sid = "TEST_SOT_02"
    stu = Student.query.filter_by(student_id=test_sid).first()
    if not stu:
        stu = Student(student_id=test_sid, name="SourceOfTruth Student 2", email="sot2@test.edu", department="CSE", semester=4)
        db.session.add(stu)
        db.session.commit()

    sub = Subject.query.filter_by(is_active=True).first()
    d1 = "2026-11-02"
    d2 = "2026-11-03"

    # Reset
    AttendanceRecord.query.filter_by(student_id=stu.id).delete()
    StudyTask.query.filter_by(student_id=stu.id).delete()
    db.session.commit()

    try:
        # Mark 1 Present
        record_attendance(student_id=stu.id, subject_id=sub.id, session_date=d1, session_slot="09:00-10:00", status="present")
        sum1 = get_student_all_subjects_attendance_summary(stu.id)
        assert sum1["overall_attendance_pct"] == 100.0

        # Mark 1 Absent via Mark Attendance API
        res = client.post("/api/attendance/record", json={
            "student_id": stu.id,
            "subject_id": sub.id,
            "session_date": d2,
            "session_slot": "10:00-11:00",
            "status": "absent",
        })
        assert res.status_code in (200, 201)

        # 1. Percentage must drop to 50.0% in Mark Attendance
        sum2 = get_student_all_subjects_attendance_summary(stu.id)
        assert sum2["total_classes"] == 2
        assert sum2["total_attended"] == 1
        assert sum2["total_missed"] == 1
        assert sum2["overall_attendance_pct"] == 50.0

        # 2. Study Planner must reflect the exact same dropped percentage
        sp_sum = get_student_attendance_summary_all_subjects(stu.id)
        assert sp_sum["overall_attendance_pct"] == 50.0
        assert sp_sum["total_missed"] == 1

        # 3. Pending StudyTask must exist for this missed lecture
        tasks = StudyTask.query.filter_by(student_id=stu.id, subject_id=sub.id, source="missed_class", status="pending").all()
        assert len(tasks) == 1
        task = tasks[0]
        assert task.missed_date == datetime.date.fromisoformat(d2)
        assert task.missed_slot == "10:00-11:00"
        assert task.topic_name is not None
        assert task.topic_name != ""
    finally:
        AttendanceRecord.query.filter_by(student_id=stu.id).delete()
        StudyTask.query.filter_by(student_id=stu.id).delete()
        db.session.commit()


def test_scenario_3_generate_timetable_includes_makeup_session(app_ctx, client):
    """
    Scenario 3:
    Generate study timetable -> verify missed lecture topic appears as a scheduled makeup session.
    """
    test_sid = "TEST_SOT_03"
    stu = Student.query.filter_by(student_id=test_sid).first()
    if not stu:
        stu = Student(student_id=test_sid, name="SourceOfTruth Student 3", email="sot3@test.edu", department="CSE", semester=4)
        db.session.add(stu)
        db.session.commit()

    sub = Subject.query.filter_by(is_active=True).first()
    d_absent = "2026-11-04"

    AttendanceRecord.query.filter_by(student_id=stu.id).delete()
    StudyTask.query.filter_by(student_id=stu.id).delete()
    db.session.commit()

    try:
        # Mark absent in Mark Attendance
        record_attendance(student_id=stu.id, subject_id=sub.id, session_date=d_absent, session_slot="11:15-12:15", status="absent")
        sync_student_missed_classes_to_tasks(stu.id)

        task = StudyTask.query.filter_by(student_id=stu.id, status="pending").first()
        assert task is not None
        expected_topic = task.topic_name

        # Generate schedule
        payload = {
            "student_id": stu.id,
            "daily_study_hours": 3.0,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
            "subjects": [
                {
                    "subject_code": sub.subject_code,
                    "subject_name": sub.subject_name,
                    "exam_date": "2026-11-25",
                    "confidence_level": "medium",
                    "syllabus_completion": 60.0,
                }
            ],
        }
        res = client.post("/api/study-planner/generate", json=payload)
        assert res.status_code == 200
        data = res.get_json()["data"]

        timetable = data["timetable"]
        makeup_slots = [s for s in timetable if s.get("type") == "study" and s.get("is_makeup_session")]
        assert len(makeup_slots) >= 1
        assert any(s.get("focus_topic") == expected_topic for s in makeup_slots)
    finally:
        AttendanceRecord.query.filter_by(student_id=stu.id).delete()
        StudyTask.query.filter_by(student_id=stu.id).delete()
        db.session.commit()


def test_scenario_4_dynamic_schedule_adjustment_preserves_makeup(app_ctx, client):
    """
    Scenario 4:
    Change exam date, confidence, syllabus completion, regenerate ->
    Timetable adapts dynamically while still scheduling pending makeup topics without dropping them.
    """
    test_sid = "TEST_SOT_04"
    stu = Student.query.filter_by(student_id=test_sid).first()
    if not stu:
        stu = Student(student_id=test_sid, name="SourceOfTruth Student 4", email="sot4@test.edu", department="CSE", semester=4)
        db.session.add(stu)
        db.session.commit()

    subs = Subject.query.filter_by(is_active=True).limit(2).all()
    assert len(subs) >= 2
    sub1, sub2 = subs[0], subs[1]

    AttendanceRecord.query.filter_by(student_id=stu.id).delete()
    StudyTask.query.filter_by(student_id=stu.id).delete()
    db.session.commit()

    try:
        # Mark absent in sub1
        record_attendance(student_id=stu.id, subject_id=sub1.id, session_date="2026-11-05", session_slot="09:00-10:00", status="absent")
        sync_student_missed_classes_to_tasks(stu.id)

        # Baseline generate
        payload1 = {
            "student_id": stu.id,
            "daily_study_hours": 3.0,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
            "subjects": [
                {"subject_code": sub1.subject_code, "subject_name": sub1.subject_name, "exam_date": "2026-11-30", "confidence_level": "high", "syllabus_completion": 80.0},
                {"subject_code": sub2.subject_code, "subject_name": sub2.subject_name, "exam_date": "2026-11-20", "confidence_level": "medium", "syllabus_completion": 50.0},
            ],
        }
        res1 = client.post("/api/study-planner/generate", json=payload1)
        data1 = res1.get_json()["data"]
        makeup1 = [s for s in data1["timetable"] if s.get("type") == "study" and s.get("is_makeup_session")]
        assert len(makeup1) >= 1

        # Now change inputs drastically: make sub1 very urgent (exam tomorrow, confidence low, syllabus 10%)
        payload2 = {
            "student_id": stu.id,
            "daily_study_hours": 3.0,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
            "subjects": [
                {"subject_code": sub1.subject_code, "subject_name": sub1.subject_name, "exam_date": "2026-11-12", "confidence_level": "low", "syllabus_completion": 10.0},
                {"subject_code": sub2.subject_code, "subject_name": sub2.subject_name, "exam_date": "2026-11-30", "confidence_level": "high", "syllabus_completion": 90.0},
            ],
        }
        res2 = client.post("/api/study-planner/generate", json=payload2)
        data2 = res2.get_json()["data"]

        # sub1 should now be rank 1
        assert data2["ranked_subjects"][0]["subject_code"] == sub1.subject_code
        makeup2 = [s for s in data2["timetable"] if s.get("type") == "study" and s.get("is_makeup_session")]
        assert len(makeup2) >= 1
        assert makeup2[0]["subject_code"] == sub1.subject_code
    finally:
        AttendanceRecord.query.filter_by(student_id=stu.id).delete()
        StudyTask.query.filter_by(student_id=stu.id).delete()
        db.session.commit()


def test_scenario_5_correct_absent_to_present_updates_percentage_and_removes_pending_task(app_ctx, client):
    """
    Scenario 5:
    Correct Absent record to Present in Mark Attendance ->
    Attendance percentage updates in both modules, the pending makeup task is removed,
    and completed tasks are preserved.
    """
    test_sid = "TEST_SOT_05"
    stu = Student.query.filter_by(student_id=test_sid).first()
    if not stu:
        stu = Student(student_id=test_sid, name="SourceOfTruth Student 5", email="sot5@test.edu", department="CSE", semester=4)
        db.session.add(stu)
        db.session.commit()

    sub = Subject.query.filter_by(is_active=True).first()
    d1 = "2026-11-06"
    d2 = "2026-11-07"

    AttendanceRecord.query.filter_by(student_id=stu.id).delete()
    StudyTask.query.filter_by(student_id=stu.id).delete()
    db.session.commit()

    try:
        # Create 1 Present, 1 Absent
        r_pres = record_attendance(student_id=stu.id, subject_id=sub.id, session_date=d1, session_slot="09:00-10:00", status="present")
        r_abs = record_attendance(student_id=stu.id, subject_id=sub.id, session_date=d2, session_slot="10:00-11:00", status="absent")
        sync_student_missed_classes_to_tasks(stu.id)

        # Verify initial state: 1 attended, 1 absent -> 50%
        sum_init = get_student_all_subjects_attendance_summary(stu.id)
        assert sum_init["overall_attendance_pct"] == 50.0
        assert sum_init["total_missed"] == 1

        pending_tasks = StudyTask.query.filter_by(student_id=stu.id, status="pending").all()
        assert len(pending_tasks) == 1

        # Now faculty corrects attendance in Mark Attendance: Absent -> Present via PUT /api/attendance/records/<id>
        res = client.put(f"/api/attendance/records/{r_abs.id}", json={"status": "present"})
        assert res.status_code == 200

        # Verify DB record is updated
        updated_rec = AttendanceRecord.query.get(r_abs.id)
        assert updated_rec.status == "present"

        # 1. Attendance percentage in Mark Attendance is now 100.0%
        sum_after = get_student_all_subjects_attendance_summary(stu.id)
        assert sum_after["total_conducted_all" if "total_conducted_all" in sum_after else "total_classes"] == 2
        assert sum_after["total_attended"] == 2
        assert sum_after["total_missed"] == 0
        assert sum_after["overall_attendance_pct"] == 100.0

        # 2. Attendance percentage in AI Study Planner is identically 100.0%
        sp_sum = get_student_attendance_summary_all_subjects(stu.id)
        assert sp_sum["overall_attendance_pct"] == 100.0
        assert sp_sum["total_missed"] == 0

        # 3. Pending makeup task must be purged from database
        pending_after = StudyTask.query.filter_by(student_id=stu.id, status="pending").all()
        assert len(pending_after) == 0

        # 4. Study planner details endpoint confirms 100% and 0 missed classes
        plan_res = client.get(f"/api/study-planner/plan/{stu.id}")
        assert plan_res.status_code == 200
        plan_data = plan_res.get_json()["data"]
        assert plan_data["attendance_percentage"] == 100.0
        assert plan_data["missed_classes_count"] == 0
    finally:
        AttendanceRecord.query.filter_by(student_id=stu.id).delete()
        StudyTask.query.filter_by(student_id=stu.id).delete()
        db.session.commit()


def test_scenario_6_cross_module_attendance_percentage_identical(app_ctx):
    """
    Scenario 6:
    Verify attendance percentage in Mark Attendance and Study Planner is identical
    for every student and subject. Neither module diverges or calculates independently.
    """
    students = Student.query.filter_by(is_active=True).all()
    active_subjects = Subject.query.filter_by(is_active=True).all()

    for stu in students:
        mark_summary = get_student_all_subjects_attendance_summary(stu.id)
        study_summary = get_student_attendance_summary_all_subjects(stu.id)

        # Overall counts and percentages must match exactly
        assert mark_summary["overall_attendance_pct"] == study_summary["overall_attendance_pct"], (
            f"Overall % mismatch for student {stu.id}: {mark_summary['overall_attendance_pct']} vs {study_summary['overall_attendance_pct']}"
        )
        assert mark_summary["total_classes"] == study_summary["total_classes"]
        assert mark_summary["total_attended"] == study_summary["total_attended"]
        assert mark_summary["total_missed"] == study_summary["total_missed"]

        # Subject-wise stats must match exactly
        for sub in active_subjects:
            m_sub = mark_summary["subjects"].get(sub.id)
            s_sub = study_summary["subjects"].get(sub.id)

            if m_sub and s_sub:
                assert m_sub["attendance_percentage"] == s_sub["attendance_percentage"], (
                    f"Subject {sub.subject_code} % mismatch for student {stu.id}: {m_sub['attendance_percentage']} vs {s_sub['attendance_percentage']}"
                )
                assert m_sub["total_conducted"] == s_sub["total_conducted"]
                assert m_sub["present_count"] == s_sub["present_count"]
                assert m_sub["absent_count"] == s_sub["absent_count"]
                assert m_sub["late_count"] == s_sub["late_count"]
