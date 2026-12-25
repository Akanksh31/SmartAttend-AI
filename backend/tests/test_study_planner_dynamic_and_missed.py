"""
Comprehensive Integration Tests for AI Study Planner:
======================================================
Verifies:
- Problem 1: Dynamic timetable generation based on user inputs
  - Test A: 2 hours, 2 subjects
  - Test B: 5 hours, 4 subjects (different priorities, exam dates)
  - Test C: Deterministic, consistent generation for identical inputs
- Problem 2 & Final Testing:
  - Test 1: Schedule changes with dynamic inputs
  - Test 2: Student marked absent for DBMS Class 4 (SQL Joins)
  - Test 3: Mark makeup topic completed
  - Test 4: Mark another class absent (adjusts without duplicating previous makeup tasks)
  - Test 5: Normal schedule generation still works after missed-class integration
"""

import pytest
from datetime import date, timedelta
from backend.app.models.subject import Subject
from backend.app.models.student import Student
from backend.app.models.attendance_record import AttendanceRecord
from backend.app.models.study_plan import StudentStudyPlan, StudyTask, SubjectSyllabusTopic
from backend.app.modules.study_planner.service import (
    generate_full_study_plan,
    handle_student_missed_class,
    mark_study_task_status,
    get_or_seed_subject_topics,
    identify_affected_topic_for_missed_session,
    get_student_full_plan_details,
)
from backend.app.config.database import db


@pytest.fixture
def setup_test_environment(app):
    with app.app_context():
        # Setup student
        student = Student.query.filter_by(student_id="TEST_STU_001").first()
        if not student:
            student = Student(
                student_id="TEST_STU_001",
                name="Test Student",
                email="test_student@example.com",
                department="CSE",
                semester=5,
                is_active=True,
            )
            db.session.add(student)
            db.session.commit()

        # Setup DBMS Subject
        dbms = Subject.query.filter_by(subject_code="CS2202").first()
        if not dbms:
            dbms = Subject(
                subject_code="CS2202",
                subject_name="Database Management Systems",
                department="CSE",
                semester=5,
                is_active=True,
            )
            db.session.add(dbms)
            db.session.commit()

        # Setup OS Subject
        os_subj = Subject.query.filter_by(subject_code="CS2204").first()
        if not os_subj:
            os_subj = Subject(
                subject_code="CS2204",
                subject_name="Operating Systems",
                department="CSE",
                semester=5,
                is_active=True,
            )
            db.session.add(os_subj)
            db.session.commit()

        # Setup AI Subject
        ai_subj = Subject.query.filter_by(subject_code="CS2227").first()
        if not ai_subj:
            ai_subj = Subject(
                subject_code="CS2227",
                subject_name="AI and Machine Learning",
                department="CSE",
                semester=5,
                is_active=True,
            )
            db.session.add(ai_subj)
            db.session.commit()

        # Setup CN Subject
        cn_subj = Subject.query.filter_by(subject_code="CS2403").first()
        if not cn_subj:
            cn_subj = Subject(
                subject_code="CS2403",
                subject_name="Computer Networks",
                department="CSE",
                semester=5,
                is_active=True,
            )
            db.session.add(cn_subj)
            db.session.commit()

        # Seed syllabus topics
        get_or_seed_subject_topics(dbms.id)
        get_or_seed_subject_topics(os_subj.id)
        get_or_seed_subject_topics(ai_subj.id)
        get_or_seed_subject_topics(cn_subj.id)

        yield {
            "student_id": student.id,
            "dbms_id": dbms.id,
            "os_id": os_subj.id,
            "ai_id": ai_subj.id,
            "cn_id": cn_subj.id,
        }


class TestProblem1DynamicStudyPlanner:
    def test_a_two_hours_two_subjects(self, app, setup_test_environment):
        """Test A: 2 hours, 2 subjects -> timetable reflects 2 subjects for 2 hours."""
        env = setup_test_environment
        with app.app_context():
            payload = {
                "student_id": env["student_id"],
                "daily_study_hours": 2.0,
                "session_duration": 45,
                "break_duration": 10,
                "start_time": "09:00",
                "subjects": [
                    {
                        "subject_code": "CS2202",
                        "subject_name": "Database Management Systems",
                        "exam_date": (date.today() + timedelta(days=5)).isoformat(),
                        "confidence_level": "medium",
                        "syllabus_completion": 60,
                    },
                    {
                        "subject_code": "CS2204",
                        "subject_name": "Operating Systems",
                        "exam_date": (date.today() + timedelta(days=10)).isoformat(),
                        "confidence_level": "high",
                        "syllabus_completion": 70,
                    },
                ],
            }
            res = generate_full_study_plan(payload)
            timetable = res["timetable"]
            study_sessions = [s for s in timetable if s["type"] == "study"]
            codes = {s["subject_code"] for s in study_sessions}

            # Must contain only the 2 selected subjects
            assert codes == {"CS2202", "CS2204"}
            total_study_mins = sum(s["duration_minutes"] for s in study_sessions)
            assert total_study_mins <= 120  # Never exceeds 2.0 hours (120 mins)
            assert len(study_sessions) == 2

    def test_b_five_hours_four_subjects_updates_schedule(self, app, setup_test_environment):
        """Test B: 5 hours, 4 subjects -> timetable reflects 4 subjects, 5 hours, distinct from Test A."""
        env = setup_test_environment
        with app.app_context():
            payload = {
                "student_id": env["student_id"],
                "daily_study_hours": 5.0,
                "session_duration": 45,
                "break_duration": 10,
                "start_time": "09:00",
                "subjects": [
                    {
                        "subject_code": "CS2202",
                        "subject_name": "Database Management Systems",
                        "exam_date": (date.today() + timedelta(days=3)).isoformat(),
                        "confidence_level": "low",
                        "syllabus_completion": 40,
                    },
                    {
                        "subject_code": "CS2204",
                        "subject_name": "Operating Systems",
                        "exam_date": (date.today() + timedelta(days=6)).isoformat(),
                        "confidence_level": "low",
                        "syllabus_completion": 50,
                    },
                    {
                        "subject_code": "CS2227",
                        "subject_name": "AI and Machine Learning",
                        "exam_date": (date.today() + timedelta(days=12)).isoformat(),
                        "confidence_level": "medium",
                        "syllabus_completion": 70,
                    },
                    {
                        "subject_code": "CS2403",
                        "subject_name": "Computer Networks",
                        "exam_date": (date.today() + timedelta(days=15)).isoformat(),
                        "confidence_level": "high",
                        "syllabus_completion": 85,
                    },
                ],
            }
            res = generate_full_study_plan(payload)
            timetable = res["timetable"]
            study_sessions = [s for s in timetable if s["type"] == "study"]
            codes = {s["subject_code"] for s in study_sessions}

            # Reflects all 4 subjects
            assert len(codes) == 4
            assert codes == {"CS2202", "CS2204", "CS2227", "CS2403"}
            total_study_mins = sum(s["duration_minutes"] for s in study_sessions)
            assert total_study_mins <= 300  # Within 5.0 hours (300 mins)
            assert len(study_sessions) >= 4

    def test_c_deterministic_generation(self, app, setup_test_environment):
        """Test C: Generating twice with identical inputs produces consistent results."""
        env = setup_test_environment
        with app.app_context():
            payload = {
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
                        "syllabus_completion": 60,
                    },
                    {
                        "subject_code": "CS2204",
                        "subject_name": "Operating Systems",
                        "exam_date": (date.today() + timedelta(days=8)).isoformat(),
                        "confidence_level": "high",
                        "syllabus_completion": 75,
                    },
                ],
            }
            res1 = generate_full_study_plan(payload)
            res2 = generate_full_study_plan(payload)

            assert res1["summary"] == res2["summary"]
            assert len(res1["timetable"]) == len(res2["timetable"])
            for s1, s2 in zip(res1["timetable"], res2["timetable"]):
                assert s1["start_time"] == s2["start_time"]
                assert s1["end_time"] == s2["end_time"]
                assert s1["subject_code"] == s2["subject_code"]


class TestProblem2MissedClassesAndPortions:
    def test_identify_dbms_class_4_sql_joins(self, app, setup_test_environment):
        """DBMS Class 4 corresponds directly to SQL Joins."""
        env = setup_test_environment
        with app.app_context():
            topic_info = identify_affected_topic_for_missed_session(
                subject_id=env["dbms_id"],
                class_number=4,
            )
            assert topic_info["class_number"] == 4
            assert "SQL Joins" in topic_info["topic_name"]

    def test_identify_missing_class_shows_topic_not_recorded(self, app, setup_test_environment):
        """Unavailable class number yields 'Topic not recorded', never fake topics."""
        env = setup_test_environment
        with app.app_context():
            topic_info = identify_affected_topic_for_missed_session(
                subject_id=env["dbms_id"],
                class_number=999,
            )
            assert topic_info["class_number"] == 999
            assert topic_info["topic_name"] == "Topic not recorded"

    def test_full_missed_class_workflow(self, app, setup_test_environment):
        """
        Verify:
        - Test 2: Mark absent for DBMS Class 4 (SQL Joins) -> pending task created with class_number=4,
                  makeup session scheduled in timetable.
        - Test 3: Mark completed -> status updates to completed.
        - Test 4: Mark another class absent -> adjusts without duplicating previous makeup tasks.
        - Test 5: Normal schedule generation still works dynamically.
        """
        env = setup_test_environment
        student_id = env["student_id"]
        dbms_id = env["dbms_id"]
        os_id = env["os_id"]

        with app.app_context():
            # ── TEST 2: Mark absent for DBMS Class 4 (SQL Joins) ──────────────────
            res1 = handle_student_missed_class(
                student_id=student_id,
                subject_id=dbms_id,
                session_date="2026-11-12",
                session_slot="10:00-11:00",
                class_number=4,
            )
            assert res1["success"] is True
            assert res1["new_task_created"] is True
            task1 = res1["task"]
            assert task1["class_number"] == 4
            assert "SQL Joins" in task1["topic_name"]
            assert task1["status"] == "pending"

            # Check student plan details
            details = get_student_full_plan_details(student_id)
            assert len(details["pending_tasks"]) == 1
            assert details["pending_tasks"][0]["class_number"] == 4
            assert details["pending_tasks"][0]["topic_name"] == "SQL Joins"

            # Check revised timetable includes Makeup Session (Class 4)
            timetable = details["revised_plan"]["timetable"]
            makeup_sessions = [s for s in timetable if s.get("is_makeup_session") or s.get("is_recovery_session")]
            assert len(makeup_sessions) >= 1
            assert makeup_sessions[0]["class_number"] == 4
            assert "SQL Joins" in makeup_sessions[0]["focus_topic"]

            # Duplicate prevention check: marking same class again should not duplicate
            res1_dup = handle_student_missed_class(
                student_id=student_id,
                subject_id=dbms_id,
                session_date="2026-11-12",
                session_slot="10:00-11:00",
                class_number=4,
            )
            assert res1_dup["new_task_created"] is False
            assert StudyTask.query.filter_by(student_id=student_id, subject_id=dbms_id, class_number=4).count() == 1

            # ── TEST 3: Mark makeup topic completed ───────────────────────────────
            task_id = task1["id"]
            complete_res = mark_study_task_status(task_id=task_id, student_id=student_id, new_status="completed")
            assert complete_res["success"] is True
            assert complete_res["status"] == "completed"

            # Verify in DB
            db_task = StudyTask.query.get(task_id)
            assert db_task.status == "completed"
            assert db_task.completed_at is not None

            # Details now show 0 pending tasks and 1 completed task
            details2 = get_student_full_plan_details(student_id)
            assert len(details2["pending_tasks"]) == 0
            assert len(details2["completed_tasks"]) == 1

            # ── TEST 4: Mark another class absent (DBMS Class 6 - Normalisation) ───
            res2 = handle_student_missed_class(
                student_id=student_id,
                subject_id=dbms_id,
                session_date="2026-11-14",
                session_slot="11:00-12:00",
                class_number=6,
            )
            assert res2["success"] is True
            assert res2["new_task_created"] is True
            assert res2["task"]["class_number"] == 6
            assert "Normalisation" in res2["task"]["topic_name"]

            # Also mark OS Class 3 (Process Scheduling) absent
            res3 = handle_student_missed_class(
                student_id=student_id,
                subject_id=os_id,
                session_date="2026-11-15",
                session_slot="14:00-15:00",
                class_number=3,
            )
            assert res3["success"] is True
            assert res3["new_task_created"] is True
            assert res3["task"]["class_number"] == 3
            assert "Process Scheduling" in res3["task"]["topic_name"]

            # Pending tasks should now contain Class 6 and Class 3 without re-duplicating Class 4
            details3 = get_student_full_plan_details(student_id)
            pending_class_nums = {t["class_number"] for t in details3["pending_tasks"]}
            assert pending_class_nums == {6, 3}
            # Completed still contains Class 4
            completed_class_nums = {t["class_number"] for t in details3["completed_tasks"]}
            assert 4 in completed_class_nums

            # ── TEST 5: Normal schedule generation still works dynamically ────────
            # Student enters fresh preferences for study planner
            payload_new = {
                "student_id": student_id,
                "daily_study_hours": 3.0,
                "session_duration": 45,
                "break_duration": 10,
                "start_time": "10:00",
                "subjects": [
                    {
                        "subject_code": "CS2202",
                        "subject_name": "Database Management Systems",
                        "exam_date": (date.today() + timedelta(days=4)).isoformat(),
                        "confidence_level": "low",
                        "syllabus_completion": 50,
                    },
                    {
                        "subject_code": "CS2204",
                        "subject_name": "Operating Systems",
                        "exam_date": (date.today() + timedelta(days=7)).isoformat(),
                        "confidence_level": "medium",
                        "syllabus_completion": 65,
                    },
                ],
            }
            gen_res = generate_full_study_plan(payload_new)
            assert gen_res is not None
            assert len(gen_res["ranked_subjects"]) == 2
            # Timetable integrates pending makeup tasks for Class 6 and Class 3
            tt = gen_res["timetable"]
            assert tt[0]["start_time"] == "10:00"  # Honors new start time!
            mk_slots = [s for s in tt if s.get("is_makeup_session")]
            assert len(mk_slots) > 0
