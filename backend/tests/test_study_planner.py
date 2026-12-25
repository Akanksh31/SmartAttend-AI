"""
test_study_planner.py
=====================
Comprehensive unit and integration test suite for the AI Study Planner module:
  - Input validation and boundary enforcement
  - Multi-factor priority scoring and deterministic ranking
  - Handling of past exams, exams today, and distant exams
  - Timetable constraints: available hours ceiling, non-overlapping blocks, break insertion
  - Dynamic subject integration with the database
  - REST API routes (/api/study-planner/subjects and /api/study-planner/plan)
  - HTML page route (/study-planner) and sidebar navigation presence
"""

import json
from datetime import date, datetime, timedelta
import pytest
from backend.app.modules.study_planner.service import (
    validate_planner_input,
    calculate_subject_priorities,
    generate_study_timetable,
    generate_full_study_plan,
)
from backend.app.models.subject import Subject
from backend.app.config.database import db


# ── 1. Unit Tests: Input Validation ────────────────────────────────────────

class TestStudyPlannerInputValidation:
    """Verify robust sanitization and boundary enforcement."""

    def test_valid_payload_passes(self):
        payload = {
            "subjects": [
                {
                    "subject_code": "CS2227",
                    "subject_name": "AI and ML",
                    "exam_date": "2026-11-10",
                    "syllabus_completion": 65.0,
                    "confidence_level": "medium",
                    "quiz_score": 70.0,
                    "weak_topics": "Backprop, CNNs",
                }
            ],
            "daily_study_hours": 3.0,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
            "end_time": "13:00",
        }
        subjects, schedule = validate_planner_input(payload)
        assert len(subjects) == 1
        assert subjects[0]["subject_code"] == "CS2227"
        assert subjects[0]["syllabus_completion"] == 65.0
        assert subjects[0]["weak_topics"] == ["Backprop", "CNNs"]
        assert schedule["daily_study_hours"] == 3.0
        assert schedule["session_duration"] == 45
        assert schedule["break_duration"] == 10
        assert schedule["start_time"] == "09:00"

    def test_empty_or_non_dict_payload_raises(self):
        with pytest.raises(ValueError, match="Invalid payload"):
            validate_planner_input("not-a-dict")
        with pytest.raises(ValueError, match="At least one subject"):
            validate_planner_input({"subjects": []})

    def test_missing_subject_code_raises(self):
        payload = {
            "subjects": [{"subject_code": "", "exam_date": "2026-11-10"}],
            "daily_study_hours": 2.0,
        }
        with pytest.raises(ValueError, match="missing a subject code"):
            validate_planner_input(payload)

    def test_duplicate_subject_code_raises(self):
        payload = {
            "subjects": [
                {"subject_code": "CS2227", "exam_date": "2026-11-10"},
                {"subject_code": "CS2227", "exam_date": "2026-11-12"},
            ],
            "daily_study_hours": 2.0,
        }
        with pytest.raises(ValueError, match="Duplicate subject"):
            validate_planner_input(payload)

    def test_invalid_date_format_raises(self):
        payload = {
            "subjects": [{"subject_code": "CS2227", "exam_date": "invalid-date"}],
            "daily_study_hours": 2.0,
        }
        with pytest.raises(ValueError, match="Invalid date format"):
            validate_planner_input(payload)

    def test_syllabus_completion_out_of_bounds_raises(self):
        payload = {
            "subjects": [
                {"subject_code": "CS2227", "exam_date": "2026-11-10", "syllabus_completion": 120}
            ],
            "daily_study_hours": 2.0,
        }
        with pytest.raises(ValueError, match="Syllabus completion"):
            validate_planner_input(payload)

    def test_invalid_confidence_level_raises(self):
        payload = {
            "subjects": [
                {"subject_code": "CS2227", "exam_date": "2026-11-10", "confidence_level": "extreme"}
            ],
            "daily_study_hours": 2.0,
        }
        with pytest.raises(ValueError, match="Confidence level"):
            validate_planner_input(payload)

    def test_quiz_score_out_of_bounds_raises(self):
        payload = {
            "subjects": [
                {"subject_code": "CS2227", "exam_date": "2026-11-10", "quiz_score": -5}
            ],
            "daily_study_hours": 2.0,
        }
        with pytest.raises(ValueError, match="Quiz score"):
            validate_planner_input(payload)

    def test_daily_study_hours_out_of_bounds_raises(self):
        payload = {
            "subjects": [{"subject_code": "CS2227", "exam_date": "2026-11-10"}],
            "daily_study_hours": 20.0,
        }
        with pytest.raises(ValueError, match="Daily study time must be between"):
            validate_planner_input(payload)

    def test_session_duration_out_of_bounds_raises(self):
        payload = {
            "subjects": [{"subject_code": "CS2227", "exam_date": "2026-11-10"}],
            "session_duration": 200,
        }
        with pytest.raises(ValueError, match="Session duration"):
            validate_planner_input(payload)


# ── 2. Unit Tests: Priority Scoring & Ranking ─────────────────────────────

class TestSubjectPriorityScoring:
    """Verify multi-factor priority calculation logic and edge cases."""

    def test_urgent_subject_ranked_above_distant_subject(self):
        ref_date = date(2026, 10, 27)
        subjects = [
            {
                "subject_code": "CS_DISTANT",
                "subject_name": "Distant Exam",
                "exam_date": "2026-12-15",  # 49 days away
                "syllabus_completion": 85.0,
                "confidence_level": "high",
                "quiz_score": 90.0,
                "weak_topics": [],
            },
            {
                "subject_code": "CS_URGENT",
                "subject_name": "Urgent Exam",
                "exam_date": "2026-10-29",  # 2 days away
                "syllabus_completion": 40.0,
                "confidence_level": "low",
                "quiz_score": 55.0,
                "weak_topics": ["Topic A", "Topic B"],
            },
        ]

        ranked, warnings = calculate_subject_priorities(subjects, reference_date=ref_date)
        assert len(ranked) == 2
        # First must be the urgent subject
        assert ranked[0]["subject_code"] == "CS_URGENT"
        assert ranked[0]["priority_level"] == "High"
        assert ranked[0]["priority_score"] > 65.0
        assert ranked[1]["subject_code"] == "CS_DISTANT"
        assert ranked[1]["priority_level"] == "Low"

    def test_past_exam_date_handled_gracefully(self):
        ref_date = date(2026, 10, 27)
        subjects = [
            {
                "subject_code": "CS_PAST",
                "subject_name": "Finished Subject",
                "exam_date": "2026-10-20",  # 7 days in the past
                "syllabus_completion": 90.0,
                "confidence_level": "high",
                "quiz_score": 85.0,
                "weak_topics": [],
            }
        ]

        ranked, warnings = calculate_subject_priorities(subjects, reference_date=ref_date)
        assert len(ranked) == 1
        assert ranked[0]["is_past_exam"] is True
        assert ranked[0]["priority_score"] == 0.0
        assert ranked[0]["priority_level"] == "Completed"
        assert len(warnings) == 1
        assert "exam date in the past" in warnings[0]

    def test_exam_today_handled_with_high_priority(self):
        ref_date = date(2026, 10, 27)
        subjects = [
            {
                "subject_code": "CS_TODAY",
                "subject_name": "Exam Today",
                "exam_date": "2026-10-27",  # Today
                "syllabus_completion": 70.0,
                "confidence_level": "medium",
                "quiz_score": 70.0,
                "weak_topics": ["Formulas"],
            }
        ]

        ranked, warnings = calculate_subject_priorities(subjects, reference_date=ref_date)
        assert len(ranked) == 1
        assert ranked[0]["is_exam_today"] is True
        assert ranked[0]["factor_breakdown"]["urgency_score"] == 100.0
        assert ranked[0]["priority_level"] == "High"
        assert "Exam is TODAY" in ranked[0]["reasons"][0]

    def test_missing_quiz_score_falls_back_without_error(self):
        ref_date = date(2026, 10, 27)
        subjects = [
            {
                "subject_code": "CS_NO_QUIZ",
                "subject_name": "No Quiz Subject",
                "exam_date": "2026-11-05",
                "syllabus_completion": 50.0,
                "confidence_level": "medium",
                "quiz_score": None,
                "weak_topics": [],
            }
        ]

        ranked, _ = calculate_subject_priorities(subjects, reference_date=ref_date)
        assert ranked[0]["quiz_score"] is None
        # Confidence deficit was 50.0, quiz deficit should fall back to 50.0
        assert ranked[0]["factor_breakdown"]["quiz_deficit_score"] == 50.0


# ── 3. Unit Tests: Timetable Generation & Constraints ──────────────────────

class TestStudyTimetableGeneration:
    """Verify constraint satisfaction: times, slots, breaks, no overlaps."""

    def test_study_time_never_exceeds_available_hours(self):
        ref_date = date(2026, 10, 27)
        ranked = [
            {
                "subject_code": "CS2227",
                "subject_name": "AI and ML",
                "priority_score": 80.0,
                "priority_level": "High",
                "focus_topics": ["Backpropagation"],
                "is_past_exam": False,
            }
        ]
        # 2.5 hours = 150 minutes. 45 min sessions -> floor(150 / 45) = 3 sessions = 135 mins <= 150 mins
        params = {
            "daily_study_hours": 2.5,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
        }

        timetable, summary, warnings = generate_study_timetable(
            ranked, params, reference_date=ref_date
        )
        assert summary["allocated_study_minutes"] <= summary["available_study_minutes"]
        assert summary["allocated_study_minutes"] == 135
        assert summary["sessions_count"] == 3
        assert len(timetable) == 5  # 3 study sessions + 2 breaks

    def test_non_overlapping_chronological_slots(self):
        ref_date = date(2026, 10, 27)
        ranked = [
            {
                "subject_code": "CS2227",
                "subject_name": "AI and ML",
                "priority_score": 75.0,
                "priority_level": "High",
                "focus_topics": ["NN"],
                "is_past_exam": False,
            },
            {
                "subject_code": "CS2403",
                "subject_name": "Networks",
                "priority_score": 60.0,
                "priority_level": "Medium",
                "focus_topics": ["TCP"],
                "is_past_exam": False,
            },
        ]
        params = {
            "daily_study_hours": 2.0,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
        }

        timetable, summary, _ = generate_study_timetable(
            ranked, params, reference_date=ref_date
        )
        # Verify strict chronological progression
        last_dt = None
        for item in timetable:
            start_dt = datetime.strptime(item["start_time"], "%H:%M")
            end_dt = datetime.strptime(item["end_time"], "%H:%M")
            assert start_dt < end_dt
            if last_dt is not None:
                assert start_dt == last_dt, "Gap or overlap detected between timetable blocks"
            last_dt = end_dt

    def test_past_exam_subjects_excluded_from_timetable(self):
        ref_date = date(2026, 10, 27)
        ranked = [
            {
                "subject_code": "CS_PAST",
                "subject_name": "Past Subject",
                "priority_score": 0.0,
                "priority_level": "Completed",
                "focus_topics": [],
                "is_past_exam": True,
            },
            {
                "subject_code": "CS_ACTIVE",
                "subject_name": "Active Subject",
                "priority_score": 60.0,
                "priority_level": "Medium",
                "focus_topics": ["Topic"],
                "is_past_exam": False,
            },
        ]
        params = {
            "daily_study_hours": 1.5,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
        }

        timetable, summary, _ = generate_study_timetable(
            ranked, params, reference_date=ref_date
        )
        study_entries = [t for t in timetable if t["type"] == "study"]
        for entry in study_entries:
            assert entry["subject_code"] == "CS_ACTIVE"
            assert entry["subject_code"] != "CS_PAST"

    def test_insufficient_time_returns_clean_warning(self):
        ref_date = date(2026, 10, 27)
        ranked = [
            {
                "subject_code": "CS2227",
                "subject_name": "AI and ML",
                "priority_score": 80.0,
                "priority_level": "High",
                "focus_topics": [],
                "is_past_exam": False,
            }
        ]
        # 0.5 hr = 30 min, but session is 45 min
        params = {
            "daily_study_hours": 0.5,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
        }

        timetable, summary, warnings = generate_study_timetable(
            ranked, params, reference_date=ref_date
        )
        assert len(timetable) == 0
        assert summary["sessions_count"] == 0
        assert any("less than your chosen session duration" in w for w in warnings)


# ── 4. API Integration Tests ──────────────────────────────────────────────

class TestStudyPlannerAPI:
    """Verify Flask API endpoints."""

    def test_get_subjects_returns_active_db_subjects(self, client):
        res = client.get("/api/study-planner/subjects")
        assert res.status_code == 200
        body = res.get_json()
        assert body["status"] == "success"
        assert isinstance(body["data"], list)

    def test_create_plan_rejects_non_json(self, client):
        res = client.post("/api/study-planner/plan", data="not json", content_type="text/plain")
        assert res.status_code == 400
        body = res.get_json()
        assert body["status"] == "error"
        assert "application/json" in body["message"]

    def test_create_plan_valid_payload_success(self, client):
        exam_date = (date.today() + timedelta(days=5)).strftime("%Y-%m-%d")
        payload = {
            "subjects": [
                {
                    "subject_code": "CS2227",
                    "subject_name": "AI and ML",
                    "exam_date": exam_date,
                    "syllabus_completion": 60,
                    "confidence_level": "medium",
                    "quiz_score": 75,
                    "weak_topics": "Backpropagation",
                }
            ],
            "daily_study_hours": 2.0,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
        }

        res = client.post(
            "/api/study-planner/plan",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert res.status_code == 200
        body = res.get_json()
        assert body["status"] == "success"
        data = body["data"]
        assert "ranked_subjects" in data
        assert "timetable" in data
        assert "summary" in data
        assert data["summary"]["sessions_count"] == 2
        assert len(data["ranked_subjects"]) == 1
        assert data["ranked_subjects"][0]["subject_code"] == "CS2227"


# ── 5. Page Route & UI Integration Tests ──────────────────────────────────

class TestStudyPlannerPage:
    """Verify HTML page rendering and sidebar presence."""

    def test_study_planner_page_returns_200(self, client):
        res = client.get("/study-planner")
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert "AI Study Planner" in html
        assert "study_planner.js" in html

    def test_sidebar_includes_study_planner_link(self, client):
        res = client.get("/dashboard")
        assert res.status_code == 200
        html = res.data.decode("utf-8")
        assert 'href="/study-planner"' in html or 'study-planner' in html
        assert "AI Study Planner" in html


# ── 6. Decision Tree ML Model Integration & Fallback Tests ─────────────────

class TestDecisionTreeInferenceAndFallback:
    """Verify safe model loading, ML priority inference, fallback, and disclosures."""

    def test_model_inference_integrated_in_service(self):
        ref_date = date(2026, 10, 27)
        subjects = [
            {
                "subject_code": "CS_CRISIS",
                "subject_name": "Crisis Subject",
                "exam_date": "2026-10-28",  # 1 day away
                "syllabus_completion": 30.0,
                "confidence_level": "low",
                "quiz_score": 40.0,
                "weak_topics": ["Topic 1", "Topic 2", "Topic 3", "Topic 4"],
            },
            {
                "subject_code": "CS_ADVANCED",
                "subject_name": "Advanced Subject",
                "exam_date": "2026-12-10",  # 44 days away
                "syllabus_completion": 90.0,
                "confidence_level": "high",
                "quiz_score": 92.0,
                "weak_topics": [],
            },
        ]

        ranked, warnings = calculate_subject_priorities(subjects, reference_date=ref_date)
        assert len(ranked) == 2

        # Crisis subject
        s_high = ranked[0]
        assert s_high["subject_code"] == "CS_CRISIS"
        assert s_high["priority_level"] == "High"
        assert s_high["predicted_priority"] == "High"
        assert s_high["priority_source"] == "decision_tree"
        assert isinstance(s_high["prediction_probabilities"], dict)
        assert "High" in s_high["prediction_probabilities"]
        assert s_high["rule_priority"] == "High"
        assert s_high["rule_priority_score"] > 70.0

        # Advanced distant subject
        s_low = ranked[1]
        assert s_low["subject_code"] == "CS_ADVANCED"
        assert s_low["priority_level"] == "Low"
        assert s_low["predicted_priority"] == "Low"
        assert s_low["priority_source"] == "decision_tree"

    def test_missing_quiz_score_uses_pipeline_imputer(self):
        ref_date = date(2026, 10, 27)
        subjects = [
            {
                "subject_code": "CS_NO_QUIZ",
                "subject_name": "No Quiz Subject",
                "exam_date": "2026-11-03",  # 7 days away
                "syllabus_completion": 55.0,
                "confidence_level": "medium",
                "quiz_score": None,  # Missing
                "weak_topics": ["Topic A", "Topic B"],
            }
        ]

        ranked, _ = calculate_subject_priorities(subjects, reference_date=ref_date)
        subj = ranked[0]
        assert subj["quiz_score"] is None
        assert subj["predicted_priority"] in ("High", "Medium", "Low")
        assert subj["priority_source"] == "decision_tree"
        assert "median training imputation" in subj["quiz_handling_note"]
        assert "confidence deficit" in subj["quiz_handling_note"]

    def test_same_day_exam_domain_override(self):
        ref_date = date(2026, 10, 27)
        subjects = [
            {
                "subject_code": "CS_TODAY",
                "subject_name": "Exam Today",
                "exam_date": "2026-10-27",  # Today
                "syllabus_completion": 70.0,
                "confidence_level": "medium",
                "quiz_score": 75.0,
                "weak_topics": ["Formulas"],
            }
        ]

        ranked, _ = calculate_subject_priorities(subjects, reference_date=ref_date)
        subj = ranked[0]
        assert subj["is_exam_today"] is True
        assert subj["priority_level"] == "High"

    def test_past_exam_domain_rule(self):
        ref_date = date(2026, 10, 27)
        subjects = [
            {
                "subject_code": "CS_PAST",
                "subject_name": "Exam Past",
                "exam_date": "2026-10-20",  # 7 days ago
                "syllabus_completion": 90.0,
                "confidence_level": "high",
                "quiz_score": 85.0,
                "weak_topics": [],
            }
        ]

        ranked, warnings = calculate_subject_priorities(subjects, reference_date=ref_date)
        subj = ranked[0]
        assert subj["is_past_exam"] is True
        assert subj["priority_level"] == "Completed"
        assert subj["predicted_priority"] == "Completed"
        assert subj["priority_source"] == "domain_rule"
        assert subj["priority_score"] == 0.0

    def test_graceful_fallback_when_model_is_unavailable(self):
        from backend.app.modules.study_planner import service
        # Force fallback mode
        service.reset_decision_tree_model_cache(new_model=None, attempted=True)
        try:
            ref_date = date(2026, 10, 27)
            subjects = [
                {
                    "subject_code": "CS_FALLBACK",
                    "subject_name": "Fallback Subject",
                    "exam_date": "2026-10-29",
                    "syllabus_completion": 40.0,
                    "confidence_level": "low",
                    "quiz_score": 50.0,
                    "weak_topics": ["Topic 1"],
                }
            ]

            ranked, _ = calculate_subject_priorities(subjects, reference_date=ref_date)
            subj = ranked[0]
            assert subj["priority_source"] == "rule_based_fallback"
            assert subj["predicted_priority"] is None
            assert subj["priority_level"] == subj["rule_priority"]
        finally:
            # Restore model cache
            service.reset_decision_tree_model_cache(new_model=None, attempted=False)

    def test_api_response_includes_decision_tree_metadata_and_policy_disclosure(self, client):
        exam_date = (date.today() + timedelta(days=5)).strftime("%Y-%m-%d")
        payload = {
            "subjects": [
                {
                    "subject_code": "CS2227",
                    "subject_name": "AI and ML",
                    "exam_date": exam_date,
                    "syllabus_completion": 60,
                    "confidence_level": "medium",
                    "quiz_score": 75,
                    "weak_topics": "Backpropagation",
                }
            ],
            "daily_study_hours": 2.0,
            "session_duration": 45,
            "break_duration": 10,
            "start_time": "09:00",
        }

        res = client.post(
            "/api/study-planner/plan",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert res.status_code == 200
        body = res.get_json()
        data = body["data"]

        # Check methodology metadata
        assert "methodology" in data
        meth = data["methodology"]
        assert "ml_model" in meth
        assert meth["ml_model"]["type"] == "DecisionTreeClassifier"
        assert meth["ml_model"]["status"] == "active"
        assert "approximating the SmartAttend 5-factor pedagogical policy" in meth["ml_model"]["disclosure"]

        # Check subject output fields
        subj = data["ranked_subjects"][0]
        assert "predicted_priority" in subj
        assert "rule_priority" in subj
        assert "rule_priority_score" in subj
        assert "priority_source" in subj
        assert subj["priority_source"] == "decision_tree"
        assert "prediction_probabilities" in subj
        assert "quiz_handling_note" in subj


# ── 7. Attendance-Aware Adaptive Planning Tests ───────────────────────────

class TestAttendanceAwareAdaptivePlanning:
    """
    Verify automatic adjustment of study plans when students miss classes:
    - Missed topic detection from syllabus
    - Task creation and chronological scheduling without overlaps
    - Low attendance (<75%) subject priority boost
    - Cognitive break insertion & overload prevention
    - Task completion and reopen workflows
    - Baseline original vs revised plan diffing
    """

    @pytest.fixture
    def setup_student_and_subjects(self, app):
        """Create test student and subjects with curriculum topics."""
        import uuid
        with app.app_context():
            from backend.app.models.student import Student
            from backend.app.models.subject import Subject
            from backend.app.models.attendance_record import AttendanceRecord
            from backend.app.models.study_plan import (
                StudentStudyPlan,
                StudyTask,
                StudyPlanNotification,
                SubjectSyllabusTopic,
            )

            uid = uuid.uuid4().hex[:6]
            student = Student(
                student_id=f"STU_{uid}",
                name=f"Adaptive Test Student {uid}",
                email=f"stu_{uid}@university.edu",
                department="Computer Science",
                semester=5,
                is_active=True,
            )
            db.session.add(student)

            subj1 = Subject(
                subject_code=f"CS_{uid}1",
                subject_name="AI and Machine Learning",
                department="CSE",
                semester=5,
                faculty_name="Dr. Turing",
                is_active=True,
            )
            subj2 = Subject(
                subject_code=f"CS_{uid}2",
                subject_name="Data Structures and Algorithms",
                department="CSE",
                semester=5,
                faculty_name="Dr. Knuth",
                is_active=True,
            )
            db.session.add_all([subj1, subj2])
            db.session.commit()

            yield {
                "student_id": student.id,
                "student_code": student.student_id,
                "subj1_id": subj1.id,
                "subj1_code": subj1.subject_code,
                "subj2_id": subj2.id,
                "subj2_code": subj2.subject_code,
            }

            # Cleanup
            StudyPlanNotification.query.filter_by(student_id=student.id).delete()
            StudyTask.query.filter_by(student_id=student.id).delete()
            StudentStudyPlan.query.filter_by(student_id=student.id).delete()
            AttendanceRecord.query.filter_by(student_id=student.id).delete()
            SubjectSyllabusTopic.query.filter(SubjectSyllabusTopic.subject_id.in_([subj1.id, subj2.id])).delete()
            Subject.query.filter(Subject.id.in_([subj1.id, subj2.id])).delete()
            Student.query.filter_by(id=student.id).delete()
            db.session.commit()

    def test_identify_affected_topic_for_missed_session(self, app, setup_student_and_subjects):
        from backend.app.modules.study_planner.service import identify_affected_topic_for_missed_session

        info = setup_student_and_subjects
        with app.app_context():
            # First missed class should map to Lecture #1
            topic1 = identify_affected_topic_for_missed_session(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                session_date="2026-11-09",
            )
            assert topic1 is not None
            assert "Supervised Learning" in topic1["topic_name"]
            assert topic1["difficulty"] in ["Easy", "Medium", "Hard"]

            # Second missed class should advance to Lecture #2
            topic2 = identify_affected_topic_for_missed_session(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                session_date="2026-11-10",
            )
            assert topic2 is not None
            assert "Linear" in topic2["topic_name"] or "Regression" in topic2["topic_name"]

    def test_handle_student_missed_class_creates_task_notification_and_reschedules(self, app, setup_student_and_subjects):
        from backend.app.modules.study_planner.service import handle_student_missed_class
        from backend.app.models.study_plan import StudyTask, StudentStudyPlan, StudyPlanNotification

        info = setup_student_and_subjects
        with app.app_context():
            result = handle_student_missed_class(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                session_date="2026-11-09",
                session_slot="09:00-10:00",
            )
            assert result["success"] is True
            assert result["new_task_created"] is True
            assert result["task"]["topic_name"] is not None

            # Verify StudyTask in DB
            task = StudyTask.query.filter_by(student_id=info["student_id"]).first()
            assert task is not None
            assert task.status == "pending"
            assert task.source == "missed_class"
            assert task.missed_session_slot == "09:00-10:00"

            # Verify StudentStudyPlan
            plan = StudentStudyPlan.query.filter_by(student_id=info["student_id"]).first()
            assert plan is not None
            assert plan.missed_classes_count >= 1
            assert plan.original_plan_json is not None
            assert plan.revised_plan_json is not None

            # Verify StudyPlanNotification
            notif = StudyPlanNotification.query.filter_by(student_id=info["student_id"]).first()
            assert notif is not None
            assert "missed" in notif.message.lower()

    def test_attendance_hook_triggers_automatic_study_plan_adaptation(self, app, setup_student_and_subjects):
        from backend.app.modules.attendance.service import record_attendance
        from backend.app.models.study_plan import StudentStudyPlan, StudyTask

        info = setup_student_and_subjects
        with app.app_context():
            # Mark attendance as absent
            rec = record_attendance(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                status="absent",
                session_slot="10:00-11:00",
                session_date="2026-11-10",
            )
            assert rec is not None
            assert rec.status == "absent"

            # Verify that record_attendance triggered handle_student_missed_class
            plan = StudentStudyPlan.query.filter_by(student_id=info["student_id"]).first()
            assert plan is not None
            assert plan.missed_classes_count >= 1

            tasks = StudyTask.query.filter_by(student_id=info["student_id"], status="pending").all()
            assert len(tasks) >= 1

    def test_low_attendance_subject_prioritization_boost(self, app, setup_student_and_subjects):
        from backend.app.modules.study_planner.service import (
            simulate_missed_class_for_student,
            get_student_full_plan_details,
        )

        info = setup_student_and_subjects
        with app.app_context():
            # Student misses 2 classes in Subject 1 (AI & ML)
            simulate_missed_class_for_student(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                session_date="2026-11-08",
                session_slot="09:00-10:00",
            )
            simulate_missed_class_for_student(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                session_date="2026-11-09",
                session_slot="10:00-11:00",
            )

            details = get_student_full_plan_details(info["student_id"])
            revised = details["revised_plan"]
            ranked = revised["ranked_subjects"]

            # Subject 1 should have Low Attendance flag and High priority
            s1_info = next(s for s in ranked if s["subject_code"] == info["subj1_code"])
            assert s1_info["is_at_risk_attendance"] is True
            assert s1_info["priority_level"] == "High"
            assert s1_info["pending_missed_topics_count"] >= 1

    def test_timetable_non_overlapping_and_break_insertion(self, app, setup_student_and_subjects):
        from backend.app.modules.study_planner.service import (
            simulate_missed_class_for_student,
            get_student_full_plan_details,
        )

        info = setup_student_and_subjects
        with app.app_context():
            simulate_missed_class_for_student(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                session_date="2026-11-09",
                session_slot="11:15-12:15",
            )

            details = get_student_full_plan_details(info["student_id"])
            timetable = details["revised_plan"]["timetable"]

            # Verify non-overlapping chronological order
            prev_end = None
            study_sessions = 0
            break_sessions = 0
            has_recovery = False

            for item in timetable:
                st = datetime.strptime(item["start_time"], "%H:%M")
                et = datetime.strptime(item["end_time"], "%H:%M")
                assert et > st, "Session end must be strictly after start"

                if prev_end:
                    assert st >= prev_end, f"Session starts ({item['start_time']}) before previous ended ({prev_end.strftime('%H:%M')})"
                prev_end = et

                if item["type"] == "study":
                    study_sessions += 1
                    if item.get("is_recovery_session"):
                        has_recovery = True
                elif item["type"] == "break":
                    break_sessions += 1

            assert study_sessions >= 1
            assert break_sessions >= 1
            assert has_recovery is True, "Expected at least one recovery session for missed class"

    def test_task_completion_and_reopen_workflow(self, app, setup_student_and_subjects):
        from backend.app.modules.study_planner.service import (
            simulate_missed_class_for_student,
            mark_study_task_status,
            get_student_full_plan_details,
        )

        info = setup_student_and_subjects
        with app.app_context():
            sim = simulate_missed_class_for_student(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                session_date="2026-11-09",
                session_slot="14:00-15:00",
            )
            task_id = sim["workflow_result"]["task"]["id"]

            # Mark complete
            completed = mark_study_task_status(task_id, student_id=info["student_id"], new_status="completed")
            assert completed["status"] == "completed"

            details = get_student_full_plan_details(info["student_id"])
            assert any(t["id"] == task_id for t in details["completed_tasks"])
            assert not any(t["id"] == task_id for t in details["pending_tasks"])

            # Reopen
            reopened = mark_study_task_status(task_id, student_id=info["student_id"], new_status="pending")
            assert reopened["status"] == "pending"

            details2 = get_student_full_plan_details(info["student_id"])
            assert any(t["id"] == task_id for t in details2["pending_tasks"])

    def test_original_baseline_vs_revised_plan_diff(self, app, setup_student_and_subjects):
        from backend.app.modules.study_planner.service import (
            simulate_missed_class_for_student,
            get_student_full_plan_details,
        )

        info = setup_student_and_subjects
        with app.app_context():
            simulate_missed_class_for_student(
                student_id=info["student_id"],
                subject_id=info["subj1_id"],
                session_date="2026-11-09",
                session_slot="15:00-16:00",
            )

            details = get_student_full_plan_details(info["student_id"])
            assert "original_plan" in details
            assert "revised_plan" in details
            assert "diff" in details

            diff = details["diff"]
            assert "priority_shifts" in diff
            assert "recovery_sessions_added" in diff
            assert len(diff["recovery_sessions_added"]) >= 1


# ── 8. Attendance-Aware API Routes Tests ───────────────────────────────────

class TestAttendanceAwarePlannerAPI:
    """Verify REST API routes for students, plans, tasks, and simulation."""

    def test_get_planner_students_endpoint(self, client):
        res = client.get("/api/study-planner/students")
        assert res.status_code == 200
        body = res.get_json()
        assert body["status"] == "success"
        assert isinstance(body["data"], list)

    def test_simulate_missed_class_and_get_plan_endpoint(self, client, app):
        import uuid
        with app.app_context():
            from backend.app.models.student import Student
            from backend.app.models.subject import Subject

            uid = uuid.uuid4().hex[:6]
            student = Student(student_id=f"API_{uid}", name=f"API Student {uid}", is_active=True)
            subj = Subject(subject_code=f"AP_{uid}", subject_name="Machine Learning", department="CSE", semester=5, is_active=True)
            db.session.add_all([student, subj])
            db.session.commit()
            stu_id = student.id
            sub_id = subj.id

        # POST /simulate-missed-class
        sim_payload = {
            "student_id": stu_id,
            "subject_id": sub_id,
            "session_date": "2026-11-09",
            "session_slot": "09:00-10:00",
        }
        res_sim = client.post(
            "/api/study-planner/simulate-missed-class",
            data=json.dumps(sim_payload),
            content_type="application/json",
        )
        assert res_sim.status_code == 201
        sim_data = res_sim.get_json()["data"]
        assert sim_data["success"] is True

        # GET /plan/<student_id>
        res_plan = client.get(f"/api/study-planner/plan/{stu_id}")
        assert res_plan.status_code == 200
        plan_data = res_plan.get_json()["data"]
        assert plan_data["student_id"] == stu_id
        assert plan_data["missed_classes_count"] >= 1
        assert len(plan_data["pending_tasks"]) >= 1

        task_id = plan_data["pending_tasks"][0]["id"]

        # POST /tasks/<id>/complete
        res_comp = client.post(
            f"/api/study-planner/tasks/{task_id}/complete",
            data=json.dumps({"student_id": stu_id}),
            content_type="application/json",
        )
        assert res_comp.status_code == 200
        assert res_comp.get_json()["data"]["status"] == "completed"

        # POST /tasks/<id>/reopen
        res_reopen = client.post(
            f"/api/study-planner/tasks/{task_id}/reopen",
            data=json.dumps({"student_id": stu_id}),
            content_type="application/json",
        )
        assert res_reopen.status_code == 200
        assert res_reopen.get_json()["data"]["status"] == "pending"

        # POST /adjust/<student_id>
        res_adj = client.post(
            f"/api/study-planner/adjust/{stu_id}",
            data=json.dumps({"reason": "Test manual adjustment"}),
            content_type="application/json",
        )
        assert res_adj.status_code == 200

        # GET /dashboard-summary
        res_dash = client.get(f"/api/study-planner/dashboard-summary?student_id={stu_id}")
        assert res_dash.status_code == 200
        dash_data = res_dash.get_json()["data"]
        assert dash_data["has_active_plan"] is True
        assert dash_data["student_id"] == stu_id



# ── 9. Complete End-to-End Workflow: Automatic Makeup Study Scheduling ──────

class TestAutomaticMakeupStudySchedulingScenario:
    """
    Test the complete automatic makeup scheduling lifecycle:
    1. Select student with existing timetable.
    2. Mark absent for a DBMS lecture on "SQL Joins".
    3. Verify "SQL Joins" becomes a pending makeup topic.
    4. Verify existing timetable is adjusted to include "SQL Joins".
    5. Verify other study sessions remain unchanged wherever possible.
    6. Mark "SQL Joins" as completed.
    7. Verify makeup task is completed and timetable remains valid.
    """

    def test_complete_makeup_study_scheduling_lifecycle(self, client, app):
        import uuid
        with app.app_context():
            from backend.app.models.student import Student
            from backend.app.models.subject import Subject
            from backend.app.models.study_plan import StudentStudyPlan, StudyTask
            from backend.app.modules.attendance.service import record_attendance
            from backend.app.modules.study_planner.service import get_student_full_plan_details

            uid = uuid.uuid4().hex[:6]
            student = Student(student_id=f"MK_{uid}", name=f"Test Student {uid}", is_active=True)
            dbms_subj = Subject(
                subject_code=f"DB_{uid}",
                subject_name="Database Management Systems",
                department="CSE",
                semester=5,
                is_active=True,
            )
            ai_subj = Subject(
                subject_code=f"AI_{uid}",
                subject_name="Artificial Intelligence",
                department="CSE",
                semester=5,
                is_active=True,
            )
            db.session.add_all([student, dbms_subj, ai_subj])
            db.session.commit()

            stu_id = student.id
            dbms_id = dbms_subj.id
            ai_id = ai_subj.id
            dbms_code = dbms_subj.subject_code
            ai_code = ai_subj.subject_code

            # Step 1: Establish student with an existing study timetable
            # (DBMS in Session 1, AI in Session 2)
            plan = StudentStudyPlan(
                student_id=stu_id,
                daily_study_hours=3.0,
                session_duration=45,
                break_duration=10,
                start_time="09:00",
                end_time="12:00",
            )
            initial_timetable = [
                {
                    "type": "study",
                    "session_number": 1,
                    "subject_code": dbms_code,
                    "subject_name": "Database Management Systems",
                    "priority_level": "Medium",
                    "start_time": "09:00",
                    "end_time": "09:45",
                    "duration_minutes": 45,
                    "focus_topic": "Relational Data Model",
                    "is_recovery_session": False,
                    "is_makeup_session": False,
                },
                {
                    "type": "break",
                    "session_number": None,
                    "subject_code": None,
                    "subject_name": "Cognitive Rest Break",
                    "priority_level": None,
                    "start_time": "09:45",
                    "end_time": "09:55",
                    "duration_minutes": 10,
                },
                {
                    "type": "study",
                    "session_number": 2,
                    "subject_code": ai_code,
                    "subject_name": "Artificial Intelligence",
                    "priority_level": "High",
                    "start_time": "09:55",
                    "end_time": "10:40",
                    "duration_minutes": 45,
                    "focus_topic": "Neural Networks",
                    "is_recovery_session": False,
                    "is_makeup_session": False,
                },
            ]
            plan.original_plan_json = json.dumps({"timetable": initial_timetable})
            plan.revised_plan_json = json.dumps({"timetable": initial_timetable})
            db.session.add(plan)
            db.session.commit()

            # Record baseline initial state for AI session
            initial_ai_session = initial_timetable[2]

            # Step 2: Mark absent for a DBMS lecture on "SQL Joins"
            # Using record_attendance which triggers the attendance hook
            record_attendance(
                student_id=stu_id,
                subject_id=dbms_id,
                session_date="2026-11-09",
                session_slot="10:00-11:00",
                status="absent",
                topic_name="SQL Joins",
            )

            # Step 3: Verify "SQL Joins" becomes a pending makeup topic
            plan_details = get_student_full_plan_details(stu_id)
            pending_tasks = plan_details["pending_tasks"]
            assert len(pending_tasks) >= 1
            makeup_task = next((t for t in pending_tasks if "SQL Joins" in t["topic_name"]), None)
            assert makeup_task is not None, "SQL Joins task must be in pending tasks"
            assert makeup_task["status"] == "pending"

            # Step 4: Verify existing timetable is adjusted to include "SQL Joins" as makeup session
            revised_plan = plan_details["revised_plan"]
            revised_timetable = revised_plan["timetable"]
            makeup_slot = next((s for s in revised_timetable if s.get("focus_topic") == "SQL Joins"), None)
            assert makeup_slot is not None, "Timetable must include a slot for SQL Joins"
            assert makeup_slot["is_makeup_session"] is True
            assert makeup_slot["is_recovery_session"] is True
            assert makeup_slot["subject_code"] == dbms_code

            # Notification check
            latest_notif = plan_details["notifications"][0]
            assert "DBMS" in latest_notif["message"] or "Database" in latest_notif["message"]
            assert "SQL Joins" in latest_notif["message"]

            # Step 5: Verify other study sessions remain unchanged wherever possible
            # Check Session 2 (AI)
            ai_slot = next((s for s in revised_timetable if s.get("subject_code") == ai_code), None)
            assert ai_slot is not None, "AI session must be preserved"
            assert ai_slot["focus_topic"] == initial_ai_session["focus_topic"]
            assert ai_slot["start_time"] == initial_ai_session["start_time"]
            assert ai_slot["end_time"] == initial_ai_session["end_time"]
            assert ai_slot["duration_minutes"] == initial_ai_session["duration_minutes"]
            assert ai_slot["is_makeup_session"] is False

            # Non-overlapping verification
            for i in range(len(revised_timetable) - 1):
                cur_end = revised_timetable[i]["end_time"]
                next_start = revised_timetable[i + 1]["start_time"]
                assert cur_end <= next_start, f"Sessions {i} and {i+1} must not overlap ({cur_end} <= {next_start})"

            # Step 6: Mark "SQL Joins" as completed
            from backend.app.modules.study_planner.service import mark_study_task_status
            comp_result = mark_study_task_status(
                task_id=makeup_task["id"],
                student_id=stu_id,
                new_status="completed",
            )
            assert comp_result["success"] is True

            # Step 7: Verify makeup task is completed and timetable remains valid
            updated_details = get_student_full_plan_details(stu_id)
            updated_pending = updated_details["pending_tasks"]
            updated_completed = updated_details["completed_tasks"]
            assert not any(t["id"] == makeup_task["id"] for t in updated_pending)
            assert any(t["id"] == makeup_task["id"] for t in updated_completed)

            final_timetable = updated_details["revised_plan"]["timetable"]
            assert len(final_timetable) >= 1
            # AI slot still intact
            final_ai_slot = next((s for s in final_timetable if s.get("subject_code") == ai_code), None)
            assert final_ai_slot is not None
            assert final_ai_slot["start_time"] == initial_ai_session["start_time"]
