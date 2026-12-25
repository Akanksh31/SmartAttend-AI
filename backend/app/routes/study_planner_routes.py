"""
AI Study Planner API Routes
===========================
Endpoints mounted under /api/study-planner:

  GET   /subjects                           — list active subjects from the database
  POST  /plan                               — generate multi-factor priority scores and timetable (standalone)
  GET   /students                           — list active students with attendance & plan statuses
  GET   /plan/<student_id>                  — get student's attendance-adaptive study plan, tasks & diff
  POST  /adjust/<student_id>                — trigger automatic adjustment for student
  POST  /tasks/<task_id>/complete           — mark a pending study task as completed
  POST  /tasks/<task_id>/reopen             — mark a study task as pending/reopened
  POST  /simulate-missed-class              — simulate a student missing a class and auto-adjust plan
  GET   /dashboard-summary                  — compact study planner summary for main dashboard
"""

from flask import Blueprint, request, current_app
from ..utils.response import success, error
from ..modules.subjects.service import get_all_subjects
from ..models.student import Student
from ..models.attendance_record import AttendanceRecord
from ..models.study_plan import StudentStudyPlan, StudyTask
from ..config.database import db
from ..modules.study_planner.service import (
    generate_full_study_plan,
    get_student_full_plan_details,
    adjust_student_study_plan,
    mark_study_task_status,
    simulate_missed_class_for_student,
    get_dashboard_study_planner_summary,
    get_student_attendance_summary_all_subjects,
)

study_planner_bp = Blueprint("study_planner", __name__)


# ── GET /api/study-planner/subjects ───────────────────────────────────────

@study_planner_bp.route("/subjects", methods=["GET"])
def get_planner_subjects():
    """
    Fetch all active subjects directly from the database for the study planner.
    Ensures newly created subjects appear immediately.
    """
    try:
        subjects = get_all_subjects()
        return success(
            data=subjects,
            message=f"{len(subjects)} active subject(s) retrieved for study planning.",
        )
    except Exception as exc:
        current_app.logger.exception("Error loading subjects for study planner")
        return error(
            "Could not retrieve subjects for study planner.",
            status_code=500,
            details=str(exc),
        )


# ── POST /api/study-planner/plan & /api/study-planner/generate ─────────────

@study_planner_bp.route("/plan", methods=["POST"])
@study_planner_bp.route("/generate", methods=["POST"])
def create_plan():
    """
    Generate an interpretable study priority ranking and daily timetable (standalone).
    """
    if not request.is_json:
        return error("Content-Type must be application/json.", status_code=400)

    data = request.get_json(silent=True)
    if not data:
        return error("Empty or invalid JSON body.", status_code=400)

    try:
        plan = generate_full_study_plan(data)
        return success(
            data=plan,
            message="Study plan and timetable generated successfully.",
            status_code=200,
        )
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Unexpected error in study planner service")
        return error(
            "Could not generate study plan.",
            status_code=500,
            details=str(exc),
        )


# ── GET /api/study-planner/students ───────────────────────────────────────

@study_planner_bp.route("/students", methods=["GET"])
def get_planner_students():
    """
    List all active students with their attendance overview, missed class counts,
    and adaptive study plan status.
    """
    try:
        students = Student.query.filter_by(is_active=True).order_by(Student.name.asc()).all()
        result = []

        for stu in students:
            att_summary = get_student_attendance_summary_all_subjects(stu.id)
            plan = StudentStudyPlan.query.filter_by(student_id=stu.id).first()
            pending_count = StudyTask.query.filter_by(student_id=stu.id, status="pending").count()

            total_cls = att_summary.get("total_classes", 0)
            overall_pct = att_summary.get("overall_attendance_pct")
            result.append({
                "id": stu.id,
                "student_id": stu.student_id,
                "name": stu.name,
                "email": stu.email,
                "department": getattr(stu, "department", "CSE"),
                "year": getattr(stu, "year", 3),
                "total_classes": total_cls,
                "attended_classes": att_summary.get("total_attended", 0),
                "missed_classes": att_summary.get("total_missed", 0),
                "attendance_percentage": overall_pct if total_cls > 0 else None,
                "has_active_plan": plan is not None,
                "missed_classes_count_recorded": att_summary.get("total_missed", 0),
                "pending_tasks_count": pending_count,
                "last_adjusted_at": plan.last_adjusted_at.isoformat() if plan and plan.last_adjusted_at else None,
                "has_low_attendance": (overall_pct is not None and overall_pct < 75.0),
            })

        return success(
            data=result,
            message=f"Retrieved {len(result)} student(s) for study planning.",
        )
    except Exception as exc:
        current_app.logger.exception("Error loading student overview for study planner")
        return error(
            "Could not retrieve students for study planner.",
            status_code=500,
            details=str(exc),
        )


# ── GET /api/study-planner/plan/<int:student_id> ──────────────────────────

@study_planner_bp.route("/plan/<int:student_id>", methods=["GET"])
def get_student_plan(student_id: int):
    """
    Retrieve a specific student's complete study plan:
    - Original baseline plan
    - Revised attendance-adjusted plan
    - Plan diff & change explanation
    - Pending and completed study tasks
    - Attendance-aware notifications
    """
    try:
        details = get_student_full_plan_details(student_id)
        return success(
            data=details,
            message=f"Study plan for {details['student_name']} retrieved successfully.",
        )
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception(f"Error retrieving study plan for student #{student_id}")
        return error(
            "Could not retrieve student study plan.",
            status_code=500,
            details=str(exc),
        )


# ── POST /api/study-planner/adjust/<int:student_id> ───────────────────────

@study_planner_bp.route("/adjust/<int:student_id>", methods=["POST"])
def adjust_plan(student_id: int):
    """
    Trigger automatic adjustment of the student's study plan based on their latest
    attendance records and pending missed topics.
    """
    try:
        body = request.get_json(silent=True) or {}
        reason = body.get("reason", "Manual adjustment request")
        schedule_params = body.get("schedule_params")

        res = adjust_student_study_plan(
            student_id=student_id,
            reason=reason,
            schedule_params=schedule_params,
        )
        return success(
            data=res,
            message="Study plan successfully adjusted for missed classes and low-attendance subjects.",
        )
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception(f"Error adjusting study plan for student #{student_id}")
        return error(
            "Could not adjust study plan.",
            status_code=500,
            details=str(exc),
        )


# ── POST /api/study-planner/tasks/<int:task_id>/complete ──────────────────

@study_planner_bp.route("/tasks/<int:task_id>/complete", methods=["POST"])
def complete_task(task_id: int):
    """
    Mark a pending study task as completed.
    """
    try:
        body = request.get_json(silent=True) or {}
        student_id = body.get("student_id")
        updated_task = mark_study_task_status(task_id=task_id, student_id=student_id, new_status="completed")
        return success(
            data=updated_task,
            message=f"Task '{updated_task['topic_name']}' marked as completed.",
        )
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception(f"Error completing study task #{task_id}")
        return error(
            "Could not update task status.",
            status_code=500,
            details=str(exc),
        )


# ── POST /api/study-planner/tasks/<int:task_id>/reopen ────────────────────

@study_planner_bp.route("/tasks/<int:task_id>/reopen", methods=["POST"])
def reopen_task(task_id: int):
    """
    Mark a completed study task back to pending.
    """
    try:
        body = request.get_json(silent=True) or {}
        student_id = body.get("student_id")
        updated_task = mark_study_task_status(task_id=task_id, student_id=student_id, new_status="pending")
        return success(
            data=updated_task,
            message=f"Task '{updated_task['topic_name']}' reopened as pending.",
        )
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception(f"Error reopening study task #{task_id}")
        return error(
            "Could not reopen task.",
            status_code=500,
            details=str(exc),
        )


# ── POST /api/study-planner/simulate-missed-class ─────────────────────────

@study_planner_bp.route("/simulate-missed-class", methods=["POST"])
def simulate_missed_class():
    """
    Simulate a student missing a class:
    1. Records an 'absent' attendance record.
    2. Identifies the missed syllabus topic.
    3. Adds it to pending study tasks.
    4. Automatically recalculates priorities and reschedules the study timetable.
    5. Creates an explanatory notification.
    """
    if not request.is_json:
        return error("Content-Type must be application/json.", status_code=400)

    data = request.get_json(silent=True) or {}
    student_id = data.get("student_id")
    if not student_id:
        return error("Field 'student_id' is required.", status_code=400)

    try:
        class_num = data.get("class_number")
        if class_num is not None:
            try:
                class_num = int(class_num)
            except (ValueError, TypeError):
                class_num = None

        sim_result = simulate_missed_class_for_student(
            student_id=int(student_id),
            subject_id=data.get("subject_id"),
            session_date=data.get("session_date"),
            session_slot=data.get("session_slot"),
            topic_name=data.get("topic_name"),
            class_number=class_num,
        )
        return success(
            data=sim_result,
            message="Missed class successfully simulated and study plan automatically updated.",
            status_code=201,
        )
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception("Error simulating missed class")
        return error(
            "Could not simulate missed class.",
            status_code=500,
            details=str(exc),
        )


# ── GET /api/study-planner/dashboard-summary ──────────────────────────────

@study_planner_bp.route("/dashboard-summary", methods=["GET"])
def get_dashboard_summary():
    """
    Provide compact study planner summary and attendance alert for the main dashboard.
    """
    try:
        student_id_param = request.args.get("student_id")
        student_id = int(student_id_param) if student_id_param else None

        summary = get_dashboard_study_planner_summary(student_id=student_id)
        return success(
            data=summary,
            message="Dashboard study planner summary retrieved.",
        )
    except Exception as exc:
        current_app.logger.exception("Error retrieving dashboard study planner summary")
        return error(
            "Could not retrieve dashboard study planner summary.",
            status_code=500,
            details=str(exc),
        )
