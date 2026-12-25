"""
Analytics API routes  —  Feature 5
===================================
Endpoints (all under /api/analytics):
  GET    /overview        — overall KPI summary, weekly trend, distribution, and recent activity
  GET    /subject/<id>    — subject-level per-student summary
  GET    /at-risk         — list of students below 75% attendance
  GET    /trend           — chronological attendance trend points
"""

from __future__ import annotations

from flask import Blueprint, request, current_app
from ..utils.response import success, error
from ..modules.analytics.service import (
    get_overall_analytics,
    get_subject_analytics,
    get_at_risk_students,
    get_attendance_trend,
)

analytics_bp = Blueprint("analytics", __name__)


@analytics_bp.route("/overview", methods=["GET"])
def overview():
    """
    Return overall KPI metrics, weekly trend, attendance distribution,
    and recent activity stream.

    Query params (optional):
      department : str
      semester   : int
      subject_id : int
    """
    dept = request.args.get("department")
    sem = request.args.get("semester")
    sub_id = request.args.get("subject_id")

    try:
        data = get_overall_analytics(department=dept, semester=sem, subject_id=sub_id)
        return success(data=data, message="Overview analytics retrieved.")
    except Exception as exc:
        current_app.logger.exception("Error in /api/analytics/overview: %s", exc)
        return error("Could not fetch overview analytics.", 500, details=str(exc))


@analytics_bp.route("/subject/<int:subject_id>", methods=["GET"])
def subject_analytics(subject_id: int):
    """
    Return per-student attendance summary for a single subject.
    """
    try:
        data = get_subject_analytics(subject_id)
        return success(data=data, message="Subject analytics retrieved.")
    except LookupError as exc:
        return error(str(exc), 404)
    except Exception as exc:
        current_app.logger.exception("Error in /api/analytics/subject: %s", exc)
        return error("Could not fetch subject analytics.", 500, details=str(exc))


@analytics_bp.route("/at-risk", methods=["GET"])
def at_risk():
    """
    Return students whose attendance is below the threshold (default 75%).

    Query params (optional):
      threshold  : float (default 75.0)
      department : str
      semester   : int
    """
    thresh_str = request.args.get("threshold", "75.0")
    try:
        threshold = float(thresh_str)
    except (ValueError, TypeError):
        threshold = 75.0

    dept = request.args.get("department")
    sem = request.args.get("semester")

    try:
        data = get_at_risk_students(threshold=threshold, department=dept, semester=sem)
        return success(data=data, message=f"{len(data)} at-risk student(s) found.")
    except Exception as exc:
        current_app.logger.exception("Error in /api/analytics/at-risk: %s", exc)
        return error("Could not fetch at-risk students.", 500, details=str(exc))


@analytics_bp.route("/trend", methods=["GET"])
def trend():
    """
    Return day-by-day attendance data points for trend charts.

    Query params (optional):
      subject_id : int
      student_id : int
      days       : int (default 14)
    """
    sub_id = request.args.get("subject_id")
    stu_id = request.args.get("student_id")
    days_str = request.args.get("days", "14")
    try:
        days = int(days_str)
    except (ValueError, TypeError):
        days = 14

    try:
        data = get_attendance_trend(subject_id=sub_id, student_id=stu_id, days=days)
        return success(data=data, message="Trend data retrieved.")
    except Exception as exc:
        current_app.logger.exception("Error in /api/analytics/trend: %s", exc)
        return error("Could not fetch attendance trend.", 500, details=str(exc))
