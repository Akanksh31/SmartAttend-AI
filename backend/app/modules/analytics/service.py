"""
Analytics Service  —  Feature 5 (Module 8)
===========================================
Computes live attendance analytics from the database:
  - Overall KPI summary (Total Students, Present Today, At-Risk Students, Active Subjects)
  - Weekly attendance trend (Mon-Sat attendance rates)
  - Attendance distribution (Safe >= 75%, Warning 50-74.9%, Critical < 50%)
  - Recent attendance activity stream
  - Subject-wise and at-risk student breakdowns
"""

from __future__ import annotations

import datetime
from sqlalchemy import distinct, func

from ...config.database import db
from ...models.student import Student
from ...models.subject import Subject
from ...models.attendance_record import AttendanceRecord
from ...utils.logger import get_logger

log = get_logger(__name__)


def get_overall_analytics(
    department: str | None = None,
    semester: int | str | None = None,
    subject_id: int | str | None = None,
) -> dict:
    """
    Return aggregated attendance stats and dashboard data across subjects.
    """
    today = datetime.date.today()

    # ── 1. Query active students with optional filters ───────────────
    stu_q = Student.query.filter_by(is_active=True)
    if department:
        stu_q = stu_q.filter_by(department=department)
    if semester:
        try:
            stu_q = stu_q.filter_by(semester=int(semester))
        except (ValueError, TypeError):
            pass

    students = stu_q.order_by(Student.student_id.asc()).all()
    total_students = len(students)
    student_ids = [s.id for s in students]

    # ── 2. Query active subjects with optional filters ───────────────
    sub_q = Subject.query.filter_by(is_active=True)
    if department:
        sub_q = sub_q.filter_by(department=department)
    if semester:
        try:
            sub_q = sub_q.filter_by(semester=int(semester))
        except (ValueError, TypeError):
            pass
    if subject_id:
        try:
            sub_q = sub_q.filter_by(id=int(subject_id))
        except (ValueError, TypeError):
            pass

    subjects = sub_q.order_by(Subject.subject_code.asc()).all()
    total_subjects = len(subjects)
    subject_ids = [sub.id for sub in subjects]

    # ── 3. Present Today (distinct active students with present/late) ─
    if student_ids and subject_ids:
        present_today_count = (
            db.session.query(distinct(AttendanceRecord.student_id))
            .filter(
                AttendanceRecord.session_date == today,
                AttendanceRecord.status.in_(["present", "late"]),
                AttendanceRecord.student_id.in_(student_ids),
                AttendanceRecord.subject_id.in_(subject_ids),
            )
            .count()
        )
    else:
        present_today_count = 0

    # ── 4. Student Attendance Distribution & At-Risk Counts ──────────
    # Precompute distinct sessions conducted for each subject
    subject_sessions = {}
    for sub in subjects:
        distinct_count = (
            db.session.query(AttendanceRecord.session_date, AttendanceRecord.session_slot)
            .filter_by(subject_id=sub.id)
            .distinct()
            .count()
        )
        subject_sessions[sub.id] = distinct_count

    safe_count = 0
    warning_count = 0
    critical_count = 0
    at_risk_count = 0

    if total_students > 0 and subject_ids:
        for s in students:
            # Determine relevant subjects for this student (matching dept/sem or records)
            s_recs = AttendanceRecord.query.filter_by(student_id=s.id).all()
            rec_sub_ids = {r.subject_id for r in s_recs}
            matching_subs = [
                sub for sub in subjects
                if (
                    (not s.department or not sub.department or s.department == sub.department)
                    and (not s.semester or not sub.semester or s.semester == sub.semester)
                ) or (sub.id in rec_sub_ids)
            ]

            attended_classes = sum(
                1 for r in s_recs
                if r.subject_id in subject_ids and r.status in ("present", "late")
            )
            total_conducted = sum(subject_sessions.get(sub.id, 0) for sub in matching_subs)

            if total_conducted == 0:
                # No classes conducted yet for student's subjects -> safe
                safe_count += 1
            else:
                pct = (attended_classes / total_conducted) * 100.0
                if pct >= 75.0:
                    safe_count += 1
                elif pct >= 50.0:
                    warning_count += 1
                    at_risk_count += 1
                else:
                    critical_count += 1
                    at_risk_count += 1

    # ── 5. Weekly Attendance Trend (Mon to Sat of current week) ──────
    start_of_week = today - datetime.timedelta(days=today.weekday())  # Monday
    week_days = [start_of_week + datetime.timedelta(days=i) for i in range(6)]
    weekly_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    weekly_trend_data = []

    for d in week_days:
        if not student_ids or not subject_ids or total_students == 0:
            weekly_trend_data.append(0.0)
            continue

        # Count distinct students present on date d
        present_on_day = (
            db.session.query(distinct(AttendanceRecord.student_id))
            .filter(
                AttendanceRecord.session_date == d,
                AttendanceRecord.status.in_(["present", "late"]),
                AttendanceRecord.student_id.in_(student_ids),
                AttendanceRecord.subject_id.in_(subject_ids),
            )
            .count()
        )
        day_pct = round((present_on_day / total_students) * 100.0, 1)
        weekly_trend_data.append(day_pct)

    # ── 6. Recent Attendance Activity Stream ─────────────────────────
    recent_query = AttendanceRecord.query
    if student_ids:
        recent_query = recent_query.filter(AttendanceRecord.student_id.in_(student_ids))
    if subject_ids:
        recent_query = recent_query.filter(AttendanceRecord.subject_id.in_(subject_ids))

    recent_records = (
        recent_query.order_by(
            AttendanceRecord.session_date.desc(),
            AttendanceRecord.marked_at.desc(),
            AttendanceRecord.id.desc(),
        )
        .limit(10)
        .all()
    )

    recent_activity = []
    for r in recent_records:
        stu = r.student
        sub = r.subject
        recent_activity.append({
            "id": r.id,
            "student_id": stu.student_id if stu else f"STU-{r.student_id}",
            "student_name": stu.name if stu else "Unknown",
            "subject_code": sub.subject_code if sub else "—",
            "subject_name": sub.subject_name if sub else "—",
            "session_date": r.session_date.strftime("%Y-%m-%d"),
            "session_slot": r.session_slot,
            "time": r.marked_at.strftime("%H:%M:%S") if r.marked_at else "—",
            "confidence": round(r.confidence * 100.0, 1) if r.confidence is not None else None,
            "status": r.status,
            "is_spoofed": bool(r.is_spoofed),
        })

    # ── 7. Subject-wise Summary (for Analytics page chart) ───────────
    subject_wise = []
    for sub in subjects:
        sub_recs = AttendanceRecord.query.filter_by(subject_id=sub.id).all()
        conducted = subject_sessions.get(sub.id, 0)
        attended = sum(1 for r in sub_recs if r.status in ("present", "late"))
        total_possible = conducted * total_students if (conducted and total_students) else 0
        avg_pct = round((attended / total_possible) * 100.0, 1) if total_possible > 0 else 0.0

        subject_wise.append({
            "subject_id": sub.id,
            "subject": sub.subject_code,
            "subject_code": sub.subject_code,
            "subject_name": sub.subject_name,
            "department": sub.department,
            "semester": sub.semester,
            "avg": avg_pct,
            "conducted_classes": conducted,
            "total_classes": sub.total_classes or 0,
        })

    return {
        "kpis": {
            "total_students": total_students,
            "present_today": present_today_count,
            "at_risk_students": at_risk_count,
            "active_subjects": total_subjects,
        },
        "weekly_trend": {
            "labels": weekly_labels,
            "data": weekly_trend_data,
        },
        "distribution": {
            "labels": ["≥75% (Safe)", "50–75% (Warning)", "<50% (Critical)"],
            "counts": [safe_count, warning_count, critical_count],
            "safe": safe_count,
            "warning": warning_count,
            "critical": critical_count,
        },
        "recent_activity": recent_activity,
        "subject_wise": subject_wise,
    }


def get_subject_analytics(subject_id: int) -> dict:
    """Return per-student attendance stats for one subject."""
    from ..attendance.service import get_attendance_summary
    return get_attendance_summary(subject_id)


def get_at_risk_students(
    threshold: float = 75.0,
    department: str | None = None,
    semester: int | str | None = None,
) -> list[dict]:
    """
    Return students whose attendance percentage is below `threshold`.
    """
    stu_q = Student.query.filter_by(is_active=True)
    if department:
        stu_q = stu_q.filter_by(department=department)
    if semester:
        try:
            stu_q = stu_q.filter_by(semester=int(semester))
        except (ValueError, TypeError):
            pass
    students = stu_q.order_by(Student.student_id.asc()).all()

    sub_q = Subject.query.filter_by(is_active=True)
    if department:
        sub_q = sub_q.filter_by(department=department)
    if semester:
        try:
            sub_q = sub_q.filter_by(semester=int(semester))
        except (ValueError, TypeError):
            pass
    subjects = sub_q.order_by(Subject.subject_code.asc()).all()

    at_risk_list = []
    for stu in students:
        for sub in subjects:
            # Check if student is relevant for this subject
            is_matching = (
                (not stu.department or not sub.department or stu.department == sub.department)
                and (not stu.semester or not sub.semester or stu.semester == sub.semester)
            )
            stu_recs = AttendanceRecord.query.filter_by(
                student_id=stu.id, subject_id=sub.id
            ).all()

            if not is_matching and not stu_recs:
                continue

            distinct_count = (
                db.session.query(AttendanceRecord.session_date, AttendanceRecord.session_slot)
                .filter_by(subject_id=sub.id)
                .distinct()
                .count()
            )
            if distinct_count == 0:
                continue

            attended = sum(1 for r in stu_recs if r.status in ("present", "late"))
            conducted = max(distinct_count, len(stu_recs))
            pct = round((attended / conducted) * 100.0, 1)

            if pct < threshold:
                classes_needed = max(0, 3 * conducted - 4 * attended)
                risk_tier = "Critical" if pct < 50.0 else "Warning"
                at_risk_list.append({
                    "student_id": stu.student_id,
                    "name": stu.name,
                    "subject": sub.subject_code,
                    "subject_name": sub.subject_name,
                    "percentage": pct,
                    "classes_needed": classes_needed,
                    "risk": risk_tier,
                })
    return at_risk_list


def get_attendance_trend(
    subject_id: int | str | None = None,
    student_id: int | str | None = None,
    days: int = 14,
) -> list[dict]:
    """
    Return day-by-day attendance data points for trend charts over the last `days` days.
    """
    today = datetime.date.today()
    start_date = today - datetime.timedelta(days=days - 1)

    query = AttendanceRecord.query.filter(AttendanceRecord.session_date >= start_date)
    if subject_id:
        try:
            query = query.filter_by(subject_id=int(subject_id))
        except (ValueError, TypeError):
            pass
    if student_id:
        try:
            query = query.filter_by(student_id=int(student_id))
        except (ValueError, TypeError):
            pass

    records = query.all()

    # Pre-populate all days in range
    daily_records: dict[datetime.date, list[AttendanceRecord]] = {
        start_date + datetime.timedelta(days=i): [] for i in range(days)
    }
    for r in records:
        if r.session_date in daily_records:
            daily_records[r.session_date].append(r)

    total_students = Student.query.filter_by(is_active=True).count() or 1

    trend = []
    for d in sorted(daily_records.keys()):
        day_recs = daily_records[d]
        attended = sum(1 for r in day_recs if r.status in ("present", "late"))
        if student_id:
            val = 100.0 if attended > 0 else 0.0
        elif total_students > 0 and attended > 0:
            val = round((attended / total_students) * 100.0, 1)
        else:
            val = 0.0

        trend.append({
            "date": d.strftime("%Y-%m-%d"),
            "value": val,
            "count": attended,
        })
    return trend
