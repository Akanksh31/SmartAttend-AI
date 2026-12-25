"""
Attendance Prediction Service  —  Feature 6 (Modules 9–13)
===========================================================
Calculates real attendance analytics, shortage recovery requirements,
what-if future attendance simulations, and end-of-semester risk forecasts
based on actual database attendance records.
"""

from __future__ import annotations

import datetime
import os
import sys
from sqlalchemy import func

# Ensure project root is available in sys.path
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from ...config.database import db
from ...models.attendance_record import AttendanceRecord
from ...models.student import Student
from ...models.subject import Subject
from ...utils.logger import get_logger

log = get_logger(__name__)

# Minimum attendance threshold required by university / institution
REQUIRED_ATTENDANCE_PERCENTAGE = 75.0

_predictor = None
_predictor_mtime = 0.0


def get_predictor(reload: bool = False):
    """
    Singleton accessor for the Logistic Regression AttendancePredictor.
    Loads pre-trained weights if the saved JSON file exists, and reloads
    automatically if the model file is updated on disk.
    """
    global _predictor, _predictor_mtime
    from cv_ml.prediction_models.attendance_predictor import (
        AttendancePredictor,
        DEFAULT_MODEL_PATH,
    )
    current_mtime = os.path.getmtime(DEFAULT_MODEL_PATH) if os.path.exists(DEFAULT_MODEL_PATH) else 0.0
    if _predictor is None or reload or current_mtime != _predictor_mtime:
        _predictor = AttendancePredictor()
        if os.path.exists(DEFAULT_MODEL_PATH):
            _predictor.load(DEFAULT_MODEL_PATH)
        _predictor_mtime = current_mtime
    return _predictor


def resolve_student(student_identifier: int | str) -> Student:
    """
    Look up an active student by institutional student_id (e.g. '1RUA25CSE0037')
    or integer primary key.
    """
    if student_identifier is None:
        raise ValueError("student_id is required.")

    student_str = str(student_identifier).strip()
    if not student_str:
        raise ValueError("student_id cannot be empty.")

    # Try lookup by institutional student_id string first
    student = Student.query.filter_by(student_id=student_str, is_active=True).first()
    if not student and student_str.isdigit():
        # Fall back to database primary key integer
        student = Student.query.filter_by(id=int(student_str), is_active=True).first()

    if not student:
        raise LookupError(f"Student '{student_identifier}' not found or inactive.")
    return student


def resolve_subject(subject_identifier: int | str) -> Subject:
    """
    Look up an active subject by subject_code (e.g. 'CS2227') or integer primary key.
    """
    if subject_identifier is None:
        raise ValueError("subject_id is required.")

    subject_str = str(subject_identifier).strip()
    if not subject_str:
        raise ValueError("subject_id cannot be empty.")

    subject = None
    if subject_str.isdigit():
        subject = Subject.query.filter_by(id=int(subject_str), is_active=True).first()

    if not subject:
        subject = Subject.query.filter_by(
            subject_code=subject_str.upper(), is_active=True
        ).first()

    if not subject:
        raise LookupError(f"Subject '{subject_identifier}' not found or inactive.")
    return subject


def calculate_metrics(
    attended: int,
    total_conducted: int,
    planned_classes: int = 0,
    required_pct: float = REQUIRED_ATTENDANCE_PERCENTAGE,
) -> dict:
    """
    Core mathematical calculations for attendance percentage, risk levels,
    consecutive classes required to reach 75%, and classes that can be safely missed.

    Formulas:
    ---------
    1. Current Attendance:
       pct = (attended / total_conducted) * 100

    2. Minimum Consecutive Classes Needed (k) to reach 75%:
       (attended + k) / (total_conducted + k) >= 0.75
       ==> 4 * (attended + k) >= 3 * (total_conducted + k)
       ==> k >= 3 * total_conducted - 4 * attended
       ==> k = max(0, 3 * total_conducted - 4 * attended)

    3. Classes Student Can Safely Miss (m) while staying >= 75%:
       attended / (total_conducted + m) >= 0.75
       ==> m <= (4 * attended - 3 * total_conducted) / 3
       ==> m = max(0, floor((4 * attended - 3 * total_conducted) / 3))

    4. Semester Feasibility (when planned_classes is known):
       remaining = planned_classes - total_conducted
       max_achievable = (attended + remaining) / planned_classes * 100
       If max_achievable < 75.0, reaching 75% is mathematically impossible.
    """
    if total_conducted <= 0:
        return {
            "current_percentage": 0.0,
            "has_data": False,
            "risk_level": "no_data",
            "risk_label": "No Classes Held",
            "badge_color": "secondary",
            "classes_needed_for_75": 0,
            "classes_can_afford_to_miss": 0,
            "is_mathematically_possible": True,
            "remaining_classes": planned_classes if planned_classes > 0 else None,
            "max_achievable_percentage": 100.0 if planned_classes > 0 else None,
            "explanation": "No classes have been conducted yet for this subject.",
        }

    current_pct = round((attended / total_conducted) * 100, 1)

    # Risk level classification
    if current_pct >= required_pct:
        risk_level = "low"
        risk_label = "Safe"
        badge_color = "success"
    elif current_pct >= 65.0:
        risk_level = "medium"
        risk_label = "Shortage Warning"
        badge_color = "warning"
    else:
        risk_level = "high"
        risk_label = "Critical Shortage"
        badge_color = "danger"

    # Consecutive classes needed / can afford to miss
    if current_pct >= required_pct:
        classes_needed = 0
        can_miss = int(max(0, (4 * attended - 3 * total_conducted) // 3))
    else:
        classes_needed = int(max(0, 3 * total_conducted - 4 * attended))
        can_miss = 0

    # Semester limit check if planned_classes is configured
    is_possible = True
    remaining_classes = None
    max_achievable_pct = None

    if planned_classes > 0 and planned_classes >= total_conducted:
        remaining_classes = planned_classes - total_conducted
        max_possible_attended = attended + remaining_classes
        max_achievable_pct = round((max_possible_attended / planned_classes) * 100, 1)

        if max_achievable_pct < required_pct or classes_needed > remaining_classes:
            is_possible = False
            explanation = (
                f"Mathematically impossible to reach {required_pct}% this semester. "
                f"Even with 100% attendance in all {remaining_classes} remaining class(es), "
                f"your maximum possible attendance will be {max_achievable_pct}%."
            )
        elif classes_needed > 0:
            explanation = (
                f"Attendance is currently {current_pct}% ({risk_label}). "
                f"You must attend the next {classes_needed} consecutive class(es) "
                f"(out of {remaining_classes} remaining) to reach {required_pct}%."
            )
        elif can_miss > 0:
            explanation = (
                f"Attendance is safe at {current_pct}%. You can miss up to {can_miss} "
                f"class(es) without falling below {required_pct}%."
            )
        else:
            explanation = (
                f"Attendance is at {current_pct}%. You are right on the {required_pct}% "
                f"threshold; any absence will cause a shortage."
            )
    else:
        # No planned semester ceiling set
        if classes_needed > 0:
            explanation = (
                f"Attendance is currently {current_pct}% ({risk_label}). "
                f"You must attend the next {classes_needed} consecutive class(es) "
                f"without absence to reach {required_pct}%."
            )
        elif can_miss > 0:
            explanation = (
                f"Attendance is safe at {current_pct}%. You can safely miss up to "
                f"{can_miss} class(es) without falling below {required_pct}%."
            )
        else:
            explanation = (
                f"Attendance is at {current_pct}%. You are right on the {required_pct}% "
                f"boundary; attending future classes will increase your buffer."
            )

    return {
        "current_percentage": current_pct,
        "has_data": True,
        "risk_level": risk_level,
        "risk_label": risk_label,
        "badge_color": badge_color,
        "classes_needed_for_75": classes_needed,
        "classes_can_afford_to_miss": can_miss,
        "is_mathematically_possible": is_possible,
        "remaining_classes": remaining_classes,
        "max_achievable_percentage": max_achievable_pct,
        "explanation": explanation,
    }


def predict_attendance(student_id: int | str, subject_id: int | str) -> dict:
    """
    Calculate and return comprehensive attendance analytics and end-of-semester
    projection for one student and subject.
    """
    student = resolve_student(student_id)
    subject = resolve_subject(subject_id)

    # Fetch all records for this student and subject
    student_records = (
        AttendanceRecord.query.filter_by(
            student_id=student.id, subject_id=subject.id
        )
        .order_by(
            AttendanceRecord.session_date.asc(),
            AttendanceRecord.session_slot.asc(),
        )
        .all()
    )

    # Count distinct sessions conducted for this subject across all students
    distinct_sessions = (
        db.session.query(
            AttendanceRecord.session_date, AttendanceRecord.session_slot
        )
        .filter_by(subject_id=subject.id)
        .distinct()
        .all()
    )

    # Build map of student's recorded sessions: (date, slot) -> AttendanceRecord
    student_rec_map = {
        (r.session_date, r.session_slot): r
        for r in student_records
    }

    # Complete timeline of all sessions conducted for this subject
    all_sessions_set = set(distinct_sessions).union(student_rec_map.keys())
    sorted_sessions = sorted(
        all_sessions_set,
        key=lambda s: (s[0], str(s[1]))
    )

    # Build unified session timeline for this student:
    # If the student was recorded, use their status (present/late/absent).
    # If a session was conducted for the subject but the student has no record,
    # the student was absent for that session.
    full_session_records = []
    for s_date, s_slot in sorted_sessions:
        if (s_date, s_slot) in student_rec_map:
            rec = student_rec_map[(s_date, s_slot)]
            status = rec.status.lower() if rec.status else "present"
        else:
            status = "absent"

        full_session_records.append({
            "session_date": s_date,
            "session_slot": s_slot,
            "status": status,
        })

    total_conducted = len(full_session_records)
    present_count = sum(1 for s in full_session_records if s["status"] == "present")
    late_count    = sum(1 for s in full_session_records if s["status"] == "late")
    absent_count  = sum(1 for s in full_session_records if s["status"] == "absent")
    attended_count = present_count + late_count

    planned_classes = subject.total_classes or 0

    metrics = calculate_metrics(
        attended=attended_count,
        total_conducted=total_conducted,
        planned_classes=planned_classes,
    )

    # Build chronological cumulative trend points for the chart
    trend = []
    cum_att = 0
    for i, s in enumerate(full_session_records, start=1):
        if s["status"] in ("present", "late"):
            cum_att += 1
        pct = round((cum_att / i) * 100, 1)
        trend.append({
            "class_number": i,
            "session_date": s["session_date"].strftime("%Y-%m-%d"),
            "session_slot": s["session_slot"],
            "status": s["status"],
            "cumulative_percentage": pct,
        })

    # Build subject-wise breakdown for all active subjects for this student
    all_subjects = (
        Subject.query.filter_by(is_active=True)
        .order_by(Subject.subject_code.asc())
        .all()
    )
    subject_wise = []
    for sub in all_subjects:
        sub_recs = AttendanceRecord.query.filter_by(
            student_id=student.id, subject_id=sub.id
        ).all()
        sub_distinct = (
            db.session.query(
                AttendanceRecord.session_date, AttendanceRecord.session_slot
            )
            .filter_by(subject_id=sub.id)
            .distinct()
            .all()
        )
        sub_conducted = max(len(sub_distinct), len(sub_recs))
        sub_attended  = sum(1 for r in sub_recs if r.status in ("present", "late"))
        sub_metrics   = calculate_metrics(
            attended=sub_attended,
            total_conducted=sub_conducted,
            planned_classes=sub.total_classes or 0,
        )
        subject_wise.append({
            "subject_id": sub.id,
            "subject_code": sub.subject_code,
            "subject_name": sub.subject_name,
            "total_conducted": sub_conducted,
            "attended_classes": sub_attended,
            "current_percentage": sub_metrics["current_percentage"],
            "predicted_percentage": sub_metrics["current_percentage"],
            "risk_level": sub_metrics["risk_level"],
            "risk_label": sub_metrics["risk_label"],
            "classes_needed": sub_metrics["classes_needed_for_75"],
            "can_miss": sub_metrics["classes_can_afford_to_miss"],
            "is_possible": sub_metrics["is_mathematically_possible"],
        })

    # ML Feature Extraction & Prediction (Feature 6 Module 14)
    from cv_ml.prediction_models.feature_engineering import build_features, FEATURE_NAMES
    predictor = get_predictor()

    if total_conducted == 0:
        ml_res = {
            "model_available": predictor.is_trained,
            "status": "no_data",
            "message": "No classes have been conducted yet for this subject. ML forecast standby.",
            "input_features": {name: 0.0 for name in FEATURE_NAMES},
        }
    else:
        formatted_recs = [
            {"session_date": s["session_date"], "session_slot": s["session_slot"], "status": s["status"]}
            for s in full_session_records
        ]
        try:
            feat_vec = build_features(
                student_records=formatted_recs,
                total_classes=planned_classes or 40,
            )
            ml_res = predictor.predict_from_features(feat_vec)
        except Exception as exc:
            log.warning("ML feature extraction or prediction failed: %s", exc)
            ml_res = {
                "model_available": False,
                "status": "error",
                "message": f"ML prediction error: {str(exc)}",
            }

    return {
        "student": {
            "id": student.id,
            "student_id": student.student_id,
            "name": student.name,
            "department": student.department,
            "semester": student.semester,
        },
        "subject": {
            "id": subject.id,
            "subject_code": subject.subject_code,
            "subject_name": subject.subject_name,
            "total_classes": planned_classes,
        },
        "attended_classes": attended_count,
        "present_count": present_count,
        "late_count": late_count,
        "absent_count": absent_count,
        "total_conducted": total_conducted,
        "current_percentage": metrics["current_percentage"],
        "predicted_percentage": metrics["current_percentage"],
        "risk_level": metrics["risk_level"],
        "risk_label": metrics["risk_label"],
        "classes_needed_for_75": metrics["classes_needed_for_75"],
        "classes_can_afford_to_miss": metrics["classes_can_afford_to_miss"],
        "is_mathematically_possible": metrics["is_mathematically_possible"],
        "remaining_classes": metrics["remaining_classes"],
        "max_achievable_percentage": metrics["max_achievable_percentage"],
        "explanation": metrics["explanation"],
        "trend": trend,
        "subject_wise": subject_wise,
        "ml_prediction": ml_res,
    }


def what_if_prediction(
    student_id: int | str,
    subject_id: int | str,
    extra_classes: int = 0,
    missed_classes: int = 0,
) -> dict:
    """
    Simulate attendance percentage if the student attends `extra_classes`
    and/or misses `missed_classes` in future sessions.
    """
    student = resolve_student(student_id)
    subject = resolve_subject(subject_id)

    if extra_classes < 0 or missed_classes < 0:
        raise ValueError("extra_classes and missed_classes must be non-negative integers.")

    # Current stats
    student_records = AttendanceRecord.query.filter_by(
        student_id=student.id, subject_id=subject.id
    ).all()
    distinct_sessions = (
        db.session.query(
            AttendanceRecord.session_date, AttendanceRecord.session_slot
        )
        .filter_by(subject_id=subject.id)
        .distinct()
        .all()
    )
    conducted = max(len(distinct_sessions), len(student_records))
    attended = sum(1 for r in student_records if r.status in ("present", "late"))

    cur_metrics = calculate_metrics(
        attended=attended,
        total_conducted=conducted,
        planned_classes=subject.total_classes or 0,
    )

    # Simulated future
    new_attended  = attended + extra_classes
    new_conducted = conducted + extra_classes + missed_classes
    new_metrics   = calculate_metrics(
        attended=new_attended,
        total_conducted=new_conducted,
        planned_classes=subject.total_classes or 0,
    )

    diff_pct = round(new_metrics["current_percentage"] - cur_metrics["current_percentage"], 1)

    if extra_classes > 0 and missed_classes == 0:
        action_msg = (
            f"Attending {extra_classes} more class(es) without absence "
            f"will change attendance from {cur_metrics['current_percentage']}% to "
            f"{new_metrics['current_percentage']}% ({'+' if diff_pct >= 0 else ''}{diff_pct}%)."
        )
    elif missed_classes > 0 and extra_classes == 0:
        action_msg = (
            f"Missing {missed_classes} upcoming class(es) "
            f"will drop attendance from {cur_metrics['current_percentage']}% to "
            f"{new_metrics['current_percentage']}% ({diff_pct}%)."
        )
    else:
        action_msg = (
            f"Attending {extra_classes} and missing {missed_classes} class(es) "
            f"will result in {new_metrics['current_percentage']}% ({'+' if diff_pct >= 0 else ''}{diff_pct}%)."
        )

    if new_metrics["current_percentage"] >= REQUIRED_ATTENDANCE_PERCENTAGE:
        status_msg = f"{action_msg} This keeps the student in the Safe zone."
    elif new_metrics["classes_needed_for_75"] > 0:
        status_msg = (
            f"{action_msg} The student will still need {new_metrics['classes_needed_for_75']} "
            f"more consecutive class(es) to reach {REQUIRED_ATTENDANCE_PERCENTAGE}%."
        )
    else:
        status_msg = action_msg

    return {
        "student_id": student.student_id,
        "subject_id": subject.id,
        "subject_code": subject.subject_code,
        "current_attended": attended,
        "current_conducted": conducted,
        "current_percentage": cur_metrics["current_percentage"],
        "extra_classes_attended": extra_classes,
        "extra_classes_missed": missed_classes,
        "projected_attended": new_attended,
        "projected_conducted": new_conducted,
        "predicted_percentage": new_metrics["current_percentage"],
        "change_percentage": diff_pct,
        "new_risk_level": new_metrics["risk_level"],
        "new_risk_label": new_metrics["risk_label"],
        "new_classes_needed_for_75": new_metrics["classes_needed_for_75"],
        "message": status_msg,
    }


def train_model(subject_id: int | None = None) -> dict:
    """
    Inspect training data readiness for the ML model (Phase 3).
    Reports honest dataset evaluation without generating fake data.
    """
    total_records = AttendanceRecord.query.count()
    total_students = Student.query.filter_by(is_active=True).count()
    total_subjects = Subject.query.filter_by(is_active=True).count()

    # A genuine statistical ML classifier requires completed semester histories
    # (typically at least 50–100 student semester records with binary outcome label y in {0, 1})
    min_required_records = 50
    has_sufficient_data = total_records >= min_required_records

    predictor = get_predictor(reload=True)
    is_trained = predictor.is_trained

    # Also check if training CSV exists
    data_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../../cv_ml/training_data")
    )
    csv_path = os.path.join(data_dir, "attendance_training_data.csv")
    has_csv = os.path.exists(csv_path)

    if is_trained:
        msg = f"Logistic Regression model ({predictor.model_version}) is active and trained."
    else:
        msg = (
            "Attendance calculator is active. ML model training requires "
            f"at least {min_required_records} historical records (currently {total_records} in DB). "
            "Continue using the analytical calculator until semester records accumulate."
        )

    return {
        "is_trained": is_trained,
        "model_version": predictor.model_version,
        "has_sufficient_data": has_sufficient_data,
        "training_csv_present": has_csv,
        "total_attendance_records": total_records,
        "active_students": total_students,
        "active_subjects": total_subjects,
        "minimum_required_records": min_required_records,
        "calculator_status": "active",
        "evaluation_metrics": predictor.evaluation_metrics_ if is_trained else {},
        "message": msg,
    }
