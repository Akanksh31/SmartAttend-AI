"""
Prediction API routes  —  Feature 6
====================================
Mounted at /api/prediction

Endpoints:
  GET    /api/prediction/predict      — Calculate attendance %, risk, recovery & trend
  GET    /api/prediction/what-if      — What-if simulation for attending/missing classes
  GET    /api/prediction/options      — Active students and subjects for dropdowns
  POST   /api/prediction/train        — Model readiness / dataset evaluation
"""

from __future__ import annotations

from flask import Blueprint, request
from ..utils.response import success, error
from ..modules.prediction.service import (
    predict_attendance,
    what_if_prediction,
    train_model,
)

prediction_bp = Blueprint("prediction", __name__)


@prediction_bp.route("/predict", methods=["GET"])
def predict():
    """
    Calculate attendance percentage, risk classification, classes needed to reach 75%,
    and chronological trend for a student and subject.

    Query params:
      student_id : int or str  (e.g. "1RUA25CSE0037" or 1)
      subject_id : int or str  (e.g. "CS2227" or 1)
    """
    student_id = request.args.get("student_id")
    subject_id = request.args.get("subject_id")

    if not student_id or not subject_id:
        return error("student_id and subject_id query parameters are required.", 400)

    try:
        data = predict_attendance(student_id=student_id, subject_id=subject_id)
        return success(data=data, message="Attendance calculation completed.")
    except LookupError as exc:
        return error(str(exc), 404)
    except ValueError as exc:
        return error(str(exc), 400)
    except Exception as exc:
        return error("An unexpected error occurred during prediction.", 500, details=str(exc))


@prediction_bp.route("/what-if", methods=["GET"])
def what_if():
    """
    Simulate future attendance percentage based on extra classes attended or missed.

    Query params:
      student_id     : int or str (required)
      subject_id     : int or str (required)
      extra_classes  : int (optional, default 0, attended classes)
      missed_classes : int (optional, default 0, missed classes)
    """
    student_id = request.args.get("student_id")
    subject_id = request.args.get("subject_id")
    extra_str  = request.args.get("extra_classes", "0")
    missed_str = request.args.get("missed_classes", "0")

    if not student_id or not subject_id:
        return error("student_id and subject_id query parameters are required.", 400)

    try:
        extra_classes = int(extra_str)
        missed_classes = int(missed_str)
    except ValueError:
        return error("extra_classes and missed_classes must be valid integers.", 400)

    if extra_classes < 0 or missed_classes < 0:
        return error("extra_classes and missed_classes cannot be negative.", 400)

    try:
        data = what_if_prediction(
            student_id=student_id,
            subject_id=subject_id,
            extra_classes=extra_classes,
            missed_classes=missed_classes,
        )
        return success(data=data, message="What-if simulation completed.")
    except LookupError as exc:
        return error(str(exc), 404)
    except ValueError as exc:
        return error(str(exc), 400)
    except Exception as exc:
        return error("An unexpected error occurred during what-if calculation.", 500, details=str(exc))


@prediction_bp.route("/options", methods=["GET"])
def options():
    """
    Return active students and subjects to populate dropdown selectors on the frontend.
    """
    from ..models.student import Student
    from ..models.subject import Subject

    students = (
        Student.query.filter_by(is_active=True)
        .order_by(Student.student_id.asc())
        .all()
    )
    subjects = (
        Subject.query.filter_by(is_active=True)
        .order_by(Subject.subject_code.asc())
        .all()
    )

    return success(data={
        "students": [
            {"id": s.id, "student_id": s.student_id, "name": s.name}
            for s in students
        ],
        "subjects": [
            {"id": sub.id, "subject_code": sub.subject_code, "subject_name": sub.subject_name}
            for sub in subjects
        ],
    })


@prediction_bp.route("/train", methods=["POST"])
def train():
    """
    Assess dataset readiness and model training status.
    """
    subject_id = request.args.get("subject_id")
    data = train_model(subject_id=subject_id)
    return success(data=data, message="Training assessment completed.")
