"""
Subject API Routes
==================
All endpoints are mounted under /api/subjects

  POST   /                     — create a new subject
  GET    /                     — list all active subjects
  GET    /<subject_code>        — get one subject by code
  DELETE /<subject_code>        — soft-delete a subject
"""

from flask import Blueprint, request, current_app
from ..utils.response import success, error
from ..modules.subjects.service import (
    create_subject,
    get_all_subjects,
    get_subject_by_code,
    delete_subject,
)

subjects_bp = Blueprint("subjects", __name__)


# ── POST /api/subjects/ ───────────────────────────────────────────────────

@subjects_bp.route("", methods=["POST"])
@subjects_bp.route("/", methods=["POST"])
def create():
    """
    Create a new subject.

    Accepts JSON  { subject_code, subject_name, department, semester,
                    faculty_name? }
    or form-encoded data with the same field names.

    Returns 201 with the new subject on success.
    Returns 400 for validation errors or duplicate subject_code.
    """
    # Accept both JSON and form-encoded bodies
    if request.is_json:
        data = request.get_json(silent=True) or {}
    else:
        data = {
            "subject_code": request.form.get("subject_code", ""),
            "subject_name": request.form.get("subject_name", ""),
            "department":   request.form.get("department",   ""),
            "semester":     request.form.get("semester",     ""),
            "faculty_name": request.form.get("faculty_name", ""),
        }

    try:
        subject = create_subject(data)
        return success(
            data=subject.to_dict(),
            message=f"Subject '{subject.subject_code}' created successfully.",
            status_code=201,
        )
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Unexpected error creating subject")
        return error("Could not create subject.", status_code=500, details=str(exc))


# ── GET /api/subjects/ ────────────────────────────────────────────────────

@subjects_bp.route("", methods=["GET"])
@subjects_bp.route("/", methods=["GET"])
def list_subjects():
    """
    Return all active subjects ordered by department → semester → code.

    Returns 200 with a list of subject objects.
    """
    try:
        subjects = get_all_subjects()
        return success(data=subjects, message=f"{len(subjects)} subject(s) found.")
    except Exception as exc:
        current_app.logger.exception("Error fetching subjects")
        return error("Could not retrieve subjects.", status_code=500, details=str(exc))


# ── GET /api/subjects/<subject_code> ──────────────────────────────────────

@subjects_bp.route("/<string:subject_code>", methods=["GET"])
def get_subject(subject_code):
    """
    Return a single subject by its code (case-insensitive).

    Returns 200 with the subject object.
    Returns 404 if not found.
    """
    try:
        subject = get_subject_by_code(subject_code)
        return success(data=subject.to_dict())
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception("Error fetching subject %s", subject_code)
        return error("Could not retrieve subject.", status_code=500, details=str(exc))


# ── DELETE /api/subjects/<subject_code> ───────────────────────────────────

@subjects_bp.route("/<string:subject_code>", methods=["DELETE"])
def remove_subject(subject_code):
    """
    Soft-delete a subject (sets is_active = False).

    Returns 200 on success.
    Returns 404 if not found.
    """
    try:
        delete_subject(subject_code)
        return success(message=f"Subject '{subject_code.upper()}' removed.")
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception("Error deleting subject %s", subject_code)
        return error("Could not delete subject.", status_code=500, details=str(exc))
