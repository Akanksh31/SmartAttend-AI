"""
Registration API Routes  —  Module 1
======================================
All endpoints are mounted under /api/registration

  POST   /register            — register a new student (multipart/form-data)
  GET    /students            — list all active students
  GET    /students/<id>       — get one student by institutional ID
  DELETE /students/<id>       — soft-delete a student
"""

import os

from flask import Blueprint, request, current_app
from ..utils.response import success, error
from ..modules.registration.service import (
    register_student,
    get_all_students,
    get_student_by_id,
    delete_student,
)

registration_bp = Blueprint("registration", __name__)


# ── POST /api/registration/register ───────────────────────────────────────

@registration_bp.route("/register", methods=["POST"])
def register():
    """
    Register a new student.

    Accepts multipart/form-data with:
      student_id  (required)
      name        (required)
      photo       (optional, image file)
      email       (optional)
      phone       (optional)
      department  (optional)
      semester    (optional, integer)

    Returns 201 with the new student record on success.
    Returns 400 for validation errors (missing fields, duplicates).

    If a photo is supplied and a face is detected in it, an embedding is
    generated automatically so the student is immediately recognisable
    during attendance sessions.  If no face is found in the photo the
    student is still registered — the embedding can be added later via
    POST /api/face/register-embedding.
    """
    data = {
        "student_id": request.form.get("student_id", ""),
        "name":       request.form.get("name", ""),
        "email":      request.form.get("email", ""),
        "phone":      request.form.get("phone", ""),
        "department": request.form.get("department", ""),
        "semester":   request.form.get("semester", ""),
    }
    photo_file    = request.files.get("photo")
    upload_folder = current_app.config["UPLOAD_FOLDER"]

    try:
        student = register_student(data, photo_file, upload_folder)
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Unexpected error during registration")
        return error("Registration failed due to a server error.",
                     status_code=500, details=str(exc))

    # ── Auto-generate face embedding if a photo was provided ─────────────
    embedding_note = None
    if student.photo_path:
        try:
            from ..modules.face_recognition.service import generate_embedding
            from ..config.database import db

            project_root = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../../")
            )
            abs_photo = os.path.join(project_root, student.photo_path)
            npy_abs   = generate_embedding(student.student_id, abs_photo)
            rel_npy   = os.path.relpath(npy_abs, project_root)
            student.embedding_path = rel_npy
            db.session.commit()
            current_app.logger.info(
                "Embedding auto-generated for new student %s → %s",
                student.student_id, rel_npy,
            )
            embedding_note = "Face embedding generated successfully."
        except ValueError as exc:
            # No face in the photo — not a fatal error for registration
            embedding_note = (
                f"Registered without face embedding: {exc} "
                "Use POST /api/face/register-embedding after uploading "
                "a clearer photo."
            )
            current_app.logger.warning(
                "Could not generate embedding for %s: %s",
                student.student_id, exc,
            )
        except Exception as exc:
            embedding_note = (
                "Student registered but face embedding could not be "
                "generated automatically. "
                "Use POST /api/face/register-embedding to add it."
            )
            current_app.logger.warning(
                "Embedding generation failed for %s: %s",
                student.student_id, exc,
            )

    result = student.to_dict()
    if embedding_note:
        result["embedding_note"] = embedding_note

    return success(
        data=result,
        message=f"Student '{student.student_id}' registered successfully.",
        status_code=201,
    )


# ── GET /api/registration/students ───────────────────────────────────────

@registration_bp.route("/students", methods=["GET"])
def list_students():
    """
    Return all active students, newest first.

    Returns 200 with a list of student objects.
    """
    try:
        students = get_all_students()
        return success(data=students, message=f"{len(students)} student(s) found.")
    except Exception as exc:
        current_app.logger.exception("Error fetching students")
        return error("Could not retrieve students.", status_code=500, details=str(exc))


# ── GET /api/registration/students/<student_id> ───────────────────────────

@registration_bp.route("/students/<string:student_id>", methods=["GET"])
def get_student(student_id):
    """
    Return a single student by institutional ID (e.g. CS2021001).

    Returns 200 with the student object.
    Returns 404 if not found.
    """
    try:
        student = get_student_by_id(student_id)
        return success(data=student.to_dict())
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception("Error fetching student %s", student_id)
        return error("Could not retrieve student.", status_code=500, details=str(exc))


# ── DELETE /api/registration/students/<student_id> ────────────────────────

@registration_bp.route("/students/<string:student_id>", methods=["DELETE"])
def remove_student(student_id):
    """
    Soft-delete a student (sets is_active = False).

    Returns 200 on success.
    Returns 404 if not found.
    """
    try:
        delete_student(student_id)
        return success(message=f"Student '{student_id}' removed.")
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception("Error deleting student %s", student_id)
        return error("Could not delete student.", status_code=500, details=str(exc))
