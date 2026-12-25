"""
Registration Service  —  Module 1
==================================
Handles all student registration business logic:
  - Saving uploaded photo to disk
  - Creating / querying / deleting student records in MySQL

Face embedding generation is intentionally NOT called here yet;
that belongs to Module 2.
"""

import os
import uuid
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage

from ...config.database import db
from ...models.student import Student
from ...utils.logger import get_logger

log = get_logger(__name__)

# Allowed photo extensions
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


def _allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def _save_photo(photo_file: FileStorage, upload_folder: str, student_id: str) -> str:
    """
    Save the uploaded photo to disk.

    Filename pattern:  <student_id>_<uuid4>.<ext>
    Returns the relative path stored in the DB, e.g.
        "uploads/student_photos/CS2021001_3f2a….jpg"
    """
    os.makedirs(upload_folder, exist_ok=True)

    ext = secure_filename(photo_file.filename).rsplit(".", 1)[1].lower()
    filename = f"{secure_filename(student_id)}_{uuid.uuid4().hex}.{ext}"
    abs_path = os.path.join(upload_folder, filename)
    photo_file.save(abs_path)

    # Store a path relative to the project root so it stays portable
    rel_path = os.path.join("uploads", "student_photos", filename)
    return rel_path


# ── Public API ─────────────────────────────────────────────────────────────

def register_student(data: dict, photo_file: FileStorage | None,
                     upload_folder: str) -> Student:
    """
    Create a new student record.

    Parameters
    ----------
    data : dict
        Required keys : student_id, name
        Optional keys : email, phone, department, semester
    photo_file : FileStorage | None
        Uploaded photo (multipart/form-data).  May be None.
    upload_folder : str
        Absolute path to the uploads directory (from app.config).

    Returns
    -------
    Student
        The newly created and committed ORM object.

    Raises
    ------
    ValueError
        If student_id or name is missing, or duplicates are found.
    """
    # ── Validate required fields ───────────────────────────────────
    student_id = (data.get("student_id") or "").strip()
    name       = (data.get("name") or "").strip()

    if not student_id:
        raise ValueError("student_id is required.")
    if not name:
        raise ValueError("name is required.")
    if len(student_id) < 3 or len(student_id) > 20:
        raise ValueError("student_id must be between 3 and 20 characters.")

    # ── Duplicate checks ───────────────────────────────────────────
    if Student.query.filter_by(student_id=student_id).first():
        raise ValueError(f"Student ID '{student_id}' is already registered.")

    email = (data.get("email") or "").strip() or None
    if email and Student.query.filter_by(email=email).first():
        raise ValueError(f"Email '{email}' is already registered.")

    # ── Photo upload ───────────────────────────────────────────────
    photo_path = None
    if photo_file and photo_file.filename:
        if not _allowed_file(photo_file.filename):
            raise ValueError(
                "Invalid file type. Allowed: jpg, jpeg, png, webp."
            )
        photo_path = _save_photo(photo_file, upload_folder, student_id)
        log.info("Photo saved: %s", photo_path)

    # ── Persist ────────────────────────────────────────────────────
    student = Student(
        student_id=student_id,
        name=name,
        email=email,
        phone=(data.get("phone") or "").strip() or None,
        department=(data.get("department") or "").strip() or None,
        semester=int(data["semester"]) if data.get("semester") else None,
        photo_path=photo_path,
    )
    db.session.add(student)
    db.session.commit()
    log.info("Student registered: %s (%s)", student_id, name)
    return student


def get_all_students() -> list[dict]:
    """Return all active students, newest first."""
    students = (
        Student.query
        .filter_by(is_active=True)
        .order_by(Student.created_at.desc())
        .all()
    )
    return [s.to_dict() for s in students]


def get_student_by_id(student_id: str) -> Student:
    """
    Fetch a single active student by institutional ID.

    Raises
    ------
    LookupError
        If no active student with that ID exists.
    """
    student = Student.query.filter_by(
        student_id=student_id, is_active=True
    ).first()
    if not student:
        raise LookupError(f"Student '{student_id}' not found.")
    return student


def delete_student(student_id: str) -> None:
    """
    Soft-delete a student (sets is_active = False).

    Raises
    ------
    LookupError
        If no active student with that ID exists.
    """
    student = get_student_by_id(student_id)
    student.is_active = False
    db.session.commit()
    log.info("Student soft-deleted: %s", student_id)
