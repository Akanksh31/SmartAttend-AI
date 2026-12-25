"""
Subjects Service
================
Business logic for subject management.

Public API
----------
  create_subject(data)            -> Subject
  get_all_subjects()              -> list[dict]
  get_subject_by_code(code)       -> Subject
  delete_subject(code)            -> None   (soft-delete)
"""

from ...config.database import db
from ...models.subject import Subject
from ...utils.logger import get_logger

log = get_logger(__name__)

# Departments accepted by the system (mirrors the HTML <select> options)
VALID_DEPARTMENTS = {
    "Computer Science",
    "Information Technology",
    "Electronics",
    "Mechanical",
    "Civil",
}


def create_subject(data: dict) -> Subject:
    """
    Validate and persist a new subject.

    Parameters
    ----------
    data : dict
        Required keys : subject_code, subject_name, department, semester
        Optional keys : faculty_name

    Returns
    -------
    Subject  – the newly committed ORM object.

    Raises
    ------
    ValueError  – on missing/invalid fields or duplicate subject_code.
    """
    # ── Required field validation ──────────────────────────────────
    code  = (data.get("subject_code") or "").strip().upper()
    name  = (data.get("subject_name") or "").strip()
    dept  = (data.get("department")   or "").strip()
    sem   = (data.get("semester")     or "")

    if not code:
        raise ValueError("subject_code is required.")
    if len(code) < 2 or len(code) > 20:
        raise ValueError("subject_code must be between 2 and 20 characters.")
    if not name:
        raise ValueError("subject_name is required.")
    if not dept:
        raise ValueError("department is required.")
    if dept not in VALID_DEPARTMENTS:
        raise ValueError(
            f"Invalid department '{dept}'. "
            f"Choose from: {', '.join(sorted(VALID_DEPARTMENTS))}."
        )

    try:
        sem_int = int(sem)
    except (ValueError, TypeError):
        raise ValueError("semester must be a number between 1 and 8.")
    if sem_int < 1 or sem_int > 8:
        raise ValueError("semester must be between 1 and 8.")

    # ── Duplicate check ────────────────────────────────────────────
    if Subject.query.filter_by(subject_code=code).first():
        raise ValueError(f"Subject code '{code}' is already registered.")

    # ── Persist ────────────────────────────────────────────────────
    subject = Subject(
        subject_code=(data.get("subject_code") or "").strip().upper(),
        subject_name=name,
        department=dept,
        semester=sem_int,
        faculty_name=(data.get("faculty_name") or "").strip() or None,
    )
    db.session.add(subject)
    db.session.commit()
    log.info("Subject created: %s – %s", subject.subject_code, subject.subject_name)
    return subject


def get_all_subjects() -> list[dict]:
    """Return all active subjects, ordered by department then semester."""
    subjects = (
        Subject.query
        .filter_by(is_active=True)
        .order_by(Subject.department, Subject.semester, Subject.subject_code)
        .all()
    )
    return [s.to_dict() for s in subjects]


def get_subject_by_code(subject_code: str) -> Subject:
    """
    Fetch a single active subject by its code.

    Raises
    ------
    LookupError  – if no active subject with that code exists.
    """
    subject = Subject.query.filter_by(
        subject_code=subject_code.strip().upper(), is_active=True
    ).first()
    if not subject:
        raise LookupError(f"Subject '{subject_code}' not found.")
    return subject


def delete_subject(subject_code: str) -> None:
    """
    Soft-delete a subject (sets is_active = False).

    Raises
    ------
    LookupError  – if no active subject with that code exists.
    """
    subject = get_subject_by_code(subject_code)
    subject.is_active = False
    db.session.commit()
    log.info("Subject soft-deleted: %s", subject_code)
