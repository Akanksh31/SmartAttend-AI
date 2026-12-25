"""
Attendance API Routes
=====================
All endpoints are mounted under /api/attendance

  GET    /session-setup              — subjects + students for the page dropdowns
  POST   /session/validate           — validate subject / date / slot before camera
  POST   /record                     — record one student's attendance (manual / CV)
  GET    /records                    — all records for a subject + date + slot
  GET    /summary/<subject_id>       — per-student counts and % for a subject
  POST   /mark                       — STUB: frame-based multi-face (Modules 2–4)
"""

from flask import Blueprint, request, current_app
from ..utils.response import success, error
from ..modules.attendance.service import (
    SessionValidationError,
    DuplicateAttendanceError,
    validate_session,
    record_attendance,
    correct_attendance_record,
    get_session_records,
    get_attendance_summary,
    get_student_all_subjects_attendance_summary,
    get_eligible_students_for_subject,
    finalize_attendance_session,
    mark_attendance_from_frame,
)
from ..modules.subjects.service import get_all_subjects
from ..modules.registration.service import get_all_students

attendance_bp = Blueprint("attendance", __name__)


# ── GET /api/attendance/session-setup ─────────────────────────────────────
# Called once when the Mark Attendance page loads.
# Returns the data both dropdowns need so the frontend makes only one request.

@attendance_bp.route("/session-setup", methods=["GET"])
def session_setup():
    """
    Return all active subjects and a lightweight student list.
    Enriched with syllabus topics and departmental/semester metadata.
    """
    try:
        subjects = get_all_subjects()          # already returns list[dict]
        students_full = get_all_students()     # list[dict] from registration

        from ..models.study_plan import SubjectSyllabusTopic
        for sub in subjects:
            topics = SubjectSyllabusTopic.query.filter_by(subject_id=sub["id"]).order_by(SubjectSyllabusTopic.lecture_order).all()
            sub["syllabus_topics"] = [
                {
                    "lecture_order": t.lecture_order,
                    "topic_name": t.topic_name,
                    "difficulty": t.difficulty,
                    "importance": t.importance,
                }
                for t in topics
            ]

        students = [
            {
                "id": s["id"],
                "student_id": s["student_id"],
                "name": s["name"],
                "department": s.get("department"),
                "semester": s.get("semester"),
            }
            for s in students_full
        ]
        return success(data={"subjects": subjects, "students": students})
    except Exception as exc:
        current_app.logger.exception("Error loading session setup data")
        return error("Could not load session setup data.",
                     status_code=500, details=str(exc))


# ── GET /api/attendance/eligible-students ──────────────────────────────────

@attendance_bp.route("/eligible-students", methods=["GET"])
def eligible_students():
    """
    Return all students eligible for a subject session.
    Query param: subject_id (int)
    """
    subject_id = request.args.get("subject_id")
    if not subject_id:
        return error("subject_id query param is required.", status_code=400)
    try:
        sub_id = int(subject_id)
        students = get_eligible_students_for_subject(sub_id)
        return success(data=students, message=f"{len(students)} eligible student(s) found.")
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception("Error getting eligible students")
        return error("Could not fetch eligible students.", status_code=500, details=str(exc))


# ── POST /api/attendance/session/finalize ─────────────────────────────────

@attendance_bp.route("/session/finalize", methods=["POST"])
def finalize_session():
    """
    Finalize an attendance session:
    Marks recognized students Present, remaining eligible students Absent.
    Automatically updates AI Study Planner with makeup tasks for missed classes.
    """
    data = request.get_json(silent=True) or {}
    subject_id = data.get("subject_id")
    session_date = data.get("session_date")
    session_slot = data.get("session_slot")
    records = data.get("records", [])
    lecture_number = data.get("lecture_number")
    topic_name = data.get("topic_name")

    if not subject_id or not session_date or not session_slot:
        return error("subject_id, session_date, and session_slot are required.", status_code=400)

    try:
        sub_id = int(subject_id)
        res = finalize_attendance_session(
            subject_id=sub_id,
            session_date=session_date,
            session_slot=session_slot,
            records=records,
            lecture_number=lecture_number,
            topic_name=topic_name,
        )
        return success(data=res, message="Attendance session finalized and synced successfully.")
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Error finalizing attendance session")
        return error("Could not finalize attendance session.", status_code=500, details=str(exc))


# ── POST /api/attendance/session/validate ─────────────────────────────────

@attendance_bp.route("/session/validate", methods=["POST"])
def validate_session_route():
    """
    Validate a proposed session before the camera starts.

    Body (JSON)
    -----------
    { "subject_id": int, "session_date": "YYYY-MM-DD",
      "session_slot": "09:00-10:00" }

    Returns 200 with subject details on success.
    Returns 400 on invalid inputs.
    """
    data = request.get_json(silent=True) or {}
    subject_id   = data.get("subject_id")
    session_date = data.get("session_date", "")
    session_slot = data.get("session_slot", "")

    # Coerce subject_id to int — it may arrive as a string from JSON
    try:
        subject_id = int(subject_id) if subject_id else None
    except (ValueError, TypeError):
        return error("subject_id must be an integer.", status_code=400)

    try:
        subject = validate_session(subject_id, session_date, session_slot)
        return success(
            data={
                "subject_id":   subject.id,
                "subject_code": subject.subject_code,
                "subject_name": subject.subject_name,
                "session_date": session_date,
                "session_slot": session_slot,
            },
            message="Session is valid. You may start the camera.",
        )
    except SessionValidationError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Error validating session")
        return error("Session validation failed.", status_code=500, details=str(exc))


# ── POST /api/attendance/record ───────────────────────────────────────────

@attendance_bp.route("/record", methods=["POST"])
def record():
    """
    Record attendance for one student in one session slot.

    Accepts JSON:
    {
      "student_id":   int,         -- DB primary key
      "subject_id":   int,         -- DB primary key
      "session_date": "YYYY-MM-DD",
      "session_slot": "09:00-10:00",
      "status":       "present" | "absent" | "late",   (default "present")
      "confidence":   float | null,
      "is_spoofed":   bool         (default false)
    }

    Returns 201 on success.
    Returns 400 on validation errors.
    Returns 409 on duplicate (already marked).
    """
    data = request.get_json(silent=True)
    if not data:
        return error("Request body must be JSON.", status_code=400)

    # Coerce numeric fields
    try:
        student_id = int(data.get("student_id") or 0) or None
        subject_id = int(data.get("subject_id") or 0) or None
    except (ValueError, TypeError):
        return error("student_id and subject_id must be integers.", status_code=400)

    confidence = data.get("confidence")
    try:
        confidence = float(confidence) if confidence is not None else None
    except (ValueError, TypeError):
        confidence = None

    allow_update = bool(data.get("allow_update", False))

    try:
        att = record_attendance(
            student_id=student_id,
            subject_id=subject_id,
            session_date=data.get("session_date", ""),
            session_slot=data.get("session_slot", ""),
            status=data.get("status", "present"),
            confidence=confidence,
            is_spoofed=bool(data.get("is_spoofed", False)),
            topic_name=data.get("topic_name"),
            class_number=data.get("class_number"),
            allow_update=allow_update,
        )
        return success(
            data={
                "record_id":   att.id,
                "student_id":  att.student_id,
                "subject_id":  att.subject_id,
                "session_date": str(att.session_date),
                "session_slot": att.session_slot,
                "status":      att.status,
                "confidence":  att.confidence,
                "is_spoofed":  att.is_spoofed,
                "marked_at":   att.marked_at.isoformat() if att.marked_at else None,
            },
            message="Attendance recorded.",
            status_code=200 if allow_update else 201,
        )
    except DuplicateAttendanceError as exc:
        return error(str(exc), status_code=409)
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Unexpected error recording attendance")
        return error("Could not record attendance.",
                     status_code=500, details=str(exc))


# ── PUT /api/attendance/records/<int:record_id> ───────────────────────────

@attendance_bp.route("/records/<int:record_id>", methods=["PUT"])
def update_record_by_id(record_id: int):
    """
    Correct or update an existing attendance record (e.g., absent -> present).
    Synchronizes automatically with the AI Study Planner.
    """
    data = request.get_json(silent=True) or {}
    new_status = data.get("status")
    if not new_status:
        return error("Field 'status' is required.", status_code=400)

    confidence = data.get("confidence")
    try:
        confidence = float(confidence) if confidence is not None else None
    except (ValueError, TypeError):
        confidence = None

    try:
        updated = correct_attendance_record(
            record_id=record_id,
            new_status=new_status,
            confidence=confidence,
            topic_name=data.get("topic_name"),
            class_number=data.get("class_number"),
        )
        return success(
            data={
                "record_id":    updated.id,
                "student_id":   updated.student_id,
                "subject_id":   updated.subject_id,
                "session_date": str(updated.session_date),
                "session_slot": updated.session_slot,
                "status":       updated.status,
                "confidence":   updated.confidence,
                "is_spoofed":   updated.is_spoofed,
                "marked_at":    updated.marked_at.isoformat() if updated.marked_at else None,
            },
            message=f"Attendance record {record_id} updated to '{updated.status}'.",
        )
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Error updating attendance record %s", record_id)
        return error("Could not update attendance record.", status_code=500, details=str(exc))


# ── PUT /api/attendance/record ────────────────────────────────────────────

@attendance_bp.route("/record", methods=["PUT"])
def update_or_upsert_record():
    """
    Update or upsert attendance record for a student slot.
    Always allows update if the record already exists.
    """
    data = request.get_json(silent=True) or {}
    try:
        student_id = int(data.get("student_id") or 0) or None
        subject_id = int(data.get("subject_id") or 0) or None
    except (ValueError, TypeError):
        return error("student_id and subject_id must be integers.", status_code=400)

    confidence = data.get("confidence")
    try:
        confidence = float(confidence) if confidence is not None else None
    except (ValueError, TypeError):
        confidence = None

    try:
        att = record_attendance(
            student_id=student_id,
            subject_id=subject_id,
            session_date=data.get("session_date", ""),
            session_slot=data.get("session_slot", ""),
            status=data.get("status", "present"),
            confidence=confidence,
            is_spoofed=bool(data.get("is_spoofed", False)),
            topic_name=data.get("topic_name"),
            class_number=data.get("class_number"),
            allow_update=True,
        )
        return success(
            data={
                "record_id":   att.id,
                "student_id":  att.student_id,
                "subject_id":  att.subject_id,
                "session_date": str(att.session_date),
                "session_slot": att.session_slot,
                "status":      att.status,
                "confidence":  att.confidence,
                "is_spoofed":  att.is_spoofed,
                "marked_at":   att.marked_at.isoformat() if att.marked_at else None,
            },
            message=f"Attendance record updated to '{att.status}'.",
        )
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Error upserting attendance record")
        return error("Could not update attendance record.", status_code=500, details=str(exc))


# ── GET /api/attendance/student/<int:student_id> ──────────────────────────

@attendance_bp.route("/student/<int:student_id>", methods=["GET"])
def student_attendance_summary(student_id: int):
    """
    Return all-subjects attendance summary and percentages for one student.
    Acts as the canonical attendance endpoint for the student.
    """
    try:
        data = get_student_all_subjects_attendance_summary(student_id)
        if not data.get("student"):
            return error(f"Student with id {student_id} not found.", status_code=404)
        return success(data=data)
    except Exception as exc:
        current_app.logger.exception("Error fetching attendance for student %s", student_id)
        return error("Could not fetch student attendance summary.", status_code=500, details=str(exc))



# ── GET /api/attendance/records ───────────────────────────────────────────

@attendance_bp.route("/records", methods=["GET"])
def records():
    """
    Return all attendance records for a session slot.

    Query parameters
    ----------------
    subject_id   : int
    session_date : YYYY-MM-DD
    session_slot : str

    Returns 200 with a list of records.
    Returns 400 if required parameters are missing.
    """
    try:
        subject_id   = int(request.args.get("subject_id", 0)) or None
        session_date = request.args.get("session_date", "")
        session_slot = request.args.get("session_slot", "")
    except (ValueError, TypeError):
        return error("subject_id must be an integer.", status_code=400)

    if not subject_id or not session_date or not session_slot:
        return error(
            "subject_id, session_date, and session_slot are required.",
            status_code=400,
        )

    try:
        rows = get_session_records(subject_id, session_date, session_slot)
        return success(data=rows, message=f"{len(rows)} record(s) found.")
    except Exception as exc:
        current_app.logger.exception("Error fetching session records")
        return error("Could not fetch records.", status_code=500, details=str(exc))


# ── GET /api/attendance/summary/<subject_id> ──────────────────────────────

@attendance_bp.route("/summary/<int:subject_id>", methods=["GET"])
def summary(subject_id):
    """
    Return per-student attendance summary for a subject.

    Returns 200 with aggregated stats.
    Returns 404 if subject not found.
    """
    try:
        data = get_attendance_summary(subject_id)
        return success(data=data)
    except LookupError as exc:
        return error(str(exc), status_code=404)
    except Exception as exc:
        current_app.logger.exception("Error fetching summary for subject %s",
                                     subject_id)
        return error("Could not fetch summary.", status_code=500, details=str(exc))


# ── POST /api/attendance/mark ─────────────────────────────────────────────

@attendance_bp.route("/mark", methods=["POST"])
def mark():
    """
    Frame-based multi-face attendance.
    Returns 501 when no frame is provided (Module 5 stub compliance).
    When frame is provided, runs full face recognition attendance pipeline.
    """
    data = request.get_json(silent=True) or {}
    frame_b64 = data.get("frame", "")
    if not frame_b64:
        return error(
            "Live frame-based attendance requires Modules 2–4 (face detection, "
            "recognition, and liveness). Not yet implemented.",
            status_code=501,
        )

    subject_id = data.get("subject_id")
    session_date = data.get("session_date", "")
    session_slot = data.get("session_slot", "")
    lecture_number = data.get("lecture_number")
    topic_name = data.get("topic_name")

    if not subject_id or not session_date or not session_slot:
        return error("subject_id, session_date, and session_slot are required.", status_code=400)

    try:
        sub_id = int(subject_id)
        results = mark_attendance_from_frame(
            frame_b64=frame_b64,
            subject_id=sub_id,
            session_date=session_date,
            session_slot=session_slot,
            lecture_number=lecture_number,
            topic_name=topic_name,
        )
        return success(
            data={"results": results, "count": len(results)},
            message=f"{len(results)} face(s) processed."
        )
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Error in frame attendance marking")
        return error("Could not process frame.", status_code=500, details=str(exc))
