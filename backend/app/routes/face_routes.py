"""
Face API Routes
===============
All endpoints are mounted under /api/face

  POST /detect                — detect faces (bounding boxes only, no identity)
  POST /register-embedding    — generate + save embedding for a student
  GET  /embedding-status      — check which students have embeddings
  POST /recognise             — detect + identify faces (no attendance)
  POST /mark-attendance       — detect + identify + record attendance
"""

import sys
import os
import datetime

from flask import Blueprint, request, current_app
from ..utils.response import success, error

face_bp = Blueprint("face", __name__)

# ── Path setup ────────────────────────────────────────────────────────────
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# ── Lazy-loaded detector singleton (for /detect only) ────────────────────
_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        from cv_ml.face_detector.detector import FaceDetector
        _detector = FaceDetector(backend="yunet")
    return _detector


# ── POST /api/face/detect ─────────────────────────────────────────────────

@face_bp.route("/detect", methods=["POST"])
def detect():
    """
    Detect faces and return bounding boxes. Does NOT identify anyone.

    Body : { "frame": "<base64 JPEG>" }
    Returns: { "faces": [{x,y,w,h,confidence},...], "face_count": int }
    """
    data = request.get_json(silent=True)
    if not data or "frame" not in data:
        return error("Request body must be JSON with a 'frame' key.",
                     status_code=400)

    frame_b64 = data.get("frame", "")
    if not frame_b64 or not isinstance(frame_b64, str):
        return error("'frame' must be a non-empty base64 string.",
                     status_code=400)

    from cv_ml.face_detector.detector import decode_base64_frame
    frame = decode_base64_frame(frame_b64)
    if frame is None:
        return error("Could not decode frame.", status_code=400)

    try:
        det   = _get_detector()
        faces = [d.to_dict() for d in det.detect(frame)]
        return success(data={"faces": faces, "face_count": len(faces)})
    except FileNotFoundError as exc:
        return error(str(exc), status_code=503)
    except Exception as exc:
        current_app.logger.exception("Error in /detect")
        return error("Face detection failed.", status_code=500,
                     details=str(exc))


# ── POST /api/face/register-embedding ────────────────────────────────────

@face_bp.route("/register-embedding", methods=["POST"])
def register_embedding():
    """
    Generate and save a face embedding from a student's registered photo.

    Call this after registering a student, or whenever their photo changes.

    Body (JSON): { "student_id": "1RUA25CSE0037" }

    Returns 200 with the path to the saved .npy file.
    Returns 400 if the student has no photo or no face is found in it.
    Returns 404 if the student does not exist.
    """
    data = request.get_json(silent=True) or {}
    student_id = (data.get("student_id") or "").strip()
    if not student_id:
        return error("student_id is required.", status_code=400)

    # Look up the student in the DB
    from ..models.student import Student
    from ..config.database import db
    student = Student.query.filter_by(
        student_id=student_id, is_active=True
    ).first()
    if not student:
        return error(f"Student '{student_id}' not found.", status_code=404)

    if not student.photo_path:
        return error(
            f"Student '{student_id}' has no registered photo. "
            "Please re-register with a photo first.",
            status_code=400,
        )

    abs_photo = os.path.join(_project_root, student.photo_path)

    try:
        from ..modules.face_recognition.service import generate_embedding
        npy_path = generate_embedding(student_id, abs_photo)
    except FileNotFoundError as exc:
        return error(str(exc), status_code=400)
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception(
            "Unexpected error generating embedding for %s", student_id
        )
        return error("Could not generate embedding.", status_code=500,
                     details=str(exc))

    # Persist the npy path back to the DB
    rel_npy = os.path.relpath(npy_path, _project_root)
    student.embedding_path = rel_npy
    db.session.commit()
    current_app.logger.info(
        "Embedding registered for student %s → %s", student_id, rel_npy
    )

    return success(
        data={
            "student_id":    student_id,
            "embedding_path": rel_npy,
        },
        message=f"Face embedding saved for '{student_id}'.",
    )


# ── GET /api/face/embedding-status ───────────────────────────────────────

@face_bp.route("/embedding-status", methods=["GET"])
def embedding_status():
    """
    Return which active students have face embeddings saved.

    Response:
    {
      "total_students": int,
      "with_embedding": int,
      "without_embedding": int,
      "students": [
        { "student_id", "name", "has_embedding", "has_photo" },
        ...
      ]
    }
    """
    from ..models.student import Student
    students = Student.query.filter_by(is_active=True).all()

    rows = []
    with_emb    = 0
    without_emb = 0

    for s in students:
        npy = os.path.join(_project_root, s.embedding_path) \
              if s.embedding_path else None
        has_emb = npy is not None and os.path.exists(npy)
        if has_emb:
            with_emb += 1
        else:
            without_emb += 1
        rows.append({
            "student_id":    s.student_id,
            "name":          s.name,
            "has_embedding": has_emb,
            "has_photo":     bool(s.photo_path),
        })

    return success(data={
        "total_students":    len(students),
        "with_embedding":    with_emb,
        "without_embedding": without_emb,
        "students":          rows,
    })


# ── POST /api/face/recognise ──────────────────────────────────────────────

@face_bp.route("/recognise", methods=["POST"])
def recognise():
    """
    Detect and identify all faces in a frame. Does NOT record attendance.

    Body (JSON):
    {
      "frame": "<base64 JPEG>"
    }

    Response:
    {
      "faces": [
        {
          "student_id"  : "1RUA25CSE0037" | null,
          "name"        : "AKANKSH B R"   | null,
          "similarity"  : 0.82,
          "is_known"    : true,
          "bounding_box": {"x":…,"y":…,"w":…,"h":…}
        },
        ...
      ],
      "registered_count": int,   number of embeddings in the store
      "no_embeddings"   : bool   true when nobody has been registered yet
    }
    """
    data = request.get_json(silent=True)
    if not data or "frame" not in data:
        return error("Request body must be JSON with a 'frame' key.",
                     status_code=400)

    frame_b64 = data.get("frame", "")
    if not frame_b64 or not isinstance(frame_b64, str):
        return error("'frame' must be a non-empty base64 string.",
                     status_code=400)

    try:
        from ..modules.face_recognition.service import (
            recognise_frame, reload_store, _store,
        )
        face_results = recognise_frame(frame_b64)
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except FileNotFoundError as exc:
        return error(str(exc), status_code=503)
    except Exception as exc:
        current_app.logger.exception("Error in /recognise")
        return error("Recognition failed.", status_code=500, details=str(exc))

    # Resolve student names from DB for matched faces
    from ..models.student import Student
    for face in face_results:
        if face["student_id"]:
            student = Student.query.filter_by(
                student_id=face["student_id"], is_active=True
            ).first()
            face["name"] = student.name if student else face["student_id"]

    # Count how many embeddings are currently loaded
    from ..modules.face_recognition.service import _store as store_ref
    reg_count = store_ref.count() if store_ref else 0

    return success(data={
        "faces":            face_results,
        "registered_count": reg_count,
        "no_embeddings":    reg_count == 0,
    })


# ── POST /api/face/mark-attendance ───────────────────────────────────────

@face_bp.route("/mark-attendance", methods=["POST"])
def mark_attendance():
    """
    Detect, identify, and record attendance for matched students.

    Body (JSON):
    {
      "frame"       : "<base64 JPEG>",
      "subject_id"  : int,
      "session_date": "YYYY-MM-DD",
      "session_slot": "09:00-10:00"
    }

    Response:
    {
      "results": [
        {
          "student_id"   : "1RUA25CSE0037",
          "name"         : "AKANKSH B R",
          "similarity"   : 0.82,
          "is_known"     : true,
          "action"       : "new" | "duplicate" | "unknown",
          "status"       : "present" | null,
          "bounding_box" : {"x":…,"y":…,"w":…,"h":…},
          "marked_at"    : "14:23:01" | null
        },
        ...
      ]
    }
    """
    data = request.get_json(silent=True)
    if not data:
        return error("Request body must be JSON.", status_code=400)

    frame_b64    = data.get("frame", "")
    subject_id   = data.get("subject_id")
    session_date = data.get("session_date", "")
    session_slot = data.get("session_slot", "")
    lecture_number = data.get("lecture_number")
    topic_name = data.get("topic_name")

    if not frame_b64:
        return error("'frame' is required.", status_code=400)
    if not subject_id or not session_date or not session_slot:
        return error(
            "subject_id, session_date, and session_slot are required.",
            status_code=400,
        )

    try:
        subject_id = int(subject_id)
    except (ValueError, TypeError):
        return error("subject_id must be an integer.", status_code=400)

    # ── 1. Recognise faces ────────────────────────────────────────────
    try:
        from ..modules.face_recognition.service import recognise_frame, _store
        face_results = recognise_frame(frame_b64)
    except ValueError as exc:
        return error(str(exc), status_code=400)
    except Exception as exc:
        current_app.logger.exception("Error in recognise_frame")
        return error("Recognition failed.", status_code=500, details=str(exc))

    # ── 2. Resolve names + liveness + record attendance ───────────────
    from ..models.student import Student
    from ..modules.attendance.service import (
        record_attendance,
        DuplicateAttendanceError,
    )
    from ..modules.anti_spoofing.service import check_liveness
    from cv_ml.face_detector.detector import decode_base64_frame

    # Decode frame once for liveness checks
    frame_arr = decode_base64_frame(frame_b64)

    # How many students are registered?
    registered_count = _store.count() if _store else 0

    output = []
    for face in face_results:
        bbox = face["bounding_box"]
        base = {
            "similarity":        face["similarity"],
            "is_known":          face["is_known"],
            "bounding_box":      bbox,
            "student_id":        face["student_id"],
            "name":              None,
            "status":            None,
            "action":            "unknown",
            "marked_at":         None,
            "is_spoofed":        False,
            "liveness_score":    None,
        }

        # ── Liveness check (bypassed per user request; liveness files preserved) ────
        base["is_spoofed"] = False
        base["liveness_score"] = None
        if frame_arr is not None:
            try:
                liveness = check_liveness(
                    frame_arr,
                    (bbox["x"], bbox["y"], bbox["w"], bbox["h"]),
                )
                base["liveness_score"] = liveness.get("score")
            except Exception as exc:
                current_app.logger.warning("Liveness check error: %s", exc)

        if not face["is_known"] or not face.get("student_id"):
            base["action"] = "unknown"
            output.append(base)
            current_app.logger.info(
                "[Attendance] Unrecognised face detected: sim=%.4f",
                face.get("similarity", 0.0),
            )
            continue

        # Resolve name
        student = Student.query.filter_by(
            student_id=face["student_id"], is_active=True
        ).first()
        if not student:
            base["action"] = "unknown"
            output.append(base)
            continue

        base["name"] = student.name

        # Record attendance
        try:
            record = record_attendance(
                student_id=student.id,
                subject_id=subject_id,
                session_date=session_date,
                session_slot=session_slot,
                status="present",
                confidence=face["similarity"],
                is_spoofed=False,
                topic_name=topic_name,
                class_number=lecture_number,
                allow_update=False,
            )
            base["record_id"] = record.id
            base["action"]    = "new"
            base["status"]    = "present"
            base["marked_at"] = (
                record.marked_at.strftime("%H:%M:%S")
                if record.marked_at else None
            )
            current_app.logger.info(
                "[Attendance] Marked PRESENT: student=%s (%s), similarity=%.4f",
                student.student_id, student.name, face["similarity"]
            )
        except DuplicateAttendanceError:
            from ..models.attendance_record import AttendanceRecord
            d_obj = datetime.date.fromisoformat(str(session_date))
            existing_rec = AttendanceRecord.query.filter_by(
                student_id=student.id,
                subject_id=subject_id,
                session_date=d_obj,
                session_slot=session_slot.strip(),
            ).first()
            if existing_rec and existing_rec.status == "absent":
                # Upgrade previously absent record to present
                rec = correct_attendance_record(
                    record_id=existing_rec.id,
                    new_status="present",
                    confidence=face["similarity"],
                    topic_name=topic_name,
                    class_number=lecture_number,
                )
                base["record_id"] = rec.id
                base["action"]    = "new"
                base["status"]    = "present"
                base["marked_at"] = rec.marked_at.strftime("%H:%M:%S") if rec.marked_at else None
            else:
                base["action"] = "duplicate"
                base["status"] = "present"
                if existing_rec:
                    base["record_id"] = existing_rec.id
                    if existing_rec.marked_at:
                        base["marked_at"] = existing_rec.marked_at.strftime("%H:%M:%S")
            current_app.logger.info(
                "[Attendance] DUPLICATE: student=%s (%s) already marked present",
                student.student_id, student.name
            )
        except Exception as exc:
            current_app.logger.warning(
                "Could not record attendance for %s: %s",
                face["student_id"], exc,
            )
            base["action"] = "error"

        output.append(base)

    return success(data={
        "results":          output,
        "registered_count": registered_count,
        "no_embeddings":    registered_count == 0,
    })
