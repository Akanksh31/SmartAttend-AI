"""
Attendance Service  —  Module 5 / 6 / 7
=========================================
What this module does NOW (testable without CV):
  - validate_session()        : checks subject + date + slot exist and are valid
  - record_attendance()       : writes one attendance row; duplicate-safe
  - get_session_records()     : all rows for a subject / date / slot
  - get_attendance_summary()  : per-student counts and percentages for a subject

What stays as a stub (requires trained CV models + live camera):
  - mark_attendance_from_frame() : face detect → recognise → liveness → record
    Called by POST /api/attendance/mark once Modules 2–4 are implemented.

Duplicate prevention strategy
------------------------------
The DB enforces a UNIQUE constraint on
  (student_id, subject_id, session_date, session_slot).
The service also raises DuplicateAttendanceError before hitting the DB,
giving a clean error message instead of an IntegrityError.
"""

from __future__ import annotations

import datetime
from sqlalchemy.exc import IntegrityError

from ...config.database import db
from ...models.attendance_record import AttendanceRecord
from ...models.student import Student
from ...models.subject import Subject
from ...utils.logger import get_logger

log = get_logger(__name__)


# ── Custom exceptions ─────────────────────────────────────────────────────

class SessionValidationError(ValueError):
    """Raised when session setup parameters are invalid."""


class DuplicateAttendanceError(ValueError):
    """Raised when the student is already marked present for this slot."""


# ── Session validation ────────────────────────────────────────────────────

def validate_session(subject_id: int, session_date: str,
                     session_slot: str) -> Subject:
    """
    Validate that a session can be started.

    Parameters
    ----------
    subject_id   : int     – DB primary key of the subject
    session_date : str     – ISO date string "YYYY-MM-DD"
    session_slot : str     – free-form slot label, e.g. "09:00-10:00"

    Returns
    -------
    Subject  – the active Subject ORM object.

    Raises
    ------
    SessionValidationError  – on any invalid input.
    """
    if not subject_id:
        raise SessionValidationError("subject_id is required.")
    if not session_date:
        raise SessionValidationError("session_date is required.")
    if not session_slot or not session_slot.strip():
        raise SessionValidationError("session_slot is required.")

    # Parse date
    try:
        datetime.date.fromisoformat(str(session_date))
    except ValueError:
        raise SessionValidationError(
            f"Invalid session_date '{session_date}'. Expected YYYY-MM-DD."
        )

    # Subject must exist and be active
    subject = Subject.query.filter_by(id=subject_id, is_active=True).first()
    if not subject:
        raise SessionValidationError(
            f"Subject with id {subject_id} not found or inactive."
        )

    return subject


# ── Record a single attendance entry ─────────────────────────────────────

def record_attendance(
    student_id: int,
    subject_id: int,
    session_date: str,
    session_slot: str,
    status: str = "present",
    confidence: float | None = None,
    is_spoofed: bool = False,
    topic_name: str | None = None,
    class_number: int | None = None,
    allow_update: bool = False,
) -> AttendanceRecord:
    """
    Write one attendance record.  Duplicate-safe.

    Parameters
    ----------
    student_id   : int   – DB primary key of the Student row
    subject_id   : int   – DB primary key of the Subject row
    session_date : str   – "YYYY-MM-DD"
    session_slot : str   – e.g. "09:00-10:00"
    status       : str   – "present" | "absent" | "late"  (default "present")
    confidence   : float | None  – face-recognition score  [0, 1]
    is_spoofed   : bool          – True if liveness check failed
    allow_update : bool          – if True, updates status when record already exists

    Returns
    -------
    AttendanceRecord  – the newly committed row.

    Raises
    ------
    ValueError               – bad input values
    DuplicateAttendanceError – already marked for this slot (when allow_update is False)
    """
    # ── Input validation ───────────────────────────────────────────
    if not student_id:
        raise ValueError("student_id is required.")
    if not subject_id:
        raise ValueError("subject_id is required.")
    if not session_date:
        raise ValueError("session_date is required.")
    if not session_slot or not session_slot.strip():
        raise ValueError("session_slot is required.")

    valid_statuses = {"present", "absent", "late"}
    if status not in valid_statuses:
        raise ValueError(
            f"Invalid status '{status}'. Choose from: {', '.join(valid_statuses)}."
        )

    try:
        date_obj = datetime.date.fromisoformat(str(session_date))
    except ValueError:
        raise ValueError(
            f"Invalid session_date '{session_date}'. Expected YYYY-MM-DD."
        )

    # ── Existence checks ───────────────────────────────────────────
    student = Student.query.filter_by(id=student_id, is_active=True).first()
    if not student:
        raise ValueError(f"Student with id {student_id} not found or inactive.")

    subject = Subject.query.filter_by(id=subject_id, is_active=True).first()
    if not subject:
        raise ValueError(f"Subject with id {subject_id} not found or inactive.")

    # ── Duplicate check (before DB hit) ───────────────────────────
    existing = AttendanceRecord.query.filter_by(
        student_id=student_id,
        subject_id=subject_id,
        session_date=date_obj,
        session_slot=session_slot.strip(),
    ).first()
    if existing:
        if allow_update:
            return correct_attendance_record(
                record_id=existing.id,
                new_status=status,
                confidence=confidence,
                topic_name=topic_name,
                class_number=class_number,
            )
        raise DuplicateAttendanceError(
            f"Student '{student.student_id}' is already marked "
            f"'{existing.status}' for this slot."
        )

    # ── Persist ────────────────────────────────────────────────────
    record = AttendanceRecord(
        student_id=student_id,
        subject_id=subject_id,
        session_date=date_obj,
        session_slot=session_slot.strip(),
        status=status,
        confidence=confidence,
        is_spoofed=is_spoofed,
    )
    db.session.add(record)
    try:
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        raise DuplicateAttendanceError(
            f"Student '{student.student_id}' is already marked for this slot "
            "(DB constraint)."
        )

    log.info(
        "Attendance recorded: student=%s subject=%s date=%s slot=%s status=%s",
        student.student_id, subject.subject_code,
        session_date, session_slot, status,
    )

    # ── Hook: Auto-adjust study plan whenever student misses a class ────────
    if status == "absent":
        try:
            from ..study_planner.service import handle_student_missed_class
            handle_student_missed_class(
                student_id=student_id,
                subject_id=subject_id,
                session_date=session_date,
                session_slot=session_slot,
                topic_name=topic_name,
                class_number=class_number,
            )
        except Exception as exc:
            log.warning("Could not auto-adjust study plan on absent record: %s", exc)

    return record


def correct_attendance_record(
    record_id: int,
    new_status: str,
    confidence: float | None = None,
    topic_name: str | None = None,
    class_number: int | None = None,
) -> AttendanceRecord:
    """
    Update / correct the attendance status of an existing AttendanceRecord.
    Maintains synchronization with the AI Study Planner (e.g. absent -> present).
    """
    valid_statuses = {"present", "absent", "late"}
    if new_status not in valid_statuses:
        raise ValueError(f"Invalid status '{new_status}'. Choose from: {', '.join(valid_statuses)}.")

    record = AttendanceRecord.query.get(record_id)
    if not record:
        raise LookupError(f"Attendance record with id {record_id} not found.")

    old_status = record.status
    record.status = new_status
    if confidence is not None:
        record.confidence = confidence

    db.session.commit()
    log.info("Attendance record %s updated: status %s -> %s", record_id, old_status, new_status)

    # Trigger Study Planner sync if status changed
    if old_status != new_status:
        try:
            from ..study_planner.service import handle_attendance_status_change
            handle_attendance_status_change(
                student_id=record.student_id,
                subject_id=record.subject_id,
                session_date=str(record.session_date),
                session_slot=record.session_slot,
                old_status=old_status,
                new_status=new_status,
                topic_name=topic_name,
                class_number=class_number,
            )
        except Exception as exc:
            log.warning("Could not sync study plan on attendance correction: %s", exc)

    return record


# ── Query helpers ─────────────────────────────────────────────────────────

def get_session_records(
    subject_id: int,
    session_date: str,
    session_slot: str,
) -> list[dict]:
    """
    Return all attendance records for one session slot.

    Each dict contains student details plus attendance fields so the
    frontend can render the recognised-students table directly.
    """
    try:
        date_obj = datetime.date.fromisoformat(str(session_date))
    except ValueError:
        return []

    records = (
        AttendanceRecord.query
        .filter_by(
            subject_id=subject_id,
            session_date=date_obj,
            session_slot=session_slot.strip(),
        )
        .join(Student, AttendanceRecord.student_id == Student.id)
        .order_by(AttendanceRecord.marked_at)
        .all()
    )

    result = []
    for r in records:
        result.append({
            "record_id":   r.id,
            "student_id":  r.student.student_id,
            "name":        r.student.name,
            "status":      r.status,
            "confidence":  r.confidence,
            "is_spoofed":  r.is_spoofed,
            "marked_at":   r.marked_at.strftime("%H:%M:%S") if r.marked_at else None,
        })
    return result


def get_attendance_summary(subject_id: int) -> dict:
    """
    Return per-student attendance counts and percentages for a subject.

    Response shape
    --------------
    {
      "subject":  { id, subject_code, subject_name, total_classes },
      "students": [
        {
          "student_id", "name",
          "present_count", "absent_count", "late_count",
          "total_conducted",
          "attendance_percentage"
        },
        ...
      ]
    }
    """
    subject = Subject.query.filter_by(id=subject_id, is_active=True).first()
    if not subject:
        raise LookupError(f"Subject with id {subject_id} not found.")

    # Count distinct session dates conducted for this subject
    from sqlalchemy import func, distinct
    conducted = (
        db.session.query(func.count(distinct(AttendanceRecord.session_date)))
        .filter_by(subject_id=subject_id)
        .scalar()
    ) or 0

    # Aggregate per student
    rows = (
        db.session.query(
            Student.id,
            Student.student_id,
            Student.name,
            func.sum(
                db.case((AttendanceRecord.status == "present", 1), else_=0)
            ).label("present_count"),
            func.sum(
                db.case((AttendanceRecord.status == "absent", 1), else_=0)
            ).label("absent_count"),
            func.sum(
                db.case((AttendanceRecord.status == "late", 1), else_=0)
            ).label("late_count"),
            func.count(AttendanceRecord.id).label("total_conducted"),
        )
        .join(AttendanceRecord, Student.id == AttendanceRecord.student_id)
        .filter(AttendanceRecord.subject_id == subject_id)
        .group_by(Student.id, Student.student_id, Student.name)
        .order_by(Student.student_id)
        .all()
    )

    students = []
    for row in rows:
        pct = round(row.present_count / row.total_conducted * 100, 1) \
              if row.total_conducted else 0.0
        students.append({
            "student_id":            row.student_id,
            "name":                  row.name,
            "present_count":         row.present_count,
            "absent_count":          row.absent_count,
            "late_count":            row.late_count,
            "total_conducted":       row.total_conducted,
            "attendance_percentage": pct,
        })

    return {
        "subject": {
            "id":            subject.id,
            "subject_code":  subject.subject_code,
            "subject_name":  subject.subject_name,
            "total_classes": subject.total_classes,
            "conducted":     conducted,
        },
        "students": students,
    }


def get_student_all_subjects_attendance_summary(student_id: int) -> dict:
    """
    Return per-subject and overall attendance counts and percentages for a student
    directly computed from actual AttendanceRecord entries.
    Single Source of Truth for Student Attendance across all modules.

    Formula:
      Classes Attended = present_count + late_count
      Total Conducted = total attendance records for this student and subject
      Attendance % = (Classes Attended / Total Conducted) * 100.0 (or None if Total Conducted == 0)
    """
    student = Student.query.filter_by(id=student_id, is_active=True).first()
    if not student:
        student = Student.query.get(student_id)
    if not student:
        return {
            "student": None,
            "subjects": {},
            "total_classes": 0,
            "total_attended": 0,
            "total_missed": 0,
            "overall_attendance_pct": None,
        }

    active_subjects = Subject.query.filter_by(is_active=True).order_by(Subject.id).all()
    subjects_dict = {}
    total_conducted_all = 0
    total_present_all = 0
    total_late_all = 0
    total_absent_all = 0

    for s in active_subjects:
        records = (
            AttendanceRecord.query.filter_by(
                student_id=student.id,
                subject_id=s.id,
            )
            .order_by(AttendanceRecord.session_date.desc(), AttendanceRecord.id.desc())
            .all()
        )

        present_count = sum(1 for r in records if r.status == "present")
        late_count = sum(1 for r in records if r.status == "late")
        absent_count = sum(1 for r in records if r.status == "absent")
        total_conducted = len(records)
        total_attended = present_count + late_count

        total_conducted_all += total_conducted
        total_present_all += present_count
        total_late_all += late_count
        total_absent_all += absent_count

        if total_conducted > 0:
            att_pct = round((total_attended / total_conducted) * 100.0, 1)
        else:
            att_pct = None

        missed_sessions = [
            {
                "record_id": r.id,
                "session_date": str(r.session_date),
                "session_slot": r.session_slot,
                "status": r.status,
            }
            for r in records if r.status == "absent"
        ]

        subjects_dict[s.id] = {
            "subject_id": s.id,
            "subject_code": s.subject_code,
            "subject_name": s.subject_name,
            "department": s.department,
            "semester": s.semester,
            "total_conducted": total_conducted,
            "present_count": present_count,
            "absent_count": absent_count,
            "late_count": late_count,
            "total_attended": total_attended,
            "attendance_percentage": att_pct,
            "is_at_risk": (att_pct is not None and att_pct < 75.0 and total_conducted > 0),
            "missed_sessions": missed_sessions,
        }

    total_attended_all = total_present_all + total_late_all
    if total_conducted_all > 0:
        overall_attendance_pct = round((total_attended_all / total_conducted_all) * 100.0, 1)
    else:
        overall_attendance_pct = None

    return {
        "student": student.to_dict(),
        "subjects": subjects_dict,
        "total_classes": total_conducted_all,
        "total_attended": total_attended_all,
        "total_missed": total_absent_all,
        "overall_attendance_pct": overall_attendance_pct,
    }


# ── Frame-based attendance stub (requires Modules 2–4) ───────────────────

# ── Eligible Student Resolution ───────────────────────────────────────────

COMPUTING_DEPT_TOKENS = {
    "computer science", "cse", "cs", "it", "information technology",
    "information science", "ise", "computer science and engineering",
    "computer science & engineering", "software engineering", "ai", "aiml", "data science"
}


def _is_department_match(student_dept: str | None, subject_dept: str | None, student_usn: str = "") -> bool:
    """
    Check whether a student's department/program matches the subject's department.
    Handles department naming variants (e.g. 'CSE' vs 'Computer Science') and computing cluster overlaps.
    """
    if not subject_dept or not subject_dept.strip():
        return True
    if not student_dept or not student_dept.strip():
        return True

    s_dept = student_dept.lower().strip()
    sub_dept = subject_dept.lower().strip()

    if s_dept == sub_dept:
        return True

    if s_dept in sub_dept or sub_dept in s_dept:
        return True

    # Cluster matching for computing disciplines
    is_sub_comp = any(tok in sub_dept or sub_dept == tok for tok in COMPUTING_DEPT_TOKENS)
    is_stu_comp = any(tok in s_dept or s_dept == tok for tok in COMPUTING_DEPT_TOKENS)

    usn_upper = (student_usn or "").upper()
    if any(code in usn_upper for code in ["CSE", "CS", "IT", "ISE", "AIML", "AIDS"]):
        is_stu_comp = True

    if is_sub_comp and is_stu_comp:
        return True

    return False


def get_eligible_students_for_subject(subject_id: int) -> list[dict]:
    """
    Return all active students enrolled in or eligible for the given subject.
    Matches by:
      1. Students who have historical attendance records in this subject, OR
      2. Students matching department cluster and semester.
    Falls back gracefully to the department cohort or active student body so no class is ever empty.
    """
    subject = Subject.query.filter_by(id=subject_id, is_active=True).first()
    if not subject:
        raise LookupError(f"Subject with id {subject_id} not found.")

    from sqlalchemy import distinct
    enrolled_ids = set(
        r[0] for r in db.session.query(distinct(AttendanceRecord.student_id))
        .filter_by(subject_id=subject_id).all()
    )

    all_active_students = Student.query.filter_by(is_active=True).order_by(Student.student_id).all()

    # Step 1: Department cohort
    dept_cohort = [
        s for s in all_active_students
        if _is_department_match(s.department, subject.department, s.student_id)
    ]
    if not dept_cohort:
        dept_cohort = all_active_students

    # Step 2: Semester matching within department cohort
    sem_matches = [
        s for s in dept_cohort
        if subject.semester is None or s.semester == subject.semester
    ]

    # If there are exact semester matches, use them; otherwise use the department cohort
    base_cohort = sem_matches if sem_matches else dept_cohort

    # Step 3: Combine base cohort with any historically enrolled students
    candidates_set = {s.id for s in base_cohort}.union(enrolled_ids)
    candidates = [s for s in all_active_students if s.id in candidates_set]
    if not candidates:
        candidates = all_active_students

    return [
        {
            "id": s.id,
            "student_id": s.student_id,
            "name": s.name,
            "department": s.department,
            "semester": s.semester,
            "has_embedding": bool(s.embedding_path),
        }
        for s in candidates
    ]


def finalize_attendance_session(
    subject_id: int,
    session_date: str,
    session_slot: str,
    records: list[dict],
    lecture_number: int | None = None,
    topic_name: str | None = None,
) -> dict:
    """
    Finalize an attendance session:
    - Ensures EVERY eligible student in the roster has a recorded status.
    - Persists status ('present' or 'absent').
    - Absent records automatically trigger study planner makeup task creation.
    - Present records automatically purge obsolete pending makeup tasks.
    - Prevents duplicate records via allow_update=True.
    """
    if not subject_id:
        raise ValueError("subject_id is required.")
    if not session_date:
        raise ValueError("session_date is required.")
    if not session_slot or not session_slot.strip():
        raise ValueError("session_slot is required.")

    subject = Subject.query.filter_by(id=subject_id, is_active=True).first()
    if not subject:
        raise LookupError(f"Subject #{subject_id} not found.")

    # Retrieve complete eligible roster
    eligible_roster = get_eligible_students_for_subject(subject_id)
    eligible_ids = {s["id"] for s in eligible_roster}

    # Map incoming records by student_id
    records_map = {}
    for r in records:
        sid = r.get("student_id")
        resolved_id = None
        if sid is not None:
            try:
                resolved_id = int(sid)
            except (ValueError, TypeError):
                stu = Student.query.filter_by(student_id=str(sid), is_active=True).first()
                if stu:
                    resolved_id = stu.id
        elif r.get("usn"):
            stu = Student.query.filter_by(student_id=str(r.get("usn")), is_active=True).first()
            if stu:
                resolved_id = stu.id

        if resolved_id is not None:
            r["student_id"] = resolved_id
            records_map[resolved_id] = r

    # Ensure EVERY eligible student is accounted for; undetected students become absent
    roster_to_save = []
    for s in eligible_roster:
        s_id = s["id"]
        if s_id in records_map:
            roster_to_save.append(records_map[s_id])
        else:
            roster_to_save.append({
                "student_id": s_id,
                "status": "absent",
                "confidence": None,
                "is_spoofed": False,
            })

    # Also include any student submitted in records who wasn't in eligible_roster
    for s_id, r in records_map.items():
        if s_id not in eligible_ids:
            roster_to_save.append(r)

    present_count = 0
    absent_count = 0
    saved_records = []

    for r in roster_to_save:
        s_id = r.get("student_id")
        status = (r.get("status") or "absent").lower()
        if status not in ("present", "absent", "late"):
            status = "absent"

        confidence = r.get("confidence")
        try:
            confidence = float(confidence) if confidence is not None else None
        except (ValueError, TypeError):
            confidence = None

        rec = record_attendance(
            student_id=s_id,
            subject_id=subject_id,
            session_date=session_date,
            session_slot=session_slot,
            status=status,
            confidence=confidence,
            is_spoofed=bool(r.get("is_spoofed", False)),
            topic_name=topic_name,
            class_number=lecture_number,
            allow_update=True,
        )
        if status in ("present", "late"):
            present_count += 1
        else:
            absent_count += 1

        saved_records.append({
            "record_id": rec.id,
            "student_id": rec.student_id,
            "status": rec.status,
        })

    log.info(
        "Attendance session finalized: subject=%s, date=%s, slot=%s, total=%d, present=%d, absent=%d",
        subject.subject_code, session_date, session_slot, len(saved_records), present_count, absent_count
    )

    return {
        "success": True,
        "subject_id": subject_id,
        "subject_name": subject.subject_name,
        "session_date": session_date,
        "session_slot": session_slot,
        "total_records": len(saved_records),
        "present_count": present_count,
        "absent_count": absent_count,
        "records": saved_records,
    }


def mark_attendance_from_frame(
    frame_b64: str,
    subject_id: int,
    session_date: str,
    session_slot: str,
    lecture_number: int | None = None,
    topic_name: str | None = None,
) -> list[dict]:
    """
    Process one camera frame:
    1. Decode base64 frame.
    2. Detect faces using YuNet.
    3. Extract 128-d SFace embeddings.
    4. Match against EmbeddingStore.
    5. Automatically record attendance (present) for recognized students.
    6. Return detection and recognition results for each face in the frame.
    """
    if not frame_b64:
        raise ValueError("frame_b64 is required.")
    if not subject_id or not session_date or not session_slot:
        raise ValueError("subject_id, session_date, and session_slot are required.")

    from ..face_recognition.service import recognise_frame, _store
    face_results = recognise_frame(frame_b64)

    output = []
    for face in face_results:
        bbox = face.get("bounding_box", {})
        base = {
            "similarity":   face.get("similarity", 0.0),
            "is_known":     face.get("is_known", False),
            "bounding_box": bbox,
            "student_id":   face.get("student_id"),
            "name":         None,
            "status":       None,
            "action":       "unknown",
            "marked_at":    None,
            "is_spoofed":   False,
            "record_id":    None,
        }

        if not face.get("is_known") or not face.get("student_id"):
            base["action"] = "unknown"
            output.append(base)
            continue

        student = Student.query.filter_by(student_id=face["student_id"], is_active=True).first()
        if not student:
            base["action"] = "unknown"
            output.append(base)
            continue

        base["name"] = student.name

        # Mark present automatically
        try:
            rec = record_attendance(
                student_id=student.id,
                subject_id=subject_id,
                session_date=session_date,
                session_slot=session_slot,
                status="present",
                confidence=face.get("similarity"),
                is_spoofed=False,
                topic_name=topic_name,
                class_number=lecture_number,
                allow_update=False,
            )
            base["record_id"] = rec.id
            base["action"]    = "new"
            base["status"]    = "present"
            base["marked_at"] = rec.marked_at.strftime("%H:%M:%S") if rec.marked_at else None
        except DuplicateAttendanceError:
            d_obj = datetime.date.fromisoformat(str(session_date))
            existing_rec = AttendanceRecord.query.filter_by(
                student_id=student.id,
                subject_id=subject_id,
                session_date=d_obj,
                session_slot=session_slot.strip(),
            ).first()
            if existing_rec and existing_rec.status == "absent":
                rec = correct_attendance_record(
                    record_id=existing_rec.id,
                    new_status="present",
                    confidence=face.get("similarity"),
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
        except Exception as exc:
            log.warning("Could not record attendance for student %s: %s", face["student_id"], exc)
            base["action"] = "error"

        output.append(base)

    return output
