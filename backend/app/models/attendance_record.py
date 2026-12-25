"""
AttendanceRecord model.

One row = one student present in one session of one subject.
Duplicate prevention is enforced at the DB level via the unique constraint
on (student_id, subject_id, session_date, session_slot).
"""

from datetime import datetime
from ..config.database import db


class AttendanceRecord(db.Model):
    __tablename__ = "attendance_records"

    id            = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id    = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)
    subject_id    = db.Column(db.Integer, db.ForeignKey("subjects.id"), nullable=False)
    session_date  = db.Column(db.Date, nullable=False)
    session_slot  = db.Column(db.String(20), nullable=False)   # e.g. "09:00-10:00"
    status        = db.Column(db.Enum("present", "absent", "late"), default="present")
    confidence    = db.Column(db.Float)                        # face-recognition confidence score
    is_spoofed    = db.Column(db.Boolean, default=False)       # flagged by anti-spoofing
    marked_at     = db.Column(db.DateTime, default=datetime.utcnow)

    # Unique constraint prevents duplicate entries for same slot
    __table_args__ = (
        db.UniqueConstraint("student_id", "subject_id", "session_date", "session_slot",
                            name="uq_attendance_session"),
    )

    def __repr__(self):
        return (f"<AttendanceRecord student={self.student_id} "
                f"subject={self.subject_id} date={self.session_date}>")
