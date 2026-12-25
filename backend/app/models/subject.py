"""
Subject model.

Each subject belongs to a department / semester combination and is taught
in a defined number of total classes per semester.
"""

from datetime import datetime
from ..config.database import db


class Subject(db.Model):
    __tablename__ = "subjects"

    id              = db.Column(db.Integer, primary_key=True, autoincrement=True)
    subject_code    = db.Column(db.String(20), unique=True, nullable=False)
    subject_name    = db.Column(db.String(100), nullable=False)
    department      = db.Column(db.String(60), nullable=False)
    semester        = db.Column(db.Integer, nullable=False)
    total_classes   = db.Column(db.Integer, default=0)   # updated as classes are conducted
    faculty_name    = db.Column(db.String(100))
    is_active       = db.Column(db.Boolean, default=True)
    created_at      = db.Column(db.DateTime, default=datetime.utcnow)

    # Relationships
    attendance_records = db.relationship("AttendanceRecord", backref="subject", lazy=True)
    predictions        = db.relationship("AttendancePrediction", backref="subject", lazy=True)

    def to_dict(self) -> dict:
        """Serialise to a plain dict for JSON responses."""
        return {
            "id":           self.id,
            "subject_code": self.subject_code,
            "subject_name": self.subject_name,
            "department":   self.department,
            "semester":     self.semester,
            "total_classes": self.total_classes,
            "faculty_name": self.faculty_name,
            "is_active":    self.is_active,
            "created_at":   self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self):
        return f"<Subject {self.subject_code} – {self.subject_name}>"
