"""
Student model.

Module 1 required fields:  student_id, name
Optional in Module 1:       email, phone, department, semester
                            (will be made required again in later modules)
photo_path is set after the uploaded image is saved to disk.
embedding_path is set in Module 2 after face encoding is generated.
"""

from datetime import datetime
from ..config.database import db


class Student(db.Model):
    __tablename__ = "students"

    id             = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id     = db.Column(db.String(20), unique=True, nullable=False)
    name           = db.Column(db.String(100), nullable=False)
    email          = db.Column(db.String(120), unique=True, nullable=True)
    phone          = db.Column(db.String(15), nullable=True)
    department     = db.Column(db.String(60), nullable=True)
    semester       = db.Column(db.Integer, nullable=True)
    photo_path     = db.Column(db.String(255), nullable=True)
    embedding_path = db.Column(db.String(255), nullable=True)
    is_active      = db.Column(db.Boolean, default=True, nullable=False)
    created_at     = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at     = db.Column(db.DateTime, default=datetime.utcnow,
                               onupdate=datetime.utcnow)

    # Relationships (other modules will use these)
    attendance_records = db.relationship("AttendanceRecord", backref="student",
                                         lazy=True, cascade="all, delete-orphan")
    predictions        = db.relationship("AttendancePrediction", backref="student",
                                         lazy=True, cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        """Serialise to a plain dict for JSON responses."""
        return {
            "id":           self.id,
            "student_id":   self.student_id,
            "name":         self.name,
            "email":        self.email,
            "phone":        self.phone,
            "department":   self.department,
            "semester":     self.semester,
            "photo_path":   self.photo_path,
            "is_active":    self.is_active,
            "created_at":   self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self):
        return f"<Student {self.student_id} – {self.name}>"
