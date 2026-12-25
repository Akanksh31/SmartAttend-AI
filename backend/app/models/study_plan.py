"""
Study Plan and Task Tracking Models
===================================
Models for tracking:
  - StudentStudyPlan: Stores original baseline and current attendance-adjusted study plans.
  - StudyTask: Individual pending or completed topics (missed classes, weak topics).
  - StudyPlanNotification: Audit trail and student alerts explaining why schedules changed.
  - SubjectSyllabusTopic: Standard curriculum topic sequence with difficulty and importance.
"""

from datetime import datetime, date
import json
from ..config.database import db


class SubjectSyllabusTopic(db.Model):
    __tablename__ = "subject_syllabus_topics"

    id               = db.Column(db.Integer, primary_key=True, autoincrement=True)
    subject_id       = db.Column(db.Integer, db.ForeignKey("subjects.id"), nullable=False)
    topic_name       = db.Column(db.String(150), nullable=False)
    lecture_order    = db.Column(db.Integer, default=1)
    difficulty       = db.Column(db.String(20), default="Medium")   # Easy, Medium, Hard
    importance       = db.Column(db.String(20), default="Core")     # Core, High, Medium, Low
    estimated_mins   = db.Column(db.Integer, default=45)
    description      = db.Column(db.Text, nullable=True)

    subject = db.relationship("Subject", backref=db.backref("syllabus_topics", lazy=True, cascade="all, delete-orphan"))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "subject_id": self.subject_id,
            "topic_name": self.topic_name,
            "lecture_order": self.lecture_order,
            "class_number": self.lecture_order,
            "difficulty": self.difficulty,
            "importance": self.importance,
            "estimated_mins": self.estimated_mins,
            "description": self.description,
        }


class StudentStudyPlan(db.Model):
    __tablename__ = "student_study_plans"

    id                  = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id          = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False, unique=True)
    daily_study_hours   = db.Column(db.Float, default=3.0)
    session_duration    = db.Column(db.Integer, default=45)   # minutes
    break_duration      = db.Column(db.Integer, default=10)   # minutes
    start_time          = db.Column(db.String(10), default="09:00")
    end_time            = db.Column(db.String(10), nullable=True)

    # JSON storage for plans
    original_plan_json  = db.Column(db.Text, nullable=True)
    revised_plan_json   = db.Column(db.Text, nullable=True)

    # Attendance-aware adjustment metadata
    last_adjusted_at    = db.Column(db.DateTime, default=datetime.utcnow)
    adjustment_reason   = db.Column(db.Text, nullable=True)
    missed_classes_count = db.Column(db.Integer, default=0)
    has_unseen_changes  = db.Column(db.Boolean, default=False)
    is_active           = db.Column(db.Boolean, default=True)

    created_at          = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at          = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    student             = db.relationship("Student", backref=db.backref("study_plan", uselist=False, lazy=True, cascade="all, delete-orphan"))
    tasks               = db.relationship("StudyTask", backref="study_plan", lazy=True, cascade="all, delete-orphan")
    notifications       = db.relationship("StudyPlanNotification", backref="study_plan", lazy=True, cascade="all, delete-orphan", order_by="desc(StudyPlanNotification.created_at)")

    def get_original_plan(self) -> dict:
        if not self.original_plan_json:
            return {}
        try:
            return json.loads(self.original_plan_json)
        except Exception:
            return {}

    def get_revised_plan(self) -> dict:
        if not self.revised_plan_json:
            return {}
        try:
            return json.loads(self.revised_plan_json)
        except Exception:
            return {}

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "student_id": self.student_id,
            "daily_study_hours": self.daily_study_hours,
            "session_duration": self.session_duration,
            "break_duration": self.break_duration,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "original_plan": self.get_original_plan(),
            "revised_plan": self.get_revised_plan(),
            "last_adjusted_at": self.last_adjusted_at.isoformat() if self.last_adjusted_at else None,
            "adjustment_reason": self.adjustment_reason,
            "missed_classes_count": self.missed_classes_count,
            "has_unseen_changes": self.has_unseen_changes,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class StudyTask(db.Model):
    __tablename__ = "study_tasks"

    id               = db.Column(db.Integer, primary_key=True, autoincrement=True)
    study_plan_id    = db.Column(db.Integer, db.ForeignKey("student_study_plans.id"), nullable=True)
    student_id       = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)
    subject_id       = db.Column(db.Integer, db.ForeignKey("subjects.id"), nullable=False)

    topic_name       = db.Column(db.String(150), nullable=False)
    difficulty       = db.Column(db.String(20), default="Medium")   # Easy, Medium, Hard
    importance       = db.Column(db.String(20), default="Core")     # Core, High, Medium, Low
    source           = db.Column(db.String(30), default="missed_class") # missed_class, weak_topic, manual

    missed_date      = db.Column(db.Date, nullable=True)
    missed_slot      = db.Column(db.String(30), nullable=True)
    class_number     = db.Column(db.Integer, nullable=True)

    @property
    def missed_session_slot(self):
        return self.missed_slot

    @missed_session_slot.setter
    def missed_session_slot(self, val):
        self.missed_slot = val

    status           = db.Column(db.String(20), default="pending")  # pending, completed
    completed_at     = db.Column(db.DateTime, nullable=True)
    priority_score   = db.Column(db.Float, default=50.0)

    created_at       = db.Column(db.DateTime, default=datetime.utcnow)

    student          = db.relationship("Student", backref=db.backref("study_tasks", lazy=True, cascade="all, delete-orphan"))
    subject          = db.relationship("Subject", backref=db.backref("study_tasks", lazy=True))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "study_plan_id": self.study_plan_id,
            "student_id": self.student_id,
            "subject_id": self.subject_id,
            "subject_code": self.subject.subject_code if self.subject else None,
            "subject_name": self.subject.subject_name if self.subject else None,
            "topic_name": self.topic_name,
            "difficulty": self.difficulty,
            "importance": self.importance,
            "source": self.source,
            "missed_date": str(self.missed_date) if self.missed_date else None,
            "missed_slot": self.missed_slot,
            "missed_session_slot": self.missed_slot,
            "class_number": self.class_number,
            "estimated_minutes": 45,
            "status": self.status,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "priority_score": self.priority_score,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class StudyPlanNotification(db.Model):
    __tablename__ = "study_plan_notifications"

    id               = db.Column(db.Integer, primary_key=True, autoincrement=True)
    study_plan_id    = db.Column(db.Integer, db.ForeignKey("student_study_plans.id"), nullable=True)
    student_id       = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)

    title            = db.Column(db.String(150), nullable=False)
    message          = db.Column(db.Text, nullable=False)
    notification_type = db.Column(db.String(30), default="missed_class_adjustment")
    subject_code     = db.Column(db.String(20), nullable=True)
    missed_topic     = db.Column(db.String(150), nullable=True)
    is_read          = db.Column(db.Boolean, default=False)

    created_at       = db.Column(db.DateTime, default=datetime.utcnow)

    student          = db.relationship("Student", backref=db.backref("study_notifications", lazy=True, cascade="all, delete-orphan"))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "study_plan_id": self.study_plan_id,
            "student_id": self.student_id,
            "title": self.title,
            "message": self.message,
            "notification_type": self.notification_type,
            "subject_code": self.subject_code,
            "missed_topic": self.missed_topic,
            "is_read": self.is_read,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
