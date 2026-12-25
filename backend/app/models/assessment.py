"""
Assessment and Assignment Management Database Models
====================================================
Independent models for:
- Assignments (created by faculty)
- AssignmentSubmissions (uploaded/submitted by students, graded by faculty)
- AssessmentScores (historical records across quizzes, IAs, midterms, assignments)
- AssessmentMLPredictions (persisted Random Forest predictions and recommendation history)
"""

from datetime import datetime, date
from ..config.database import db


class Assignment(db.Model):
    __tablename__ = "assignments"

    id                 = db.Column(db.Integer, primary_key=True, autoincrement=True)
    subject_id         = db.Column(db.Integer, db.ForeignKey("subjects.id"), nullable=False)
    title              = db.Column(db.String(150), nullable=False)
    description        = db.Column(db.Text, nullable=True)
    issue_date         = db.Column(db.Date, default=date.today, nullable=False)
    deadline           = db.Column(db.Date, nullable=False)
    max_marks          = db.Column(db.Float, default=100.0, nullable=False)
    created_by         = db.Column(db.String(100), default="Faculty")
    target_type        = db.Column(db.String(20), default="all")  # 'all', 'department', 'student'
    target_student_id  = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=True)
    is_active          = db.Column(db.Boolean, default=True, nullable=False)
    created_at         = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at         = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    subject            = db.relationship("Subject", backref="assignments", lazy=True)
    target_student     = db.relationship("Student", foreign_keys=[target_student_id], lazy=True)
    submissions        = db.relationship("AssignmentSubmission", backref="assignment",
                                         lazy=True, cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "subject_id": self.subject_id,
            "subject_code": self.subject.subject_code if self.subject else None,
            "subject_name": self.subject.subject_name if self.subject else None,
            "title": self.title,
            "description": self.description,
            "issue_date": self.issue_date.isoformat() if self.issue_date else None,
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "max_marks": self.max_marks,
            "created_by": self.created_by,
            "target_type": self.target_type,
            "target_student_id": self.target_student_id,
            "target_student_name": self.target_student.name if self.target_student else None,
            "is_active": self.is_active,
            "submissions_count": len(self.submissions) if self.submissions else 0,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self):
        return f"<Assignment {self.id}: {self.title}>"


class AssignmentSubmission(db.Model):
    __tablename__ = "assignment_submissions"

    id                      = db.Column(db.Integer, primary_key=True, autoincrement=True)
    assignment_id           = db.Column(db.Integer, db.ForeignKey("assignments.id"), nullable=False)
    student_id              = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)
    submission_text         = db.Column(db.Text, nullable=True)
    file_path               = db.Column(db.String(255), nullable=True)
    file_name               = db.Column(db.String(150), nullable=True)
    file_size               = db.Column(db.Integer, nullable=True)  # in bytes
    status                  = db.Column(db.String(20), default="submitted")  # 'submitted', 'graded', 'resubmitted'
    marks_awarded           = db.Column(db.Float, nullable=True)
    feedback                = db.Column(db.Text, nullable=True)
    graded_by               = db.Column(db.String(100), nullable=True)
    submitted_at            = db.Column(db.DateTime, default=datetime.utcnow)
    graded_at               = db.Column(db.DateTime, nullable=True)
    is_resubmission_allowed = db.Column(db.Boolean, default=False)

    # Relationships
    student                 = db.relationship("Student", backref="assignment_submissions", lazy=True)

    __table_args__ = (
        db.UniqueConstraint("assignment_id", "student_id", name="uq_assignment_student_submission"),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "assignment_id": self.assignment_id,
            "assignment_title": self.assignment.title if self.assignment else None,
            "subject_code": self.assignment.subject.subject_code if self.assignment and self.assignment.subject else None,
            "subject_name": self.assignment.subject.subject_name if self.assignment and self.assignment.subject else None,
            "max_marks": self.assignment.max_marks if self.assignment else None,
            "deadline": self.assignment.deadline.isoformat() if self.assignment and self.assignment.deadline else None,
            "student_id": self.student_id,
            "student_code": self.student.student_id if self.student else None,
            "student_name": self.student.name if self.student else None,
            "submission_text": self.submission_text,
            "file_path": self.file_path,
            "file_name": self.file_name,
            "file_size": self.file_size,
            "status": self.status,
            "marks_awarded": self.marks_awarded,
            "percentage": round((self.marks_awarded / self.assignment.max_marks) * 100.0, 1) if (self.marks_awarded is not None and self.assignment and self.assignment.max_marks > 0) else None,
            "feedback": self.feedback,
            "graded_by": self.graded_by,
            "submitted_at": self.submitted_at.isoformat() if self.submitted_at else None,
            "graded_at": self.graded_at.isoformat() if self.graded_at else None,
            "is_resubmission_allowed": self.is_resubmission_allowed,
        }

    def __repr__(self):
        return f"<AssignmentSubmission id={self.id} assignment={self.assignment_id} student={self.student_id}>"


class AssessmentScore(db.Model):
    __tablename__ = "assessment_scores"

    id               = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id       = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)
    subject_id       = db.Column(db.Integer, db.ForeignKey("subjects.id"), nullable=False)
    assessment_type  = db.Column(db.String(30), nullable=False)  # 'assignment', 'quiz', 'internal_assessment', 'midterm'
    assessment_title = db.Column(db.String(150), nullable=False)
    topic_name       = db.Column(db.String(120), nullable=True)
    max_marks        = db.Column(db.Float, default=100.0, nullable=False)
    marks_obtained   = db.Column(db.Float, nullable=False)
    percentage       = db.Column(db.Float, nullable=False)
    assessment_date  = db.Column(db.Date, default=date.today, nullable=False)
    assignment_id    = db.Column(db.Integer, db.ForeignKey("assignments.id"), nullable=True)
    created_at       = db.Column(db.DateTime, default=datetime.utcnow)

    # Relationships
    student          = db.relationship("Student", backref="assessment_scores", lazy=True)
    subject          = db.relationship("Subject", backref="assessment_scores", lazy=True)
    assignment_ref   = db.relationship("Assignment", foreign_keys=[assignment_id], lazy=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "student_id": self.student_id,
            "student_name": self.student.name if self.student else None,
            "subject_id": self.subject_id,
            "subject_code": self.subject.subject_code if self.subject else None,
            "subject_name": self.subject.subject_name if self.subject else None,
            "assessment_type": self.assessment_type,
            "assessment_title": self.assessment_title,
            "topic_name": self.topic_name,
            "max_marks": self.max_marks,
            "marks_obtained": self.marks_obtained,
            "percentage": self.percentage,
            "assessment_date": self.assessment_date.isoformat() if self.assessment_date else None,
            "assignment_id": self.assignment_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self):
        return f"<AssessmentScore {self.id}: {self.assessment_title} ({self.marks_obtained}/{self.max_marks})>"


class AssessmentMLPrediction(db.Model):
    __tablename__ = "assessment_ml_predictions"

    id                       = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id               = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)
    subject_id               = db.Column(db.Integer, db.ForeignKey("subjects.id"), nullable=True)
    predicted_marks          = db.Column(db.Float, nullable=False)
    historical_average       = db.Column(db.Float, nullable=False)
    trend_direction          = db.Column(db.String(20), nullable=False)  # 'improving', 'steady', 'declining'
    trend_value              = db.Column(db.Float, nullable=False)       # slope or delta score
    influencing_factors_json = db.Column(db.Text, nullable=False)        # JSON string of feature importances
    recommendations_json     = db.Column(db.Text, nullable=False)        # JSON string of recommendations
    is_synthetic             = db.Column(db.Boolean, default=False)
    created_at               = db.Column(db.DateTime, default=datetime.utcnow)

    # Relationships
    student                  = db.relationship("Student", backref="assessment_predictions", lazy=True)
    subject                  = db.relationship("Subject", foreign_keys=[subject_id], lazy=True)

    def to_dict(self) -> dict:
        import json
        return {
            "id": self.id,
            "student_id": self.student_id,
            "student_name": self.student.name if self.student else None,
            "subject_id": self.subject_id,
            "subject_code": self.subject.subject_code if self.subject else None,
            "subject_name": self.subject.subject_name if self.subject else None,
            "predicted_marks": self.predicted_marks,
            "historical_average": self.historical_average,
            "trend_direction": self.trend_direction,
            "trend_value": self.trend_value,
            "influencing_factors": json.loads(self.influencing_factors_json) if self.influencing_factors_json else {},
            "recommendations": json.loads(self.recommendations_json) if self.recommendations_json else [],
            "is_synthetic": self.is_synthetic,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self):
        return f"<AssessmentMLPrediction student={self.student_id} predicted={self.predicted_marks}>"
