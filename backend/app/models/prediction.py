"""
AttendancePrediction model.

Stores the output of the ML prediction engine so historical predictions
can be reviewed and compared against actual outcomes.
"""

from datetime import datetime
from ..config.database import db


class AttendancePrediction(db.Model):
    __tablename__ = "attendance_predictions"

    id                     = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id             = db.Column(db.Integer, db.ForeignKey("students.id"), nullable=False)
    subject_id             = db.Column(db.Integer, db.ForeignKey("subjects.id"), nullable=False)
    predicted_percentage   = db.Column(db.Float, nullable=False)    # e.g. 73.5
    risk_level             = db.Column(db.Enum("low", "medium", "high"), nullable=False)
    prediction_type        = db.Column(
        db.Enum("end_of_semester", "trend", "what_if"), nullable=False
    )
    what_if_classes_added  = db.Column(db.Integer, default=0)       # for what-if scenarios
    model_version          = db.Column(db.String(20))               # tracks which model was used
    created_at             = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return (f"<Prediction student={self.student_id} "
                f"subject={self.subject_id} risk={self.risk_level}>")
