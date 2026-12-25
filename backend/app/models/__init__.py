# models package — import here for easy access
from .student import Student
from .subject import Subject
from .attendance_record import AttendanceRecord
from .prediction import AttendancePrediction
from .study_plan import (
    StudentStudyPlan,
    StudyTask,
    StudyPlanNotification,
    SubjectSyllabusTopic,
)
from .assessment import (
    Assignment,
    AssignmentSubmission,
    AssessmentScore,
    AssessmentMLPrediction,
)
