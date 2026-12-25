"""
Assessment and Assignment Management API Routes
===============================================
Blueprint mounted at /api/assessment
"""

import os
from flask import Blueprint, request, send_file, current_app
from ..utils.response import success, error
from ..modules.assessment.service import (
    create_assignment,
    update_assignment,
    delete_assignment,
    get_assignments,
    get_assignment_detail,
    submit_assignment,
    grade_submission,
    get_student_performance_analysis,
    generate_ai_assessment_recommendations,
    get_assessment_analytics,
    seed_demo_assessments_if_needed,
    UPLOAD_DIR,
)
from ..models.assessment import AssignmentSubmission
from ..models.student import Student

assessment_bp = Blueprint("assessment", __name__)


# ── Student Profiles Endpoint ─────────────────────────────────────────────────

@assessment_bp.route("/students", methods=["GET"])
def get_assessment_students():
    """Retrieve list of active students for assessment management."""
    try:
        students = Student.query.filter_by(is_active=True).order_by(Student.name.asc()).all()
        return success(
            data=[s.to_dict() for s in students],
            message=f"Retrieved {len(students)} active student(s)."
        )
    except Exception as exc:
        current_app.logger.exception("Error listing assessment students")
        return error("Could not retrieve students.", 500, details=str(exc))


# ── Subjects Endpoint ─────────────────────────────────────────────────────────

@assessment_bp.route("/subjects", methods=["GET"])
def get_assessment_subjects():
    """Retrieve active subjects for assessment management."""
    try:
        from ..modules.subjects.service import get_all_subjects
        subjects = get_all_subjects()
        return success(
            data=subjects,
            message=f"Retrieved {len(subjects)} active subject(s)."
        )
    except Exception as exc:
        current_app.logger.exception("Error listing assessment subjects")
        return error("Could not retrieve subjects.", 500, details=str(exc))



# ── Assignments Endpoints ─────────────────────────────────────────────────────

@assessment_bp.route("/assignments", methods=["GET"])
def list_assignments():
    """Retrieve all assignments, optionally filtered by subject or student."""
    try:
        subject_id = request.args.get("subject_id", type=int)
        student_id = request.args.get("student_id", type=int)
        items = get_assignments(subject_id=subject_id, student_id=student_id)
        return success(data=items, message=f"Retrieved {len(items)} assignment(s).")
    except Exception as exc:
        current_app.logger.exception("Error listing assignments")
        return error("Could not retrieve assignments.", 500, details=str(exc))


@assessment_bp.route("/assignments", methods=["POST"])
def add_assignment():
    """Faculty creates a new assignment."""
    if not request.is_json:
        return error("Request payload must be JSON.", 400)

    data = request.get_json(silent=True) or {}
    try:
        created = create_assignment(data)
        return success(data=created, message="Assignment created successfully.", status_code=201)
    except ValueError as val_err:
        return error(str(val_err), 400)
    except LookupError as lk_err:
        return error(str(lk_err), 404)
    except Exception as exc:
        current_app.logger.exception("Error creating assignment")
        return error("Could not create assignment.", 500, details=str(exc))


@assessment_bp.route("/assignments/<int:assignment_id>", methods=["GET"])
def get_assignment(assignment_id: int):
    """Retrieve assignment details and submissions."""
    try:
        student_id = request.args.get("student_id", type=int)
        detail = get_assignment_detail(assignment_id, student_id=student_id)
        return success(data=detail, message="Assignment retrieved successfully.")
    except LookupError as lk_err:
        return error(str(lk_err), 404)
    except Exception as exc:
        current_app.logger.exception(f"Error getting assignment #{assignment_id}")
        return error("Could not retrieve assignment.", 500, details=str(exc))


@assessment_bp.route("/assignments/<int:assignment_id>", methods=["PUT"])
def edit_assignment(assignment_id: int):
    """Faculty edits an assignment."""
    if not request.is_json:
        return error("Request payload must be JSON.", 400)

    data = request.get_json(silent=True) or {}
    try:
        updated = update_assignment(assignment_id, data)
        return success(data=updated, message="Assignment updated successfully.")
    except ValueError as val_err:
        return error(str(val_err), 400)
    except LookupError as lk_err:
        return error(str(lk_err), 404)
    except Exception as exc:
        current_app.logger.exception(f"Error updating assignment #{assignment_id}")
        return error("Could not update assignment.", 500, details=str(exc))


@assessment_bp.route("/assignments/<int:assignment_id>", methods=["DELETE"])
def remove_assignment(assignment_id: int):
    """Faculty deletes an assignment."""
    try:
        delete_assignment(assignment_id)
        return success(data={"id": assignment_id}, message="Assignment deleted successfully.")
    except LookupError as lk_err:
        return error(str(lk_err), 404)
    except Exception as exc:
        current_app.logger.exception(f"Error deleting assignment #{assignment_id}")
        return error("Could not delete assignment.", 500, details=str(exc))


# ── Student Submission & Grading ──────────────────────────────────────────────

@assessment_bp.route("/assignments/<int:assignment_id>/submit", methods=["POST"])
def submit_work(assignment_id: int):
    """Student uploads a file or submits text for an assignment."""
    try:
        student_id = None
        submission_text = None
        file_obj = None

        if request.content_type and "multipart/form-data" in request.content_type:
            student_id = request.form.get("student_id", type=int)
            submission_text = request.form.get("submission_text")
            if "file" in request.files:
                file_obj = request.files["file"]
        elif request.is_json:
            data = request.get_json(silent=True) or {}
            student_id = data.get("student_id")
            submission_text = data.get("submission_text")

        if not student_id:
            return error("student_id is required.", 400)

        result = submit_assignment(
            assignment_id=assignment_id,
            student_id=student_id,
            file_obj=file_obj,
            submission_text=submission_text,
        )
        return success(data=result, message="Assignment submitted successfully.", status_code=201)
    except ValueError as val_err:
        return error(str(val_err), 400)
    except LookupError as lk_err:
        return error(str(lk_err), 404)
    except Exception as exc:
        current_app.logger.exception("Error submitting assignment")
        return error("Could not submit assignment.", 500, details=str(exc))


@assessment_bp.route("/submissions/<int:submission_id>/grade", methods=["POST"])
def grade_student_submission(submission_id: int):
    """Faculty evaluates and awards marks and feedback for a student submission."""
    if not request.is_json:
        return error("Request payload must be JSON.", 400)

    data = request.get_json(silent=True) or {}
    marks = data.get("marks_awarded")
    if marks is None:
        return error("Field 'marks_awarded' is required.", 400)

    try:
        marks = float(marks)
    except (ValueError, TypeError):
        return error("Field 'marks_awarded' must be a valid number.", 400)

    feedback = data.get("feedback")
    graded_by = data.get("graded_by", "Faculty")

    try:
        graded = grade_submission(
            submission_id=submission_id,
            marks_awarded=marks,
            feedback=feedback,
            graded_by=graded_by,
        )
        return success(data=graded, message="Submission evaluated and marks awarded successfully.")
    except ValueError as val_err:
        return error(str(val_err), 400)
    except LookupError as lk_err:
        return error(str(lk_err), 404)
    except Exception as exc:
        current_app.logger.exception(f"Error grading submission #{submission_id}")
        return error("Could not grade submission.", 500, details=str(exc))


@assessment_bp.route("/submissions/download/<int:submission_id>", methods=["GET"])
def download_submission_file(submission_id: int):
    """Download the submitted assignment file."""
    sub = AssignmentSubmission.query.get(submission_id)
    if not sub or not sub.file_name:
        return error("Submission file not found.", 404)

    target_path = os.path.join(UPLOAD_DIR, sub.file_name)
    if not os.path.exists(target_path):
        return error("File artifact missing from storage.", 404)

    return send_file(target_path, as_attachment=True, download_name=sub.file_name)


# ── ML Performance Analysis & Recommendations ─────────────────────────────────

@assessment_bp.route("/student/<int:student_id>/performance", methods=["GET"])
def student_performance(student_id: int):
    """Retrieve ML Random Forest performance analysis and predicted marks."""
    subject_id = request.args.get("subject_id", type=int)
    try:
        analysis = get_student_performance_analysis(student_id, subject_id=subject_id)
        return success(data=analysis, message="Student performance analysis completed.")
    except LookupError as lk_err:
        return error(str(lk_err), 404)
    except Exception as exc:
        current_app.logger.exception(f"Error predicting performance for student #{student_id}")
        return error("Could not perform performance analysis.", 500, details=str(exc))


@assessment_bp.route("/student/<int:student_id>/recommendations", methods=["GET"])
def student_recommendations(student_id: int):
    """Retrieve personalized AI assessment recommendations based on historical data."""
    subject_id = request.args.get("subject_id", type=int)
    try:
        recs = generate_ai_assessment_recommendations(student_id, subject_id=subject_id)
        return success(data=recs, message="AI assessment recommendations generated.")
    except LookupError as lk_err:
        return error(str(lk_err), 404)
    except Exception as exc:
        current_app.logger.exception(f"Error generating recommendations for student #{student_id}")
        return error("Could not generate recommendations.", 500, details=str(exc))


@assessment_bp.route("/analytics", methods=["GET"])
def analytics():
    """Retrieve multi-dimensional assessment analytics."""
    student_id = request.args.get("student_id", type=int)
    subject_id = request.args.get("subject_id", type=int)
    try:
        data = get_assessment_analytics(student_id=student_id, subject_id=subject_id)
        return success(data=data, message="Assessment analytics compiled successfully.")
    except Exception as exc:
        current_app.logger.exception("Error loading assessment analytics")
        return error("Could not compile assessment analytics.", 500, details=str(exc))


@assessment_bp.route("/seed-demo-data", methods=["POST"])
def seed_demo_data():
    """Populate baseline realistic assessment scores for testing."""
    data = request.get_json(silent=True) or {}
    student_id = data.get("student_id", 1)
    try:
        count = seed_demo_assessments_if_needed(int(student_id))
        return success(data={"seeded_count": count}, message=f"Seeded assessment records for student #{student_id}.")
    except Exception as exc:
        return error(f"Failed to seed demo data: {exc}", 500)
