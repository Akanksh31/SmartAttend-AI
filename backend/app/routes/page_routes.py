"""
Page routes — serve the HTML dashboard pages.

All HTML pages are rendered here (server-side rendering via Jinja2).
API data is loaded client-side via JavaScript fetch calls to the
/api/* blueprints.
"""

from flask import Blueprint, render_template

pages_bp = Blueprint("pages", __name__)


@pages_bp.route("/")
@pages_bp.route("/dashboard")
def dashboard():
    return render_template("pages/dashboard.html")


@pages_bp.route("/registration")
def registration():
    return render_template("pages/registration.html")


@pages_bp.route("/attendance")
def attendance():
    return render_template("pages/attendance.html")


@pages_bp.route("/analytics")
def analytics():
    return render_template("pages/analytics.html")


@pages_bp.route("/prediction")
def prediction():
    return render_template("pages/prediction.html")


@pages_bp.route("/academic-performance")
def academic_performance():
    return render_template("pages/academic_performance.html")


@pages_bp.route("/learnmap")
def learnmap():
    return render_template("pages/learnmap.html")


@pages_bp.route("/study-planner")
def study_planner():
    return render_template("pages/study_planner.html")


@pages_bp.route("/assessments")
def assessments():
    return render_template("pages/assessments.html")


@pages_bp.route("/students")
def students():
    return render_template("pages/students.html")


@pages_bp.route("/subjects")
def subjects():
    return render_template("pages/subjects.html")
