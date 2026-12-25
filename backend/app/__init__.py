"""
Smart Multi-Face Attendance System
Backend Application Package
"""

import os
from flask import Flask, send_from_directory
from flask_cors import CORS
from .config.settings import Config
from .config.database import init_db


def create_app(config_class=Config):
    """Application factory pattern."""
    # Resolve template & static paths relative to this file
    base_dir = os.path.dirname(os.path.abspath(__file__))
    template_dir = os.path.join(base_dir, "../../frontend/templates")
    static_dir   = os.path.join(base_dir, "../../frontend/static")

    app = Flask(__name__,
                template_folder=template_dir,
                static_folder=static_dir)
    app.config.from_object(config_class)

    # Allow cross-origin requests from the browser during development
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    # Initialize database
    init_db(app)

    # ── Serve uploaded student photos ─────────────────────────────
    uploads_dir = os.path.abspath(
        os.path.join(base_dir, "../../uploads/student_photos")
    )

    @app.route("/uploads/student_photos/<path:filename>")
    def uploaded_photo(filename):
        return send_from_directory(uploads_dir, filename)

    # ── API blueprints ────────────────────────────────────────────
    from .routes.registration_routes import registration_bp
    from .routes.attendance_routes   import attendance_bp
    from .routes.analytics_routes    import analytics_bp
    from .routes.prediction_routes   import prediction_bp
    from .routes.subject_routes      import subjects_bp
    from .routes.face_routes         import face_bp
    from .routes.academic_routes     import academic_bp
    from .routes.learnmap_routes     import learnmap_bp
    from .routes.study_planner_routes import study_planner_bp
    from .routes.assessment_routes   import assessment_bp

    app.register_blueprint(registration_bp, url_prefix="/api/registration")
    app.register_blueprint(attendance_bp,   url_prefix="/api/attendance")
    app.register_blueprint(analytics_bp,    url_prefix="/api/analytics")
    app.register_blueprint(prediction_bp,   url_prefix="/api/prediction")
    app.register_blueprint(subjects_bp,     url_prefix="/api/subjects")
    app.register_blueprint(face_bp,         url_prefix="/api/face")
    app.register_blueprint(academic_bp,     url_prefix="/api/academic")
    app.register_blueprint(learnmap_bp,     url_prefix="/api/learnmap")
    app.register_blueprint(study_planner_bp, url_prefix="/api/study-planner")
    app.register_blueprint(assessment_bp,   url_prefix="/api/assessment")

    # ── Page blueprints (HTML rendering) ─────────────────────────
    from .routes.page_routes import pages_bp
    app.register_blueprint(pages_bp)

    return app
