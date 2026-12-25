"""
Database initialisation.
Uses Flask-SQLAlchemy as the ORM layer on top of MySQL (PyMySQL driver).
"""

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def init_db(app):
    """Bind the SQLAlchemy instance to the Flask app."""
    db.init_app(app)
    with app.app_context():
        # Import all models so SQLAlchemy knows about them before create_all
        from ..models import student, subject, attendance_record, prediction, study_plan  # noqa: F401
        db.create_all()
