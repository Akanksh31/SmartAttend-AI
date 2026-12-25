"""
Application configuration settings.
Values are loaded from the .env file at the project root.

WHY load_dotenv() is called here with an explicit path
------------------------------------------------------
Python evaluates class bodies at import time.  If load_dotenv() is called
with no arguments it searches from the *current working directory*, which
may not be the project root when pytest or other tools run the code.
Anchoring the path to this file's location makes it reliable regardless of
where the process was started.
"""

import os
from urllib.parse import quote_plus
from dotenv import load_dotenv

# Anchor to project root: settings.py → config/ → app/ → backend/ → root
# That is 3 directory levels above this file's location.
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../")
)
load_dotenv(os.path.join(_project_root, ".env"), override=True)


def _db_uri() -> str:
    """
    Build the SQLAlchemy URI from environment variables.

    Called as a plain function (not inside a class body) so it runs
    *after* load_dotenv() has populated os.environ, guaranteeing the
    correct values are used — not defaults from a stale class expression.

    quote_plus() percent-encodes any special characters in the password
    (e.g. @, /, #) that would otherwise break the URI format.
    """
    user     = os.getenv("MYSQL_USER",     "root")
    password = os.getenv("MYSQL_PASSWORD", "")
    host     = os.getenv("MYSQL_HOST",     "localhost")
    port     = os.getenv("MYSQL_PORT",     "3306")
    database = os.getenv("MYSQL_DATABASE", "smart_attendance")
    return (
        f"mysql+pymysql://{user}:{quote_plus(password)}"
        f"@{host}:{port}/{database}"
    )


class Config:
    # ── Flask ──────────────────────────────────────────────────────
    SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")
    DEBUG      = os.getenv("DEBUG", "false").lower() == "true"

    # ── MySQL (individual values — useful for scripts/migrate.py) ──
    MYSQL_HOST     = os.getenv("MYSQL_HOST",     "localhost")
    MYSQL_PORT     = int(os.getenv("MYSQL_PORT", "3306"))
    MYSQL_USER     = os.getenv("MYSQL_USER",     "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "smart_attendance")

    # ── SQLAlchemy — built via the function above ──────────────────
    SQLALCHEMY_DATABASE_URI        = _db_uri()
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # ── File uploads ───────────────────────────────────────────────
    UPLOAD_FOLDER      = os.path.join(_project_root, "uploads", "student_photos")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024   # 16 MB

    # ── Face recognition ───────────────────────────────────────────
    FACE_RECOGNITION_THRESHOLD = float(os.getenv("FACE_RECOGNITION_THRESHOLD", "0.363"))
    EMBEDDINGS_PATH = os.path.join(_project_root, "cv_ml", "embeddings")

    # ── Liveness / anti-spoofing ───────────────────────────────────
    LIVENESS_THRESHOLD = float(os.getenv("LIVENESS_THRESHOLD", "0.50"))
    LIVENESS_MODEL_PATH = os.path.join(_project_root, "cv_ml", "liveness")

    # ── ML prediction ──────────────────────────────────────────────
    PREDICTION_MODEL_PATH = os.path.join(_project_root, "cv_ml", "prediction_models")


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False


class TestingConfig(Config):
    TESTING = True
    # SQLite in-memory — no MySQL required for the test suite
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    # Upload folder is overridden in conftest.py to a real temp directory
    UPLOAD_FOLDER      = os.path.join(_project_root, "uploads", "test_photos")
    WTF_CSRF_ENABLED   = False


class DevelopmentSQLiteConfig(Config):
    """
    Temporary local-development config using SQLite instead of MySQL.

    Use this when MySQL is unavailable (e.g. forgotten root password,
    MySQL not yet installed on a new machine).

    What changes compared to Config:
      - SQLALCHEMY_DATABASE_URI → file-based SQLite at project root
      - DEBUG stays True (inherited from nothing; set explicitly below)

    What stays the same:
      - All MySQL config variables are preserved in Config and untouched
      - UPLOAD_FOLDER, FACE_RECOGNITION_THRESHOLD, and all other settings
        are inherited unchanged from Config
      - Switching back to MySQL requires only reverting run.py (one line)

    SQLite compatibility notes for this project:
      - db.Enum columns are stored as VARCHAR — values are not validated
        at the DB level, but application-level validation in the service
        layer still applies, so behaviour is correct for Modules 1–8
      - The UniqueConstraint on attendance_records works identically
      - AUTOINCREMENT behaviour is the same
      - No migration scripts need to be run; db.create_all() builds the
        schema automatically on first startup

    Database file location:
      d:\\desktop\\smart attendance\\smart_attendance_dev.db
      (excluded from git via .gitignore)
    """
    DEBUG = True
    SQLALCHEMY_DATABASE_URI = (
        "sqlite:///" + os.path.join(_project_root, "smart_attendance_dev.db")
    )
