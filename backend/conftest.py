"""
conftest.py — pytest fixtures shared across all tests.

Uses SQLite in-memory database so no MySQL connection is required
when running the test suite.
"""

import os
import tempfile
import pytest

from backend.app import create_app
from backend.app.config.settings import TestingConfig


class _TestingConfig(TestingConfig):
    """Override upload folder to a real temp directory per test session."""
    pass


@pytest.fixture(scope="session")
def app():
    """Create application instance configured for testing."""
    # Create a temporary directory for photo uploads during tests
    tmp_dir = tempfile.mkdtemp(prefix="sa_test_uploads_")
    _TestingConfig.UPLOAD_FOLDER = tmp_dir

    application = create_app(config_class=_TestingConfig)
    yield application

    # Cleanup temp upload dir after all tests
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture(scope="session")
def client(app):
    """Flask test client."""
    return app.test_client()


@pytest.fixture(scope="session")
def runner(app):
    """Flask CLI test runner."""
    return app.test_cli_runner()


@pytest.fixture(scope="function")
def clean_db(app):
    """
    Provide a clean database state for each test function.
    Wraps the test in a transaction and rolls it back afterwards
    so tests are fully isolated.
    """
    from backend.app.config.database import db as _db
    with app.app_context():
        _db.session.begin_nested()
        yield _db
        _db.session.rollback()
