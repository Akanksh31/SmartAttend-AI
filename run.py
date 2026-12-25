"""
run.py — Development server entry point
=========================================
Start the Flask development server with:

    python run.py

For production use wsgi.py with gunicorn / waitress instead.

──────────────────────────────────────────────────────────────
DATABASE SWITCH
──────────────────────────────────────────────────────────────
By default this file uses DevelopmentSQLiteConfig (SQLite),
which requires no MySQL credentials and is safe for local dev.

When your MySQL root password is recovered:
  1. Change the import below from DevelopmentSQLiteConfig
     to Config (or DevelopmentConfig).
  2. Run:  python scripts/init_db.py
  3. Restart the server.

The MySQL configuration in settings.py and .env is untouched
throughout — only this one line needs to change.
──────────────────────────────────────────────────────────────
"""

import os
from dotenv import load_dotenv

load_dotenv()

from backend.app import create_app

# ── ACTIVE CONFIG ──────────────────────────────────────────────────────────
# SQLite (no MySQL needed)  ← current
# from backend.app.config.settings import DevelopmentSQLiteConfig
# app = create_app(DevelopmentSQLiteConfig)
#
# MySQL (restore this when MySQL is working)
# from backend.app.config.settings import Config
# app = create_app(Config)
# ──────────────────────────────────────────────────────────────────────────

from backend.app.config.settings import DevelopmentSQLiteConfig
app = create_app(DevelopmentSQLiteConfig)

if __name__ == "__main__":
    host  = os.getenv("FLASK_HOST", "127.0.0.1")
    port  = int(os.getenv("FLASK_PORT", 5000))
    debug = os.getenv("DEBUG", "true").lower() == "true"

    print(f"\n  Smart Attendance running on  http://{host}:{port}")
    print(f"  Database: SQLite  →  smart_attendance_dev.db")
    print("  Press Ctrl+C to quit\n")

    app.run(host=host, port=port, debug=debug)
