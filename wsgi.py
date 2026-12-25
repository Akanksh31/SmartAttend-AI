"""
wsgi.py — Production WSGI entry point
========================================
Used by gunicorn (Linux/Mac) or waitress (Windows):

    # Linux / Mac
    gunicorn --workers 4 --bind 0.0.0.0:5000 wsgi:app

    # Windows
    waitress-serve --port=5000 wsgi:app
"""

import os
from dotenv import load_dotenv

load_dotenv()

from backend.app import create_app

app = create_app()
