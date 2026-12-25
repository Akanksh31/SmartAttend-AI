# Root conftest.py — makes the project root importable by pytest
# so `import backend.app` works from any test file.
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
