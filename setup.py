"""
setup.py
--------
Makes 'backend' and 'cv_ml' importable as packages when developing
without installing into site-packages.

Install in editable mode:
    pip install -e .
"""

from setuptools import setup, find_packages

setup(
    name="smart_attendance",
    version="0.1.0",
    packages=find_packages(exclude=["tests*", "docs*"]),
    python_requires=">=3.11",
)
