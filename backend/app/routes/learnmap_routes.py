"""
learnmap_routes.py
==================
Flask Blueprint for LearnMap AI API:
Student Study Behaviour Clustering and Personalized Learning Recommendations.
Mounted at /api/learnmap

Endpoints:
  POST /api/learnmap/analyze   — Run K-Means cluster assignment and generate personalized recommendations
  GET  /api/learnmap/metadata  — Retrieve feature schemas, scales, and cluster profiles
"""

from __future__ import annotations

from flask import Blueprint, request
from ..utils.response import success, error
from ..modules.learnmap.service import learnmap_service

learnmap_bp = Blueprint("learnmap", __name__)


@learnmap_bp.route("/analyze", methods=["POST"])
def analyze():
    """
    Cluster student study behaviour and generate tailored recommendations.

    Request JSON payload (5 study metrics):
    {
        "study_hours_per_week": float,    // e.g. 16.0
        "revision_frequency": int/str,    // 1-4 or label (e.g. 3 or 'weekly')
        "practical_frequency": int/str,   // 1-4 or label (e.g. 3 or 'weekly')
        "attendance_percentage": float,   // e.g. 82.0
        "current_marks": float            // e.g. 74.0
    }
    """
    if not request.is_json:
        return error("Request payload must be valid JSON with Content-Type: application/json.", 400)

    body = request.get_json(silent=True)
    if not body or not isinstance(body, dict):
        return error("Malformed or empty JSON payload.", 400)

    # Allow flat body or nested under 'data' / 'features'
    data = dict(body)
    if "data" in body and isinstance(body["data"], dict):
        data.update(body["data"])
    elif "features" in body and isinstance(body["features"], dict):
        data.update(body["features"])

    data.pop("data", None)
    data.pop("features", None)

    try:
        result = learnmap_service.analyze_student(raw_data=data)
        return success(data=result, message="Study behaviour analysis completed successfully.")
    except ValueError as val_err:
        return error(str(val_err), 400)
    except FileNotFoundError as fnf_err:
        return error("Trained LearnMap clustering pipeline artifacts not available.", 503, details=str(fnf_err))
    except Exception as exc:
        return error("Unexpected error during study behaviour analysis.", 500, details=str(exc))


@learnmap_bp.route("/metadata", methods=["GET"])
def metadata():
    """Retrieve feature definitions, categorical options, scales, cluster profiles, and silhouette evaluation."""
    try:
        data = learnmap_service.get_metadata()
        return success(data=data, message="LearnMap metadata retrieved successfully.")
    except FileNotFoundError as fnf_err:
        return error("LearnMap metadata artifacts not found.", 503, details=str(fnf_err))
    except Exception as exc:
        return error("Failed to load LearnMap metadata.", 500, details=str(exc))
