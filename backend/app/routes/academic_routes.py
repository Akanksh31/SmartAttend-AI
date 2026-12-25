"""
academic_routes.py
==================
Flask Blueprint for Academic Performance Prediction API.
Mounted at /api/academic

Endpoints:
  POST  /api/academic/predict     — Run forward inference for Setting A or Setting B
  GET   /api/academic/metadata    — Retrieve feature specs, valid ranges, and preset demo profiles
  GET   /api/academic/benchmark   — Retrieve benchmark evaluation comparison across all regressors
"""

from __future__ import annotations

from flask import Blueprint, request
from ..utils.response import success, error
from ..modules.academic.service import academic_service

academic_bp = Blueprint("academic", __name__)


@academic_bp.route("/predict", methods=["POST"])
def predict():
    """
    Predict final examination grade (G3, 0-20 scale) based on student features.

    Request JSON payload:
    {
        "mode": "mid" | "early",       // Optional, default: "mid"
        ...feature_fields...           // Either flat in body or nested under "data"
    }
    """
    if not request.is_json:
        return error("Request payload must be valid JSON with Content-Type: application/json.", 400)

    body = request.get_json(silent=True)
    if not body or not isinstance(body, dict):
        return error("Malformed or empty JSON payload.", 400)

    # Extract mode ('early' or 'mid')
    mode = str(body.get("mode", "mid")).strip().lower()
    if mode not in ("early", "mid"):
        return error("Invalid 'mode'. Allowed values are 'early' (Setting B) or 'mid' (Setting A).", 400)

    # Allow features to be either flat in body or nested in "data" / "features"
    feature_data = dict(body)
    if "data" in body and isinstance(body["data"], dict):
        feature_data.update(body["data"])
    elif "features" in body and isinstance(body["features"], dict):
        feature_data.update(body["features"])

    # Remove meta keys
    feature_data.pop("mode", None)
    feature_data.pop("data", None)
    feature_data.pop("features", None)

    try:
        result = academic_service.predict(raw_data=feature_data, mode=mode)
        return success(data=result, message="Academic performance prediction completed successfully.")
    except ValueError as val_err:
        return error(str(val_err), 400)
    except FileNotFoundError as fnf_err:
        return error("Trained academic model artifacts not available.", 503, details=str(fnf_err))
    except Exception as exc:
        return error("Unexpected error during academic prediction.", 500, details=str(exc))


@academic_bp.route("/metadata", methods=["GET"])
def metadata():
    """Retrieve feature definitions, categorical options, bounds, presets, and model comparison stats."""
    try:
        data = academic_service.get_metadata()
        return success(data=data, message="Academic metadata retrieved successfully.")
    except Exception as exc:
        return error("Failed to load academic metadata.", 500, details=str(exc))


@academic_bp.route("/benchmark", methods=["GET"])
def benchmark():
    """Retrieve full regression benchmark comparison report for Setting A and Setting B."""
    try:
        data = academic_service.get_comparison_report()
        return success(data=data, message="Academic regression benchmark report retrieved.")
    except FileNotFoundError as fnf_err:
        return error("Benchmark comparison report not found.", 404, details=str(fnf_err))
    except Exception as exc:
        return error("Failed to retrieve benchmark report.", 500, details=str(exc))
