"""
Standardised JSON response helpers.
All API endpoints return { status, message, data } for consistency.
"""

from flask import jsonify


def success(data=None, message="OK", status_code=200):
    return jsonify({"status": "success", "success": True, "message": message, "data": data}), status_code


def error(message="An error occurred", status_code=400, details=None):
    return jsonify({"status": "error", "success": False, "message": message, "details": details}), status_code
