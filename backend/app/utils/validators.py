"""
Input validation helpers shared across modules.
"""

import re


def is_valid_email(email: str) -> bool:
    pattern = r"^[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email))


def is_valid_student_id(student_id: str) -> bool:
    """Alphanumeric, 5–20 characters."""
    return bool(re.match(r"^[A-Za-z0-9]{5,20}$", student_id))


def is_valid_image_extension(filename: str) -> bool:
    allowed = {"jpg", "jpeg", "png", "webp"}
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in allowed
