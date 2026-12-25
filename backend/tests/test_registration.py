"""
test_registration.py  —  Module 1
====================================
Tests for the student registration API endpoints.

Coverage:
  ✓ Register a student without a photo (text fields only)
  ✓ Register a student with a valid photo
  ✓ Duplicate student_id returns 400
  ✓ Duplicate email returns 400
  ✓ Missing required field (student_id) returns 400
  ✓ Missing required field (name) returns 400
  ✓ Invalid photo file type returns 400
  ✓ GET /students returns the registered students
  ✓ GET /students/<id> returns the correct student
  ✓ GET /students/<id> for unknown ID returns 404
  ✓ DELETE /students/<id> soft-deletes and removes from list
  ✓ DELETE /students/<id> for unknown ID returns 404
  ✓ Deleted student is not returned in GET /students
"""

import io
import pytest
from werkzeug.datastructures import FileStorage


# ── Helpers ───────────────────────────────────────────────────────────────

def register(client, student_id="TEST001", name="Test Student",
             extra_fields=None, photo=None):
    """POST /api/registration/register with multipart form data."""
    data = {"student_id": student_id, "name": name}
    if extra_fields:
        data.update(extra_fields)
    if photo:
        data["photo"] = photo   # FileStorage object
    return client.post(
        "/api/registration/register",
        data=data,
        content_type="multipart/form-data",
    )


def make_image(fmt="jpeg") -> FileStorage:
    """Return a minimal valid in-memory image wrapped in a FileStorage."""
    jpeg_bytes = (
        b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
        b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
        b"\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\x1e==>"
        b"B?GIIJDA>IKGJHGG\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
        b"\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00"
        b"\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b"
        b"\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04"
        b"\x04\x00\x00\x01}\x01\x02\x03\x00\x04\x11\x05\x12!1A\x06\x13Qa"
        b'\x07"q\x142\x81\x91\xa1\x08#B\xb1\xc1\x15R\xd1\xf0$3br'
        b"\x82\t\n\x16\x17\x18\x19\x1a%&'()*456789:CDEFGHIJ"
        b"STUVWXYZ\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xf5\x0f\xff\xd9"
    )
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
        b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0c"
        b"IDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00"
        b"\x00\x00IEND\xaeB`\x82"
    )
    if fmt == "png":
        return FileStorage(
            stream=io.BytesIO(png_bytes),
            filename="photo.png",
            content_type="image/png",
        )
    return FileStorage(
        stream=io.BytesIO(jpeg_bytes),
        filename="photo.jpg",
        content_type="image/jpeg",
    )


def make_bad_file() -> FileStorage:
    """Return a non-image file wrapped in FileStorage."""
    return FileStorage(
        stream=io.BytesIO(b"not an image at all"),
        filename="hack.txt",
        content_type="text/plain",
    )


# ── Registration tests ────────────────────────────────────────────────────

class TestRegisterStudent:

    def test_register_without_photo(self, client):
        """Registering with just student_id and name succeeds."""
        res = register(client, student_id="U001", name="Alice")
        assert res.status_code == 201
        body = res.get_json()
        assert body["status"] == "success"
        assert body["data"]["student_id"] == "U001"
        assert body["data"]["name"] == "Alice"
        assert body["data"]["photo_path"] is None

    def test_register_with_photo(self, client):
        """Registering with a valid JPEG photo saves the file path."""
        res = register(client, student_id="U002", name="Bob",
                       photo=make_image("jpeg"))
        assert res.status_code == 201
        body = res.get_json()
        assert body["data"]["photo_path"] is not None
        assert body["data"]["photo_path"].endswith(".jpg") or \
               body["data"]["photo_path"].endswith(".jpeg")

    def test_register_with_png_photo(self, client):
        """PNG photos are also accepted."""
        res = register(client, student_id="U003", name="Carol",
                       photo=make_image("png"))
        assert res.status_code == 201
        assert res.get_json()["data"]["photo_path"].endswith(".png")

    def test_register_optional_fields(self, client):
        """Optional fields are stored when provided."""
        res = register(
            client,
            student_id="U004",
            name="Dave",
            extra_fields={
                "email": "dave@college.edu",
                "department": "Computer Science",
                "semester": "5",
            },
        )
        assert res.status_code == 201
        data = res.get_json()["data"]
        assert data["email"] == "dave@college.edu"
        assert data["department"] == "Computer Science"
        assert data["semester"] == 5

    def test_duplicate_student_id_returns_400(self, client):
        """Registering the same student_id twice returns 400."""
        register(client, student_id="U005", name="Eve")
        res = register(client, student_id="U005", name="Eve Copy")
        assert res.status_code == 400
        assert "already registered" in res.get_json()["message"].lower()

    def test_duplicate_email_returns_400(self, client):
        """Registering the same email twice returns 400."""
        register(client, student_id="U006", name="Frank",
                 extra_fields={"email": "shared@college.edu"})
        res = register(client, student_id="U007", name="Grace",
                       extra_fields={"email": "shared@college.edu"})
        assert res.status_code == 400
        assert "already registered" in res.get_json()["message"].lower()

    def test_missing_student_id_returns_400(self, client):
        """Omitting student_id returns 400."""
        res = client.post(
            "/api/registration/register",
            data={"name": "No ID"},
            content_type="multipart/form-data",
        )
        assert res.status_code == 400
        assert "student_id" in res.get_json()["message"].lower()

    def test_missing_name_returns_400(self, client):
        """Omitting name returns 400."""
        res = client.post(
            "/api/registration/register",
            data={"student_id": "U008"},
            content_type="multipart/form-data",
        )
        assert res.status_code == 400
        assert "name" in res.get_json()["message"].lower()

    def test_student_id_too_short_returns_400(self, client):
        """Student ID shorter than 3 characters returns 400."""
        res = register(client, student_id="AB", name="Short ID")
        assert res.status_code == 400

    def test_invalid_photo_type_returns_400(self, client):
        """Uploading a .txt file as a photo returns 400."""
        res = register(client, student_id="U009", name="Hacker",
                       photo=make_bad_file())
        assert res.status_code == 400
        assert "invalid file type" in res.get_json()["message"].lower()


# ── List students ─────────────────────────────────────────────────────────

class TestListStudents:

    def test_get_students_returns_200(self, client):
        """GET /students always returns 200 with a list."""
        res = client.get("/api/registration/students")
        assert res.status_code == 200
        body = res.get_json()
        assert body["status"] == "success"
        assert isinstance(body["data"], list)

    def test_registered_student_appears_in_list(self, client):
        """A freshly registered student appears in the list."""
        register(client, student_id="L001", name="List Student")
        res = client.get("/api/registration/students")
        ids = [s["student_id"] for s in res.get_json()["data"]]
        assert "L001" in ids

    def test_list_is_newest_first(self, client):
        """Students are returned newest-first."""
        register(client, student_id="L002", name="Older")
        register(client, student_id="L003", name="Newer")
        data = client.get("/api/registration/students").get_json()["data"]
        ids = [s["student_id"] for s in data]
        assert ids.index("L003") < ids.index("L002")


# ── Get single student ────────────────────────────────────────────────────

class TestGetStudent:

    def test_get_existing_student(self, client):
        """GET /students/<id> returns the correct student."""
        register(client, student_id="G001", name="Get Me")
        res = client.get("/api/registration/students/G001")
        assert res.status_code == 200
        body = res.get_json()
        assert body["data"]["student_id"] == "G001"
        assert body["data"]["name"] == "Get Me"

    def test_get_unknown_student_returns_404(self, client):
        """GET /students/<id> for a non-existent ID returns 404."""
        res = client.get("/api/registration/students/GHOST999")
        assert res.status_code == 404
        assert res.get_json()["status"] == "error"


# ── Delete student ────────────────────────────────────────────────────────

class TestDeleteStudent:

    def test_delete_existing_student(self, client):
        """DELETE /students/<id> returns 200."""
        register(client, student_id="D001", name="Delete Me")
        res = client.delete("/api/registration/students/D001")
        assert res.status_code == 200
        assert res.get_json()["status"] == "success"

    def test_deleted_student_not_in_list(self, client):
        """Deleted student does not appear in GET /students."""
        register(client, student_id="D002", name="Gone")
        client.delete("/api/registration/students/D002")
        ids = [s["student_id"] for s in
               client.get("/api/registration/students").get_json()["data"]]
        assert "D002" not in ids

    def test_deleted_student_returns_404_on_get(self, client):
        """GET /students/<id> returns 404 after soft-delete."""
        register(client, student_id="D003", name="Vanished")
        client.delete("/api/registration/students/D003")
        res = client.get("/api/registration/students/D003")
        assert res.status_code == 404

    def test_delete_unknown_student_returns_404(self, client):
        """DELETE /students/<id> for unknown ID returns 404."""
        res = client.delete("/api/registration/students/NOBODY")
        assert res.status_code == 404
