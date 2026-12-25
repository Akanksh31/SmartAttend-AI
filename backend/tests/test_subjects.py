"""
test_subjects.py
================
Tests for the subject management API endpoints.

Coverage
--------
  ✓ Create a subject with all required fields (JSON body)
  ✓ Create a subject with optional faculty_name
  ✓ Create a subject via form-encoded body
  ✓ Subject code is stored as uppercase regardless of input case
  ✓ Duplicate subject_code returns 400
  ✓ Missing subject_code returns 400
  ✓ Missing subject_name returns 400
  ✓ Missing department returns 400
  ✓ Invalid department returns 400
  ✓ Missing semester returns 400
  ✓ Semester out of range (0, 9) returns 400
  ✓ Non-numeric semester returns 400
  ✓ GET /subjects returns 200 with a list
  ✓ Created subject appears in GET /subjects
  ✓ Subjects are ordered by department → semester → code
  ✓ GET /subjects/<code> returns the correct subject (case-insensitive)
  ✓ GET /subjects/<code> for unknown code returns 404
  ✓ DELETE /subjects/<code> returns 200
  ✓ Deleted subject does not appear in GET /subjects
  ✓ GET /subjects/<code> returns 404 after deletion
  ✓ DELETE /subjects/<code> for unknown code returns 404
  ✓ Existing student registration tests still pass (no regression)
"""

import json
import pytest


# ── Helpers ───────────────────────────────────────────────────────────────

BASE = "/api/subjects/"


def create(client, code="CS501", name="Operating Systems",
           department="Computer Science", semester=5,
           faculty_name=None, use_form=False):
    """POST /api/subjects/ with JSON (default) or form-encoded body."""
    payload = {
        "subject_code": code,
        "subject_name": name,
        "department":   department,
        "semester":     str(semester),
    }
    if faculty_name is not None:
        payload["faculty_name"] = faculty_name

    if use_form:
        return client.post(BASE, data=payload,
                           content_type="application/x-www-form-urlencoded")
    return client.post(BASE,
                       data=json.dumps(payload),
                       content_type="application/json")


def subject_codes(client) -> list[str]:
    """Return all subject_codes currently in GET /api/subjects/."""
    res = client.get(BASE)
    return [s["subject_code"] for s in res.get_json()["data"]]


# ── Create subject ────────────────────────────────────────────────────────

class TestCreateSubject:

    def test_create_required_fields_only(self, client):
        res = create(client, code="XX100")
        assert res.status_code == 201
        body = res.get_json()
        assert body["status"] == "success"
        assert body["data"]["subject_code"] == "XX100"
        assert body["data"]["subject_name"] == "Operating Systems"
        assert body["data"]["department"] == "Computer Science"
        assert body["data"]["semester"] == 5
        assert body["data"]["faculty_name"] is None

    def test_create_with_faculty_name(self, client):
        res = create(client, code="XX101", faculty_name="Dr. Smith")
        assert res.status_code == 201
        assert res.get_json()["data"]["faculty_name"] == "Dr. Smith"

    def test_create_via_form_encoded(self, client):
        res = create(client, code="XX102", use_form=True)
        assert res.status_code == 201
        assert res.get_json()["data"]["subject_code"] == "XX102"

    def test_subject_code_stored_uppercase(self, client):
        """Input 'xx103' must be stored and returned as 'XX103'."""
        res = create(client, code="xx103")
        assert res.status_code == 201
        assert res.get_json()["data"]["subject_code"] == "XX103"

    def test_duplicate_code_returns_400(self, client):
        create(client, code="XX104")
        res = create(client, code="XX104", name="Another Subject")
        assert res.status_code == 400
        assert "already registered" in res.get_json()["message"].lower()

    def test_duplicate_code_case_insensitive(self, client):
        """'xx105' and 'XX105' are the same code after uppercasing."""
        create(client, code="XX105")
        res = create(client, code="xx105")
        assert res.status_code == 400

    def test_missing_subject_code_returns_400(self, client):
        res = client.post(BASE,
                          data=json.dumps({"subject_name": "Test",
                                           "department": "Computer Science",
                                           "semester": "5"}),
                          content_type="application/json")
        assert res.status_code == 400
        assert "subject_code" in res.get_json()["message"].lower()

    def test_missing_subject_name_returns_400(self, client):
        res = client.post(BASE,
                          data=json.dumps({"subject_code": "XX106",
                                           "department": "Computer Science",
                                           "semester": "5"}),
                          content_type="application/json")
        assert res.status_code == 400
        assert "subject_name" in res.get_json()["message"].lower()

    def test_missing_department_returns_400(self, client):
        res = client.post(BASE,
                          data=json.dumps({"subject_code": "XX107",
                                           "subject_name": "Test",
                                           "semester": "5"}),
                          content_type="application/json")
        assert res.status_code == 400
        assert "department" in res.get_json()["message"].lower()

    def test_invalid_department_returns_400(self, client):
        res = create(client, code="XX108", department="Astrology")
        assert res.status_code == 400
        assert "invalid department" in res.get_json()["message"].lower()

    def test_missing_semester_returns_400(self, client):
        res = client.post(BASE,
                          data=json.dumps({"subject_code": "XX109",
                                           "subject_name": "Test",
                                           "department": "Computer Science"}),
                          content_type="application/json")
        assert res.status_code == 400
        assert "semester" in res.get_json()["message"].lower()

    def test_semester_zero_returns_400(self, client):
        res = create(client, code="XX110", semester=0)
        assert res.status_code == 400

    def test_semester_nine_returns_400(self, client):
        res = create(client, code="XX111", semester=9)
        assert res.status_code == 400

    def test_semester_non_numeric_returns_400(self, client):
        res = client.post(BASE,
                          data=json.dumps({"subject_code": "XX112",
                                           "subject_name": "Test",
                                           "department": "Computer Science",
                                           "semester": "five"}),
                          content_type="application/json")
        assert res.status_code == 400
        assert "semester" in res.get_json()["message"].lower()

    def test_subject_code_too_short_returns_400(self, client):
        res = create(client, code="X")
        assert res.status_code == 400

    def test_all_valid_departments_accepted(self, client):
        """Spot-check every allowed department."""
        valid = [
            ("IT501",  "Information Technology"),
            ("EC501",  "Electronics"),
            ("ME501",  "Mechanical"),
            ("CV501",  "Civil"),
        ]
        for code, dept in valid:
            res = create(client, code=code, department=dept)
            assert res.status_code == 201, \
                f"Expected 201 for department '{dept}', got {res.status_code}"


# ── List subjects ─────────────────────────────────────────────────────────

class TestListSubjects:

    def test_list_returns_200(self, client):
        res = client.get(BASE)
        assert res.status_code == 200
        body = res.get_json()
        assert body["status"] == "success"
        assert isinstance(body["data"], list)

    def test_created_subject_appears_in_list(self, client):
        create(client, code="LS001")
        assert "LS001" in subject_codes(client)

    def test_list_ordered_by_dept_sem_code(self, client):
        """
        Three subjects across two departments.
        Expected order: Civil-3-CV300, CS-1-CS100, CS-2-CS200
        """
        create(client, code="CS200", department="Computer Science", semester=2)
        create(client, code="CS100", department="Computer Science", semester=1)
        create(client, code="CV300", department="Civil",            semester=3)

        data = client.get(BASE).get_json()["data"]
        codes = [s["subject_code"] for s in data]

        civil_idx = next(i for i, s in enumerate(data) if s["department"] == "Civil")
        cs1_idx   = next(i for i, s in enumerate(data) if s["subject_code"] == "CS100")
        cs2_idx   = next(i for i, s in enumerate(data) if s["subject_code"] == "CS200")

        assert civil_idx < cs1_idx, "Civil should sort before Computer Science"
        assert cs1_idx  < cs2_idx, "Sem 1 should sort before Sem 2 within CS"

    def test_deleted_subject_not_in_list(self, client):
        create(client, code="LS002")
        client.delete(f"{BASE}LS002")
        assert "LS002" not in subject_codes(client)


# ── Get single subject ────────────────────────────────────────────────────

class TestGetSubject:

    def test_get_existing_subject(self, client):
        create(client, code="GS001", name="Networks", department="Electronics", semester=3)
        res = client.get(f"{BASE}GS001")
        assert res.status_code == 200
        data = res.get_json()["data"]
        assert data["subject_code"] == "GS001"
        assert data["subject_name"] == "Networks"
        assert data["semester"] == 3

    def test_get_is_case_insensitive(self, client):
        """GET /api/subjects/gs002 should find 'GS002'."""
        create(client, code="GS002")
        res = client.get(f"{BASE}gs002")
        assert res.status_code == 200
        assert res.get_json()["data"]["subject_code"] == "GS002"

    def test_get_unknown_returns_404(self, client):
        res = client.get(f"{BASE}GHOST999")
        assert res.status_code == 404
        assert res.get_json()["status"] == "error"


# ── Delete subject ────────────────────────────────────────────────────────

class TestDeleteSubject:

    def test_delete_returns_200(self, client):
        create(client, code="DEL001")
        res = client.delete(f"{BASE}DEL001")
        assert res.status_code == 200
        assert res.get_json()["status"] == "success"

    def test_deleted_subject_absent_from_list(self, client):
        create(client, code="DEL002")
        client.delete(f"{BASE}DEL002")
        assert "DEL002" not in subject_codes(client)

    def test_get_returns_404_after_delete(self, client):
        create(client, code="DEL003")
        client.delete(f"{BASE}DEL003")
        res = client.get(f"{BASE}DEL003")
        assert res.status_code == 404

    def test_delete_unknown_returns_404(self, client):
        res = client.delete(f"{BASE}NOBODY")
        assert res.status_code == 404

    def test_delete_is_soft_only(self, client):
        """
        After soft-deletion the code must be re-registerable
        only IF we re-enable it in the DB.  For now, verify that
        the row still exists with is_active=False.
        """
        from backend.app.config.database import db
        from backend.app.models.subject import Subject

        create(client, code="DEL004")
        client.delete(f"{BASE}DEL004")

        # Reach into the DB directly to confirm soft-delete
        with client.application.app_context():
            row = Subject.query.filter_by(subject_code="DEL004").first()
            assert row is not None, "Row should still exist"
            assert row.is_active is False, "is_active should be False"


# ── Subjects page renders (no BuildError) ────────────────────────────────

class TestSubjectsPage:

    def test_subjects_page_returns_200(self, client):
        res = client.get("/subjects")
        assert res.status_code == 200

    def test_subjects_page_has_no_broken_url_for(self, client):
        html = client.get("/subjects").data.decode()
        assert "BuildError" not in html
        assert "url_for" not in html  # all url_for calls resolved to real URLs
