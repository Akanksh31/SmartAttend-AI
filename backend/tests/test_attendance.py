"""
test_attendance.py
==================
Tests for the Mark Attendance module.

Coverage
--------
Session setup endpoint
  ✓ GET /session-setup returns 200 with subjects and students lists
  ✓ subjects list contains id, subject_code, subject_name
  ✓ students list contains id, student_id, name
  ✓ Returns empty lists when no data exists (not an error)

Session validation endpoint
  ✓ Valid subject + date + slot returns 200
  ✓ Missing subject_id returns 400
  ✓ subject_id for non-existent subject returns 400
  ✓ Inactive subject returns 400
  ✓ Missing session_date returns 400
  ✓ Malformed date returns 400
  ✓ Missing session_slot returns 400
  ✓ Non-integer subject_id returns 400

Record attendance endpoint
  ✓ Valid record returns 201 with record details
  ✓ status defaults to "present" when omitted
  ✓ status "absent" is accepted
  ✓ status "late" is accepted
  ✓ Invalid status returns 400
  ✓ confidence and is_spoofed are stored correctly
  ✓ Missing student_id returns 400
  ✓ Missing subject_id returns 400
  ✓ Missing session_date returns 400
  ✓ Missing session_slot returns 400
  ✓ Malformed date returns 400
  ✓ Non-existent student returns 400
  ✓ Non-existent subject returns 400
  ✓ Inactive student returns 400

Duplicate prevention
  ✓ Second identical record returns 409
  ✓ Same student, different slot → 201 (allowed)
  ✓ Different student, same slot → 201 (allowed)

Records endpoint
  ✓ GET /records returns all records for a session
  ✓ Returns empty list for session with no records
  ✓ Missing subject_id returns 400
  ✓ Missing session_date returns 400
  ✓ Missing session_slot returns 400
  ✓ Records include student_id, name, status, confidence, marked_at

Summary endpoint
  ✓ GET /summary/<id> returns subject + students breakdown
  ✓ present_count, absent_count, total_conducted correct
  ✓ attendance_percentage calculated correctly
  ✓ Unknown subject_id returns 404

Frame mark endpoint (stub)
  ✓ POST /mark returns 501 with clear message

Attendance page
  ✓ GET /attendance returns 200
  ✓ No broken url_for in rendered HTML
"""

import json
import datetime
import pytest


# ── Fixtures / helpers ────────────────────────────────────────────────────

SUBJECTS_BASE  = "/api/subjects/"
ATT_BASE       = "/api/attendance/"
REG_BASE       = "/api/registration/"

TODAY = datetime.date.today().isoformat()
SLOT  = "09:00-10:00"
SLOT2 = "11:00-12:00"


def make_subject(client, code="AT_SUB1", name="Test Subject",
                 dept="Computer Science", sem=5):
    """Create a subject and return its numeric DB id."""
    res = client.post(
        SUBJECTS_BASE,
        data=json.dumps({
            "subject_code": code, "subject_name": name,
            "department": dept,  "semester": str(sem),
        }),
        content_type="application/json",
    )
    assert res.status_code == 201, f"Subject creation failed: {res.get_json()}"
    return res.get_json()["data"]["id"]


def make_student(client, sid="AT_S001", name="Attendance Student"):
    """Register a student and return its numeric DB id."""
    res = client.post(
        REG_BASE + "register",
        data={"student_id": sid, "name": name},
        content_type="multipart/form-data",
    )
    assert res.status_code == 201, f"Student creation failed: {res.get_json()}"
    return res.get_json()["data"]["id"]


def record(client, student_id, subject_id,
           date=TODAY, slot=SLOT, status="present",
           confidence=None, is_spoofed=False):
    """POST /api/attendance/record."""
    payload = {
        "student_id":   student_id,
        "subject_id":   subject_id,
        "session_date": date,
        "session_slot": slot,
        "status":       status,
        "is_spoofed":   is_spoofed,
    }
    if confidence is not None:
        payload["confidence"] = confidence
    return client.post(
        ATT_BASE + "record",
        data=json.dumps(payload),
        content_type="application/json",
    )


def validate(client, subject_id, date=TODAY, slot=SLOT):
    """POST /api/attendance/session/validate."""
    return client.post(
        ATT_BASE + "session/validate",
        data=json.dumps({
            "subject_id":   subject_id,
            "session_date": date,
            "session_slot": slot,
        }),
        content_type="application/json",
    )


# ── Session setup ─────────────────────────────────────────────────────────

class TestSessionSetup:

    def test_returns_200(self, client):
        res = client.get(ATT_BASE + "session-setup")
        assert res.status_code == 200
        assert res.get_json()["status"] == "success"

    def test_response_has_subjects_and_students_keys(self, client):
        data = client.get(ATT_BASE + "session-setup").get_json()["data"]
        assert "subjects" in data
        assert "students" in data

    def test_subjects_contains_required_fields(self, client):
        make_subject(client, code="SS_SUB1")
        subjects = client.get(ATT_BASE + "session-setup").get_json()["data"]["subjects"]
        assert len(subjects) >= 1
        s = next(x for x in subjects if x["subject_code"] == "SS_SUB1")
        assert "id"           in s
        assert "subject_code" in s
        assert "subject_name" in s

    def test_students_contains_required_fields(self, client):
        make_student(client, sid="SS_ST01")
        students = client.get(ATT_BASE + "session-setup").get_json()["data"]["students"]
        assert len(students) >= 1
        st = next(x for x in students if x["student_id"] == "SS_ST01")
        assert "id"         in st
        assert "student_id" in st
        assert "name"       in st

    def test_empty_db_returns_empty_lists_not_error(self, client):
        # We cannot guarantee DB is empty (session-scoped client),
        # but we CAN verify the shape is always a list
        data = client.get(ATT_BASE + "session-setup").get_json()["data"]
        assert isinstance(data["subjects"], list)
        assert isinstance(data["students"], list)


# ── Session validation ────────────────────────────────────────────────────

class TestSessionValidation:

    def test_valid_session_returns_200(self, client):
        sid = make_subject(client, code="SV_SUB1")
        res = validate(client, sid)
        assert res.status_code == 200
        body = res.get_json()
        assert body["data"]["subject_id"]   == sid
        assert body["data"]["session_date"] == TODAY
        assert body["data"]["session_slot"] == SLOT

    def test_missing_subject_id_returns_400(self, client):
        res = client.post(
            ATT_BASE + "session/validate",
            data=json.dumps({"session_date": TODAY, "session_slot": SLOT}),
            content_type="application/json",
        )
        assert res.status_code == 400

    def test_nonexistent_subject_returns_400(self, client):
        res = validate(client, subject_id=999999)
        assert res.status_code == 400
        assert "not found" in res.get_json()["message"].lower()

    def test_inactive_subject_returns_400(self, client):
        sid = make_subject(client, code="SV_INACT")
        # soft-delete it
        client.delete(f"{SUBJECTS_BASE}SV_INACT")
        res = validate(client, sid)
        assert res.status_code == 400

    def test_missing_session_date_returns_400(self, client):
        sid = make_subject(client, code="SV_SUB2")
        res = client.post(
            ATT_BASE + "session/validate",
            data=json.dumps({"subject_id": sid, "session_slot": SLOT}),
            content_type="application/json",
        )
        assert res.status_code == 400
        assert "session_date" in res.get_json()["message"].lower()

    def test_malformed_date_returns_400(self, client):
        sid = make_subject(client, code="SV_SUB3")
        res = validate(client, sid, date="not-a-date")
        assert res.status_code == 400

    def test_missing_slot_returns_400(self, client):
        sid = make_subject(client, code="SV_SUB4")
        res = client.post(
            ATT_BASE + "session/validate",
            data=json.dumps({"subject_id": sid, "session_date": TODAY}),
            content_type="application/json",
        )
        assert res.status_code == 400
        assert "session_slot" in res.get_json()["message"].lower()

    def test_non_integer_subject_id_returns_400(self, client):
        res = client.post(
            ATT_BASE + "session/validate",
            data=json.dumps({
                "subject_id": "not_an_int",
                "session_date": TODAY, "session_slot": SLOT,
            }),
            content_type="application/json",
        )
        assert res.status_code == 400


# ── Record attendance ─────────────────────────────────────────────────────

class TestRecordAttendance:

    def test_valid_record_returns_201(self, client):
        sub_id = make_subject(client, code="REC_SUB1")
        stu_id = make_student(client, sid="REC_ST01")
        res = record(client, stu_id, sub_id)
        assert res.status_code == 201
        data = res.get_json()["data"]
        assert data["student_id"] == stu_id
        assert data["subject_id"] == sub_id
        assert data["status"]     == "present"
        assert data["record_id"] is not None

    def test_default_status_is_present(self, client):
        sub_id = make_subject(client, code="REC_SUB2")
        stu_id = make_student(client, sid="REC_ST02")
        # omit status
        res = client.post(
            ATT_BASE + "record",
            data=json.dumps({
                "student_id": stu_id, "subject_id": sub_id,
                "session_date": TODAY, "session_slot": SLOT,
            }),
            content_type="application/json",
        )
        assert res.status_code == 201
        assert res.get_json()["data"]["status"] == "present"

    def test_status_absent_accepted(self, client):
        sub_id = make_subject(client, code="REC_SUB3")
        stu_id = make_student(client, sid="REC_ST03")
        res = record(client, stu_id, sub_id, status="absent")
        assert res.status_code == 201
        assert res.get_json()["data"]["status"] == "absent"

    def test_status_late_accepted(self, client):
        sub_id = make_subject(client, code="REC_SUB4")
        stu_id = make_student(client, sid="REC_ST04")
        res = record(client, stu_id, sub_id, status="late")
        assert res.status_code == 201
        assert res.get_json()["data"]["status"] == "late"

    def test_invalid_status_returns_400(self, client):
        sub_id = make_subject(client, code="REC_SUB5")
        stu_id = make_student(client, sid="REC_ST05")
        res = record(client, stu_id, sub_id, status="excused")
        assert res.status_code == 400
        assert "status" in res.get_json()["message"].lower()

    def test_confidence_and_spoofed_stored(self, client):
        sub_id = make_subject(client, code="REC_SUB6")
        stu_id = make_student(client, sid="REC_ST06")
        res = record(client, stu_id, sub_id, confidence=0.92, is_spoofed=False)
        assert res.status_code == 201
        data = res.get_json()["data"]
        assert abs(data["confidence"] - 0.92) < 0.001
        assert data["is_spoofed"] is False

    def test_is_spoofed_true_stored(self, client):
        sub_id = make_subject(client, code="REC_SUB7")
        stu_id = make_student(client, sid="REC_ST07")
        res = record(client, stu_id, sub_id, is_spoofed=True)
        assert res.status_code == 201
        assert res.get_json()["data"]["is_spoofed"] is True

    def test_missing_student_id_returns_400(self, client):
        sub_id = make_subject(client, code="REC_SUB8")
        res = client.post(
            ATT_BASE + "record",
            data=json.dumps({
                "subject_id": sub_id,
                "session_date": TODAY, "session_slot": SLOT,
            }),
            content_type="application/json",
        )
        assert res.status_code == 400
        assert "student_id" in res.get_json()["message"].lower()

    def test_missing_subject_id_returns_400(self, client):
        stu_id = make_student(client, sid="REC_ST08")
        res = client.post(
            ATT_BASE + "record",
            data=json.dumps({
                "student_id": stu_id,
                "session_date": TODAY, "session_slot": SLOT,
            }),
            content_type="application/json",
        )
        assert res.status_code == 400
        assert "subject_id" in res.get_json()["message"].lower()

    def test_missing_date_returns_400(self, client):
        sub_id = make_subject(client, code="REC_SUB9")
        stu_id = make_student(client, sid="REC_ST09")
        res = client.post(
            ATT_BASE + "record",
            data=json.dumps({
                "student_id": stu_id, "subject_id": sub_id,
                "session_slot": SLOT,
            }),
            content_type="application/json",
        )
        assert res.status_code == 400

    def test_missing_slot_returns_400(self, client):
        sub_id = make_subject(client, code="REC_SUBa")
        stu_id = make_student(client, sid="REC_ST10")
        res = client.post(
            ATT_BASE + "record",
            data=json.dumps({
                "student_id": stu_id, "subject_id": sub_id,
                "session_date": TODAY,
            }),
            content_type="application/json",
        )
        assert res.status_code == 400

    def test_malformed_date_returns_400(self, client):
        sub_id = make_subject(client, code="REC_SUBb")
        stu_id = make_student(client, sid="REC_ST11")
        res = record(client, stu_id, sub_id, date="tomorrow")
        assert res.status_code == 400

    def test_nonexistent_student_returns_400(self, client):
        sub_id = make_subject(client, code="REC_SUBc")
        res = record(client, student_id=999999, subject_id=sub_id)
        assert res.status_code == 400
        assert "not found" in res.get_json()["message"].lower()

    def test_nonexistent_subject_returns_400(self, client):
        stu_id = make_student(client, sid="REC_ST12")
        res = record(client, student_id=stu_id, subject_id=999999)
        assert res.status_code == 400
        assert "not found" in res.get_json()["message"].lower()

    def test_inactive_student_returns_400(self, client):
        sub_id = make_subject(client, code="REC_SUBd")
        stu_id = make_student(client, sid="REC_ST13")
        # soft-delete the student
        client.delete(f"{REG_BASE}students/REC_ST13")
        res = record(client, stu_id, sub_id)
        assert res.status_code == 400
        assert "not found" in res.get_json()["message"].lower()


# ── Duplicate prevention ──────────────────────────────────────────────────

class TestDuplicatePrevention:

    def test_duplicate_returns_409(self, client):
        sub_id = make_subject(client, code="DUP_SUB1")
        stu_id = make_student(client, sid="DUP_ST01")
        record(client, stu_id, sub_id)          # first — OK
        res = record(client, stu_id, sub_id)    # second — duplicate
        assert res.status_code == 409
        assert "already marked" in res.get_json()["message"].lower()

    def test_same_student_different_slot_allowed(self, client):
        sub_id = make_subject(client, code="DUP_SUB2")
        stu_id = make_student(client, sid="DUP_ST02")
        r1 = record(client, stu_id, sub_id, slot=SLOT)
        r2 = record(client, stu_id, sub_id, slot=SLOT2)
        assert r1.status_code == 201
        assert r2.status_code == 201

    def test_different_student_same_slot_allowed(self, client):
        sub_id = make_subject(client, code="DUP_SUB3")
        s1     = make_student(client, sid="DUP_ST03")
        s2     = make_student(client, sid="DUP_ST04")
        r1 = record(client, s1, sub_id)
        r2 = record(client, s2, sub_id)
        assert r1.status_code == 201
        assert r2.status_code == 201

    def test_same_student_different_date_allowed(self, client):
        sub_id    = make_subject(client, code="DUP_SUB4")
        stu_id    = make_student(client, sid="DUP_ST05")
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
        r1 = record(client, stu_id, sub_id, date=TODAY)
        r2 = record(client, stu_id, sub_id, date=yesterday)
        assert r1.status_code == 201
        assert r2.status_code == 201

    def test_duplicate_returns_correct_error_message(self, client):
        sub_id = make_subject(client, code="DUP_SUB5")
        stu_id = make_student(client, sid="DUP_ST06")
        record(client, stu_id, sub_id)
        msg = record(client, stu_id, sub_id).get_json()["message"]
        assert "already marked" in msg.lower()


# ── Records endpoint ──────────────────────────────────────────────────────

class TestGetRecords:

    def _url(self, subject_id, date=TODAY, slot=SLOT):
        return (f"{ATT_BASE}records"
                f"?subject_id={subject_id}"
                f"&session_date={date}"
                f"&session_slot={slot}")

    def test_returns_records_for_session(self, client):
        sub_id = make_subject(client, code="REC2_SUB1")
        s1     = make_student(client, sid="REC2_ST01")
        s2     = make_student(client, sid="REC2_ST02")
        record(client, s1, sub_id)
        record(client, s2, sub_id)
        res = client.get(self._url(sub_id))
        assert res.status_code == 200
        data = res.get_json()["data"]
        assert len(data) == 2

    def test_returns_empty_for_session_with_no_records(self, client):
        sub_id = make_subject(client, code="REC2_SUB2")
        res = client.get(self._url(sub_id))
        assert res.status_code == 200
        assert res.get_json()["data"] == []

    def test_record_shape_has_required_fields(self, client):
        sub_id = make_subject(client, code="REC2_SUB3")
        stu_id = make_student(client, sid="REC2_ST03")
        record(client, stu_id, sub_id, confidence=0.87)
        data = client.get(self._url(sub_id)).get_json()["data"]
        row = data[0]
        for field in ("record_id", "student_id", "name",
                      "status", "confidence", "is_spoofed", "marked_at"):
            assert field in row, f"Missing field '{field}' in record row"

    def test_missing_subject_id_returns_400(self, client):
        res = client.get(
            f"{ATT_BASE}records?session_date={TODAY}&session_slot={SLOT}"
        )
        assert res.status_code == 400

    def test_missing_session_date_returns_400(self, client):
        res = client.get(
            f"{ATT_BASE}records?subject_id=1&session_slot={SLOT}"
        )
        assert res.status_code == 400

    def test_missing_session_slot_returns_400(self, client):
        res = client.get(
            f"{ATT_BASE}records?subject_id=1&session_date={TODAY}"
        )
        assert res.status_code == 400

    def test_records_only_for_requested_slot(self, client):
        """Records for SLOT2 must not bleed into a query for SLOT."""
        sub_id = make_subject(client, code="REC2_SUB4")
        stu_id = make_student(client, sid="REC2_ST04")
        record(client, stu_id, sub_id, slot=SLOT2)
        data = client.get(self._url(sub_id, slot=SLOT)).get_json()["data"]
        assert data == []


# ── Summary endpoint ──────────────────────────────────────────────────────

class TestSummary:

    def test_summary_returns_200(self, client):
        sub_id = make_subject(client, code="SUM_SUB1")
        stu_id = make_student(client, sid="SUM_ST01")
        record(client, stu_id, sub_id)
        res = client.get(f"{ATT_BASE}summary/{sub_id}")
        assert res.status_code == 200
        body = res.get_json()["data"]
        assert "subject"  in body
        assert "students" in body

    def test_summary_counts_present_correctly(self, client):
        sub_id = make_subject(client, code="SUM_SUB2")
        stu_id = make_student(client, sid="SUM_ST02")
        # 2 sessions → present in both
        record(client, stu_id, sub_id, date=TODAY, slot=SLOT)
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
        record(client, stu_id, sub_id, date=yesterday, slot=SLOT)
        data = client.get(f"{ATT_BASE}summary/{sub_id}").get_json()["data"]
        student_row = next(
            s for s in data["students"] if s["student_id"] == "SUM_ST02"
        )
        assert student_row["present_count"]   == 2
        assert student_row["total_conducted"] == 2

    def test_summary_attendance_percentage(self, client):
        sub_id = make_subject(client, code="SUM_SUB3")
        stu_id = make_student(client, sid="SUM_ST03")
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
        # present in one, absent in another → 50 %
        record(client, stu_id, sub_id, date=TODAY,      slot=SLOT, status="present")
        record(client, stu_id, sub_id, date=yesterday,  slot=SLOT, status="absent")
        data = client.get(f"{ATT_BASE}summary/{sub_id}").get_json()["data"]
        row = next(s for s in data["students"] if s["student_id"] == "SUM_ST03")
        assert row["present_count"] == 1
        assert row["absent_count"]  == 1
        assert abs(row["attendance_percentage"] - 50.0) < 0.1

    def test_summary_subject_details_included(self, client):
        sub_id = make_subject(client, code="SUM_SUB4", name="Detail Subject")
        stu_id = make_student(client, sid="SUM_ST04")
        record(client, stu_id, sub_id)
        subj = client.get(f"{ATT_BASE}summary/{sub_id}").get_json()["data"]["subject"]
        assert subj["subject_code"] == "SUM_SUB4"
        assert subj["subject_name"] == "Detail Subject"
        assert "conducted" in subj

    def test_unknown_subject_returns_404(self, client):
        res = client.get(f"{ATT_BASE}summary/999999")
        assert res.status_code == 404

    def test_subject_with_no_records_no_students_row(self, client):
        """A subject with zero records has an empty students list."""
        sub_id = make_subject(client, code="SUM_SUB5")
        data = client.get(f"{ATT_BASE}summary/{sub_id}").get_json()["data"]
        assert data["students"] == []


# ── Mark endpoint (stub) ──────────────────────────────────────────────────

class TestMarkStub:

    def test_mark_returns_501(self, client):
        res = client.post(
            ATT_BASE + "mark",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert res.status_code == 501
        msg = res.get_json()["message"].lower()
        assert "not yet implemented" in msg or "modules 2" in msg

    def test_mark_body_is_descriptive(self, client):
        """The 501 response must explain what is needed, not just 'error'."""
        msg = client.post(
            ATT_BASE + "mark",
            data=json.dumps({}),
            content_type="application/json",
        ).get_json()["message"]
        assert len(msg) > 20  # not a one-word placeholder


# ── Attendance page render ────────────────────────────────────────────────

class TestAttendancePage:

    def test_page_returns_200(self, client):
        res = client.get("/attendance")
        assert res.status_code == 200

    def test_page_has_no_broken_url_for(self, client):
        html = client.get("/attendance").data.decode()
        assert "BuildError" not in html
        assert "url_for" not in html
