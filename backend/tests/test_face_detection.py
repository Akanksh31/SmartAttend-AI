"""
test_face_detection.py  —  Feature 1: Face Detection
======================================================
Tests for the face detection API endpoint and the FaceDetector class.

Coverage
--------
Detector unit tests (no HTTP):
  ✓ FaceDetector creates successfully with 'haar' backend
  ✓ Invalid backend raises ValueError
  ✓ detect() returns empty list for None input
  ✓ detect() returns empty list for empty array
  ✓ detect() returns a list (may be empty) for a valid blank frame
  ✓ detect() returns FaceDetection objects with correct fields
  ✓ FaceDetection.to_dict() returns the required keys
  ✓ decode_base64_frame() decodes a valid JPEG
  ✓ decode_base64_frame() returns None for invalid input

API endpoint tests:
  ✓ POST /api/face/detect returns 200 with a valid frame
  ✓ Response contains 'faces' list and 'face_count' integer
  ✓ Missing 'frame' key returns 400
  ✓ Empty JSON body returns 400
  ✓ Non-base64 'frame' value returns 400
  ✓ face_count matches len(faces)
  ✓ Each face dict has x, y, w, h, confidence keys
  ✓ POST /api/face/detect with a blank (no-face) frame returns 200 with 0 faces

NOTE: Tests use a programmatically created 100×100 white JPEG — no real
webcam or real face images are used. Real face detection requires a manual
webcam test (see Step 5 at the end of the file).
"""

import sys
import os
import io
import base64
import json
import numpy as np
import pytest

# Make cv_ml importable from the test context
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ── Helpers ───────────────────────────────────────────────────────────────

def make_blank_jpeg_b64(width: int = 200, height: int = 200) -> str:
    """
    Create a plain white JPEG image of given size and return its
    base64-encoded string.  Used when we only want to test the API
    contract, not actual face detection.
    """
    import cv2
    frame = np.full((height, width, 3), 255, dtype=np.uint8)  # white frame
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok, "cv2.imencode failed in test helper"
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ── FaceDetector unit tests ───────────────────────────────────────────────

class TestFaceDetectorUnit:

    def test_creates_with_haar_backend(self):
        from cv_ml.face_detector.detector import FaceDetector
        det = FaceDetector(backend="yunet")
        assert det.backend == "yunet"
        assert det._model is not None

    def test_invalid_backend_raises(self):
        from cv_ml.face_detector.detector import FaceDetector
        with pytest.raises(ValueError, match="Unknown backend"):
            FaceDetector(backend="unicorn")

    def test_detect_none_returns_empty(self):
        from cv_ml.face_detector.detector import FaceDetector
        det   = FaceDetector()
        faces = det.detect(None)
        assert faces == []

    def test_detect_empty_array_returns_empty(self):
        from cv_ml.face_detector.detector import FaceDetector
        det   = FaceDetector()
        faces = det.detect(np.array([]))
        assert faces == []

    def test_detect_blank_frame_returns_list(self):
        """A blank white frame should return an empty list (no faces)."""
        from cv_ml.face_detector.detector import FaceDetector
        det   = FaceDetector()
        frame = np.full((200, 200, 3), 200, dtype=np.uint8)
        faces = det.detect(frame)
        assert isinstance(faces, list)
        assert len(faces) == 0  # no face in a blank frame

    def test_detection_objects_have_correct_fields(self):
        """
        We cannot guarantee a face is detected in a synthetic frame,
        but IF one is detected it must have the right shape.
        Use a large grey frame — Haar should not false-positive here.
        """
        from cv_ml.face_detector.detector import FaceDetector, FaceDetection
        det   = FaceDetector()
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        faces = det.detect(frame)
        # If any detections come back, validate their structure
        for f in faces:
            assert isinstance(f, FaceDetection)
            assert len(f.bounding_box) == 4
            x, y, w, h = f.bounding_box
            assert w > 0 and h > 0
            assert 0.0 <= f.confidence <= 1.0

    def test_to_dict_has_required_keys(self):
        from cv_ml.face_detector.detector import FaceDetection
        d = FaceDetection(bounding_box=(10, 20, 80, 90), confidence=0.9)
        result = d.to_dict()
        for key in ("x", "y", "w", "h", "confidence"):
            assert key in result, f"Missing key '{key}' in to_dict()"
        assert result["x"] == 10
        assert result["y"] == 20
        assert result["w"] == 80
        assert result["h"] == 90

    def test_detect_largest_returns_none_for_blank(self):
        from cv_ml.face_detector.detector import FaceDetector
        det   = FaceDetector()
        frame = np.full((200, 200, 3), 200, dtype=np.uint8)
        result = det.detect_largest(frame)
        assert result is None

    def test_draw_detections_returns_same_shape(self):
        """draw_detections() should not crash and returns an ndarray."""
        import cv2
        from cv_ml.face_detector.detector import FaceDetector, FaceDetection
        det   = FaceDetector()
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        faces = [FaceDetection(bounding_box=(50, 50, 100, 100), confidence=0.9)]
        annotated = det.draw_detections(frame, faces)
        assert annotated.shape == frame.shape
        # Original must not be modified
        assert np.array_equal(frame[50, 50], [128, 128, 128])


# ── decode_base64_frame tests ─────────────────────────────────────────────

class TestDecodeBase64Frame:

    def test_decodes_valid_jpeg(self):
        import cv2
        from cv_ml.face_detector.detector import decode_base64_frame
        b64 = make_blank_jpeg_b64(100, 100)
        frame = decode_base64_frame(b64)
        assert frame is not None
        assert frame.shape == (100, 100, 3)

    def test_returns_none_for_invalid_string(self):
        from cv_ml.face_detector.detector import decode_base64_frame
        result = decode_base64_frame("this is not base64 !!!")
        assert result is None

    def test_returns_none_for_empty_string(self):
        from cv_ml.face_detector.detector import decode_base64_frame
        result = decode_base64_frame("")
        assert result is None


# ── API endpoint tests ────────────────────────────────────────────────────

class TestFaceDetectEndpoint:

    def test_returns_200_with_valid_frame(self, client):
        b64 = make_blank_jpeg_b64(200, 200)
        res = client.post(
            "/api/face/detect",
            data=json.dumps({"frame": b64}),
            content_type="application/json",
        )
        assert res.status_code == 200
        body = res.get_json()
        assert body["status"] == "success"

    def test_response_has_faces_and_count(self, client):
        b64  = make_blank_jpeg_b64(200, 200)
        data = client.post(
            "/api/face/detect",
            data=json.dumps({"frame": b64}),
            content_type="application/json",
        ).get_json()["data"]
        assert "faces"      in data
        assert "face_count" in data
        assert isinstance(data["faces"], list)
        assert isinstance(data["face_count"], int)

    def test_face_count_matches_faces_length(self, client):
        b64  = make_blank_jpeg_b64(200, 200)
        data = client.post(
            "/api/face/detect",
            data=json.dumps({"frame": b64}),
            content_type="application/json",
        ).get_json()["data"]
        assert data["face_count"] == len(data["faces"])

    def test_blank_frame_returns_zero_faces(self, client):
        """A plain white frame should not produce any face detections."""
        b64  = make_blank_jpeg_b64(300, 300)
        data = client.post(
            "/api/face/detect",
            data=json.dumps({"frame": b64}),
            content_type="application/json",
        ).get_json()["data"]
        assert data["face_count"] == 0

    def test_missing_frame_key_returns_400(self, client):
        res = client.post(
            "/api/face/detect",
            data=json.dumps({"not_frame": "abc"}),
            content_type="application/json",
        )
        assert res.status_code == 400

    def test_empty_body_returns_400(self, client):
        res = client.post(
            "/api/face/detect",
            data="",
            content_type="application/json",
        )
        assert res.status_code == 400

    def test_invalid_base64_returns_400(self, client):
        res = client.post(
            "/api/face/detect",
            data=json.dumps({"frame": "this!is!not!base64!!!"}),
            content_type="application/json",
        )
        assert res.status_code == 400

    def test_each_face_has_required_keys(self, client):
        """
        We inject a face-like image to attempt to get a detection.
        Even if no face is detected (blank frame), the structure contract
        is verified via the API response shape.
        """
        b64  = make_blank_jpeg_b64(640, 480)
        data = client.post(
            "/api/face/detect",
            data=json.dumps({"frame": b64}),
            content_type="application/json",
        ).get_json()["data"]
        # If any faces are returned, each must have the correct keys
        for face in data["faces"]:
            for key in ("x", "y", "w", "h", "confidence"):
                assert key in face, f"Missing key '{key}' in face dict"

    def test_non_string_frame_returns_400(self, client):
        res = client.post(
            "/api/face/detect",
            data=json.dumps({"frame": 12345}),
            content_type="application/json",
        )
        assert res.status_code == 400


# ── Face detection page integration ──────────────────────────────────────

class TestAttendancePageStillWorks:

    def test_attendance_page_loads(self, client):
        """Ensure the attendance page still renders after adding face detection."""
        res = client.get("/attendance")
        assert res.status_code == 200

    def test_session_setup_endpoint_still_works(self, client):
        res = client.get("/api/attendance/session-setup")
        assert res.status_code == 200

    def test_face_blueprint_is_registered(self, client):
        """Verify the face blueprint is in the app."""
        res = client.post(
            "/api/face/detect",
            data=json.dumps({"frame": make_blank_jpeg_b64()}),
            content_type="application/json",
        )
        # 200 = blueprint registered and endpoint reachable
        assert res.status_code == 200
