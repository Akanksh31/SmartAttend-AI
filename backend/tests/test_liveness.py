"""
test_liveness.py  —  Feature 4: Liveness Detection
=====================================================
Tests for the LBP + FFT texture-based liveness detector.

Coverage
--------
LivenessDetector unit tests:
  ✓ check() returns the required keys on a valid crop
  ✓ check() returns is_live=False for a None frame (safe default)
  ✓ check() handles a frame with a bounding box that is too small
  ✓ check() handles a bounding box partially outside the frame
  ✓ lbp_score() returns a float in [0, 1]
  ✓ freq_score() returns a float in [0, 1]
  ✓ score_crop() returns detailed breakdown keys
  ✓ Threshold is respected: score below threshold → is_live=False
  ✓ Threshold is respected: score above threshold → is_live=True
  ✓ A uniform-colour crop scores differently from a high-texture crop
    (texture variance distinguishes printed photos from live faces)

Anti-spoofing service:
  ✓ check_liveness() is callable and returns expected keys
  ✓ check_liveness() does NOT raise NotImplementedError

API integration:
  ✓ POST /api/face/mark-attendance response includes is_spoofed field
  ✓ POST /api/face/mark-attendance response includes liveness_score field
  ✓ A blank frame (no face detected) returns empty results, not an error

Honest limitations documented in assertions:
  - We do NOT test that LBP reliably detects printed photos —
    this method is a heuristic and its accuracy is not guaranteed.
  - We DO test that the interface contract is met and it runs safely.
"""

import json
import sys
import os
import datetime
import numpy as np
import pytest

_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2


# ── Helpers ───────────────────────────────────────────────────────────────

def _random_face_like_crop(h=128, w=128) -> np.ndarray:
    """Synthetic BGR crop with random texture (simulates a live face)."""
    return np.random.randint(80, 180, (h, w, 3), dtype=np.uint8)


def _flat_crop(h=128, w=128, value=150) -> np.ndarray:
    """Uniform BGR crop (simulates a flat printed photo)."""
    return np.full((h, w, 3), value, dtype=np.uint8)


def _blank_b64(w=200, h=200) -> str:
    """Base64-encoded blank JPEG for API tests."""
    import base64
    frame = np.full((h, w, 3), 200, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", frame)
    return base64.b64encode(buf.tobytes()).decode()


def _make_subject(client, code="LV_SUB1"):
    res = client.post(
        "/api/subjects/",
        data=json.dumps({
            "subject_code": code, "subject_name": "Liveness Test",
            "department": "Computer Science", "semester": "5",
        }),
        content_type="application/json",
    )
    assert res.status_code == 201, res.get_json()
    return res.get_json()["data"]["id"]


# ── LivenessDetector unit tests ───────────────────────────────────────────

class TestLivenessDetector:

    def test_check_returns_required_keys(self):
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det    = LivenessDetector()
        frame  = _random_face_like_crop(480, 640)
        result = det.check(frame, (100, 100, 200, 200))
        assert "is_live"  in result
        assert "score"    in result
        assert "method"   in result
        assert result["method"] == "texture_lbp_fft"
        assert isinstance(result["is_live"], bool)
        assert 0.0 <= result["score"] <= 1.0

    def test_check_none_frame_returns_not_live(self):
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det    = LivenessDetector()
        result = det.check(None, (0, 0, 100, 100))
        assert result["is_live"] is False
        assert result["score"] == 0.0

    def test_check_too_small_crop_returns_not_live(self):
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det   = LivenessDetector()
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        # Ask for a crop smaller than the 20-px minimum
        result = det.check(frame, (0, 0, 10, 10))
        assert result["is_live"] is False

    def test_check_bbox_clamped_to_frame(self):
        """Bounding box extending outside frame should not raise."""
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det   = LivenessDetector()
        frame = _random_face_like_crop(100, 100)
        # bbox goes outside frame boundaries
        result = det.check(frame, (80, 80, 100, 100))
        assert "is_live" in result   # no exception

    def test_lbp_score_in_range(self):
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det  = LivenessDetector()
        crop = _random_face_like_crop()
        s    = det.lbp_score(crop)
        assert 0.0 <= s <= 1.0

    def test_freq_score_in_range(self):
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det  = LivenessDetector()
        crop = _random_face_like_crop()
        s    = det.freq_score(crop)
        assert 0.0 <= s <= 1.0

    def test_score_crop_returns_breakdown(self):
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det    = LivenessDetector()
        crop   = _random_face_like_crop()
        result = det.score_crop(crop)
        for key in ("lbp_score", "freq_score", "fused_score",
                    "is_live", "threshold"):
            assert key in result, f"Missing key: {key}"

    def test_threshold_respected_low(self):
        """A detector with threshold=1.0 never classifies anything as live."""
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det    = LivenessDetector(threshold=1.0)
        frame  = _random_face_like_crop(480, 640)
        result = det.check(frame, (100, 100, 200, 200))
        assert result["is_live"] is False

    def test_threshold_respected_high(self):
        """A detector with threshold=0.0 classifies everything as live."""
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det    = LivenessDetector(threshold=0.0)
        frame  = _random_face_like_crop(480, 640)
        result = det.check(frame, (100, 100, 200, 200))
        assert result["is_live"] is True

    def test_high_texture_scores_higher_than_flat(self):
        """
        A high-texture crop should score higher than a flat uniform crop.

        NOTE: This tests the direction of the heuristic, not its accuracy.
        A real printed photo may still score higher than a poorly-lit live
        face — this limitation is documented in liveness_detector.py.
        """
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det = LivenessDetector()

        # High-texture synthetic image (simulates live face noise)
        texture = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)

        # Flat uniform image (simulates a printed photo)
        flat    = np.full((128, 128, 3), 150, dtype=np.uint8)

        s_texture = det.lbp_score(texture)
        s_flat    = det.lbp_score(flat)

        assert s_texture > s_flat, (
            f"LBP score of high-texture ({s_texture:.4f}) should exceed "
            f"flat image ({s_flat:.4f})"
        )


# ── Anti-spoofing service tests ───────────────────────────────────────────

class TestAntiSpoofingService:

    def test_check_liveness_is_callable(self):
        from backend.app.modules.anti_spoofing.service import check_liveness
        frame  = _random_face_like_crop(480, 640)
        result = check_liveness(frame, (100, 100, 200, 200))
        assert "is_live" in result
        assert "score"   in result

    def test_check_liveness_does_not_raise_not_implemented(self):
        """check_liveness() must NOT raise NotImplementedError."""
        from backend.app.modules.anti_spoofing.service import check_liveness
        frame = _random_face_like_crop(480, 640)
        # If this raises NotImplementedError the test fails automatically
        result = check_liveness(frame, (0, 0, 200, 200))
        assert result is not None

    def test_check_liveness_safe_on_none_frame(self):
        from backend.app.modules.anti_spoofing.service import check_liveness
        result = check_liveness(None, (0, 0, 100, 100))
        assert result["is_live"] is False


# ── API integration tests ─────────────────────────────────────────────────

class TestMarkAttendanceLivenessFields:

    def test_blank_frame_returns_200_empty_results(self, client):
        """No face → empty results list, not an error."""
        sub_id = _make_subject(client, code="LV_SA1")
        today  = datetime.date.today().isoformat()
        res = client.post(
            "/api/face/mark-attendance",
            data=json.dumps({
                "frame": _blank_b64(300, 300),
                "subject_id":   sub_id,
                "session_date": today,
                "session_slot": "10:00-11:00",
            }),
            content_type="application/json",
        )
        assert res.status_code == 200
        body = res.get_json()
        assert body["data"]["results"] == []

    def test_response_includes_registered_count(self, client):
        sub_id = _make_subject(client, code="LV_SA2")
        today  = datetime.date.today().isoformat()
        res = client.post(
            "/api/face/mark-attendance",
            data=json.dumps({
                "frame": _blank_b64(),
                "subject_id":   sub_id,
                "session_date": today,
                "session_slot": "10:00-11:00",
            }),
            content_type="application/json",
        )
        assert res.status_code == 200
        body = res.get_json()["data"]
        assert "registered_count" in body
        assert "no_embeddings"    in body
        assert isinstance(body["registered_count"], int)
        assert isinstance(body["no_embeddings"], bool)

    def test_per_face_result_has_liveness_fields(self, client):
        """
        If any face is detected and returned, it must contain
        is_spoofed and liveness_score fields.
        We cannot guarantee a face is in a synthetic frame, so this
        test passes vacuously if the results list is empty.
        """
        sub_id = _make_subject(client, code="LV_SA3")
        today  = datetime.date.today().isoformat()
        res = client.post(
            "/api/face/mark-attendance",
            data=json.dumps({
                "frame": _blank_b64(640, 480),
                "subject_id":   sub_id,
                "session_date": today,
                "session_slot": "10:00-11:00",
            }),
            content_type="application/json",
        )
        assert res.status_code == 200
        for result in res.get_json()["data"]["results"]:
            assert "is_spoofed"     in result, "Missing is_spoofed"
            assert "liveness_score" in result, "Missing liveness_score"
            assert "action"         in result, "Missing action"
            # Spoof faces must never be marked present
            if result.get("is_spoofed"):
                assert result["status"] != "present", \
                    "Spoofed face should not be marked present"

    def test_missing_frame_still_returns_400(self, client):
        sub_id = _make_subject(client, code="LV_SA4")
        res = client.post(
            "/api/face/mark-attendance",
            data=json.dumps({
                "subject_id":   sub_id,
                "session_date": datetime.date.today().isoformat(),
                "session_slot": "10:00-11:00",
            }),
            content_type="application/json",
        )
        assert res.status_code == 400


# ── Bug fix regression tests ───────────────────────────────────────────────

class TestLivenessBugFixes:
    """
    Regression tests for specific issues:
      1. Real face incorrectly labelled SPOOF (due to FFT subtracting 0.70 & threshold mismatch).
      2. Printed photos passing as LIVE (and showing Unrecognised instead of SPOOF).
      3. Flat spoofs correctly rejected.
    """

    def test_real_student_photo_classified_as_live(self):
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det = LivenessDetector()

        photo_path = os.path.join(
            _project_root, "uploads", "student_photos",
            "1RUA25CSE0037_c0ff47485e0c44369e8888d6d7ea9dab.jpeg"
        )
        if not os.path.exists(photo_path):
            pytest.skip("Registered student photo not found")

        img = cv2.imread(photo_path)
        from cv_ml.face_detector.detector import FaceDetector
        fd = FaceDetector()
        faces = fd.detect(img)
        assert len(faces) > 0, "Face detector should find the face in student photo"

        bbox = faces[0].bounding_box
        result = det.check(img, bbox)
        assert result["is_live"] is True, f"Real face must be LIVE, got {result}"
        assert result["score"] >= 0.50, f"Real face score should be >= 0.50, got {result['score']}"

    def test_freq_score_positive_on_real_face(self):
        """Ensure FFT high-frequency score is not clipped to 0 on real faces."""
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det = LivenessDetector()

        photo_path = os.path.join(
            _project_root, "uploads", "student_photos",
            "1RUA25CSE0037_c0ff47485e0c44369e8888d6d7ea9dab.jpeg"
        )
        if not os.path.exists(photo_path):
            pytest.skip("Registered student photo not found")

        img = cv2.imread(photo_path)
        from cv_ml.face_detector.detector import FaceDetector
        fd = FaceDetector()
        faces = fd.detect(img)
        crop = faces[0].face_crop

        score = det.freq_score(crop)
        assert score > 0.5, f"freq_score should be > 0.5 on real face crop, got {score}"

    def test_printed_photo_simulation_classified_as_spoof(self):
        """A printed/re-photographed photo with print blur and compressed dynamic range is classified as SPOOF."""
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det = LivenessDetector()

        photo_path = os.path.join(
            _project_root, "uploads", "student_photos",
            "1RUA25CSE0037_c0ff47485e0c44369e8888d6d7ea9dab.jpeg"
        )
        if not os.path.exists(photo_path):
            pytest.skip("Registered student photo not found")

        img = cv2.imread(photo_path)
        # Simulate print blur and compressed dynamic range characteristic of paper prints
        printed_sim = cv2.GaussianBlur(img, (7, 7), 1.8)
        printed_sim = cv2.convertScaleAbs(printed_sim, alpha=0.70, beta=40)

        from cv_ml.face_detector.detector import FaceDetector
        fd = FaceDetector()
        faces = fd.detect(printed_sim)
        if not faces:
            pytest.skip("Detector missed simulated print face")

        bbox = faces[0].bounding_box
        result = det.check(printed_sim, bbox)
        assert result["is_live"] is False, f"Simulated printed photo must be classified as SPOOF, got {result}"
        assert result["score"] < det.threshold

    def test_flat_crop_classified_as_spoof(self):
        """Flat uniform surfaces must always be rejected as spoof."""
        from cv_ml.liveness.liveness_detector import LivenessDetector
        det = LivenessDetector()
        flat = _flat_crop(300, 300, value=140)
        result = det.check(flat, (50, 50, 150, 150))
        assert result["is_live"] is False
        assert result["score"] == 0.0
