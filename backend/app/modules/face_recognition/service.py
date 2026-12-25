"""
Face Recognition Service  —  Features 2 & 3
=============================================
Provides two operations:

1. generate_embedding(student_id, photo_abs_path) → str (npy path)
   Called during registration (or on demand via the API) to create and
   persist a face embedding for a student from their registered photo.

2. recognise_frame(frame_b64) → list[dict]
   Called every ~1.5 s during an attendance session.
   Pipeline: decode → detect (YuNet) → align → extract (SFace) → match

Singleton pattern
-----------------
_detector, _extractor, and _store are module-level singletons loaded
once per process.  This avoids re-reading the ONNX models on every
request (~200 ms each).
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from ...utils.logger import get_logger

log = get_logger(__name__)

# ── Project-root insertion so cv_ml is importable ────────────────────────
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# ── Lazy-loaded singletons ────────────────────────────────────────────────
_detector  = None   # cv_ml.face_detector.detector.FaceDetector
_extractor = None   # cv_ml.embeddings.extractor.EmbeddingExtractor
_store     = None   # cv_ml.embeddings.store.EmbeddingStore


def _get_pipeline():
    """Return (detector, extractor, store) — loaded once per process."""
    global _detector, _extractor, _store

    if _detector is None:
        from cv_ml.face_detector.detector import FaceDetector
        _detector = FaceDetector(backend="yunet")
        log.info("FaceDetector loaded")

    if _extractor is None:
        from cv_ml.embeddings.extractor import EmbeddingExtractor
        _extractor = EmbeddingExtractor()
        log.info("EmbeddingExtractor (SFace) loaded")

    if _store is None:
        from cv_ml.embeddings.store import EmbeddingStore
        _store = EmbeddingStore()
        n = _store.load_all()
        log.info("EmbeddingStore loaded — %d embedding(s) in memory", n)

    return _detector, _extractor, _store


# ── Public API ────────────────────────────────────────────────────────────

def generate_embedding(student_id: str, photo_abs_path: str) -> str:
    """
    Generate a face embedding from a student's registered photo and save it.

    The photo must contain exactly one detectable face.  If YuNet detects
    no face, a ValueError is raised — the caller should prompt the user
    to re-upload a clear, well-lit frontal photo.

    Parameters
    ----------
    student_id     : str  — e.g. "1RUA25CSE0037"
    photo_abs_path : str  — absolute path to the JPEG/PNG on disk

    Returns
    -------
    str  — absolute path to the saved .npy embedding file

    Raises
    ------
    FileNotFoundError  if the photo file does not exist
    ValueError         if no face is detected in the photo
    """
    if not os.path.exists(photo_abs_path):
        raise FileNotFoundError(
            f"Photo not found: {photo_abs_path}"
        )

    frame = cv2.imread(photo_abs_path)
    if frame is None:
        raise ValueError(
            f"Could not read image at {photo_abs_path}. "
            "Check the file is a valid JPEG or PNG."
        )

    detector, extractor, store = _get_pipeline()

    detections = detector.detect(frame)
    if not detections:
        raise ValueError(
            f"No face detected in the photo for student '{student_id}'. "
            "Please upload a clear, well-lit frontal face photo."
        )

    # Use the largest detected face (most prominent in the photo)
    best = detections[0]

    # Build the YuNet-format detection row for alignCrop
    x, y, w, h = best.bounding_box
    lm = best.landmarks
    lm_flat = [
        lm["left_eye"][0],   lm["left_eye"][1],
        lm["right_eye"][0],  lm["right_eye"][1],
        lm["nose"][0],       lm["nose"][1],
        lm["left_mouth"][0], lm["left_mouth"][1],
        lm["right_mouth"][0],lm["right_mouth"][1],
    ]
    face_row = np.array(
        [x, y, w, h] + lm_flat + [best.confidence],
        dtype=np.float32
    )

    embedding = extractor.align_and_extract(frame, face_row)
    npy_path  = store.save(student_id, embedding)

    log.info(
        "Embedding saved for student '%s': %s (dim=%d)",
        student_id, npy_path, len(embedding),
    )
    return npy_path


def recognise_frame(frame_b64: str) -> list[dict]:
    """
    Detect and identify all faces in a base64-encoded camera frame.

    Pipeline
    --------
    1. Decode base64 → BGR numpy array
    2. Detect faces with YuNet
    3. For each face: align → extract 128-d SFace embedding
    4. Compare against EmbeddingStore; return student match or "unknown"

    Parameters
    ----------
    frame_b64 : str — raw base64 JPEG (no 'data:image/jpeg;base64,' prefix)

    Returns
    -------
    list[dict]  — one dict per detected face:
        {
          "student_id"  : str | None,   None if unknown
          "name"        : str | None,
          "similarity"  : float,        cosine similarity (0 if unknown)
          "is_known"    : bool,
          "bounding_box": {"x","y","w","h"},
        }

    Raises
    ------
    ValueError  if the frame cannot be decoded
    """
    from cv_ml.face_detector.detector import decode_base64_frame
    frame = decode_base64_frame(frame_b64)
    if frame is None:
        raise ValueError("Could not decode base64 frame.")

    detector, extractor, store = _get_pipeline()

    # Always reload the store before recognition so that embeddings registered
    # after the server started (or registered in a previous session) are
    # immediately visible.  load_all() is fast (~1 ms for <100 students).
    n = store.load_all()
    if n == 0:
        log.warning("No face embeddings found. Register students first.")

    detections = detector.detect(frame)
    results    = []

    for detection in detections:
        x, y, w, h = detection.bounding_box
        lm = detection.landmarks

        # Build YuNet-format row for alignCrop
        lm_flat = [
            lm["left_eye"][0],   lm["left_eye"][1],
            lm["right_eye"][0],  lm["right_eye"][1],
            lm["nose"][0],       lm["nose"][1],
            lm["left_mouth"][0], lm["left_mouth"][1],
            lm["right_mouth"][0],lm["right_mouth"][1],
        ]
        face_row = np.array(
            [x, y, w, h] + lm_flat + [detection.confidence],
            dtype=np.float32
        )

        try:
            embedding = extractor.align_and_extract(frame, face_row)
        except Exception as exc:
            log.warning("Embedding extraction failed for one face: %s", exc)
            results.append({
                "student_id":   None,
                "name":         None,
                "similarity":   0.0,
                "is_known":     False,
                "bounding_box": {"x": x, "y": y, "w": w, "h": h},
            })
            continue

        rec_threshold = float(os.getenv("FACE_RECOGNITION_THRESHOLD", "0.363"))
        match = store.find_closest(embedding, extractor, threshold=rec_threshold)
        if match:
            results.append({
                "student_id":   match["student_id"],
                "name":         None,           # caller resolves name from DB
                "similarity":   match["similarity"],
                "is_known":     True,
                "bounding_box": {"x": x, "y": y, "w": w, "h": h},
            })
        else:
            results.append({
                "student_id":   None,
                "name":         None,
                "similarity":   0.0,
                "is_known":     False,
                "bounding_box": {"x": x, "y": y, "w": w, "h": h},
            })

    return results


def reload_store() -> int:
    """Force-reload all embeddings from disk. Returns count loaded."""
    global _store
    if _store is None:
        _, _, store = _get_pipeline()
        return store.count()
    n = _store.load_all()
    log.info("Store reloaded: %d embedding(s)", n)
    return n
