"""
Face Detector  —  Feature 1
=============================
Implements face detection using OpenCV 5's built-in FaceDetectorYN
(YuNet — a lightweight CNN detector from the opencv_zoo).

Why FaceDetectorYN / YuNet?
----------------------------
- Bundled with OpenCV 5 (cv2.FaceDetectorYN_create)
- Only one small ONNX file (227 KB) — no heavy framework required
- Detects multiple faces per frame with 5 facial landmarks each
- Fast on CPU — ~30 ms per frame at 640×480
- More accurate than the old Haar Cascade, especially for rotated faces
- Replaces the now-removed cv2.CascadeClassifier from OpenCV 5

Model file
----------
  cv_ml/face_detector/models/face_detection_yunet_2023mar.onnx
  Source: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

Limitations (documented honestly):
- Requires roughly frontal face (profile faces detected less reliably)
- Confidence drops in very low light
- May miss faces smaller than ~30×30 px in the frame
- Not a biometric identifier — detection ≠ recognition

Interface
---------
The FaceDetection dataclass and FaceDetector class keep the same public
interface as the original scaffold so later modules (embedding, liveness)
can build on top without interface changes.
"""

import os
from dataclasses import dataclass, field

import cv2
import numpy as np


# ── Model path ────────────────────────────────────────────────────────────
_MODELS_DIR  = os.path.join(os.path.dirname(__file__), "models")
_YUNET_PATH  = os.path.join(_MODELS_DIR, "face_detection_yunet_2023mar.onnx")


# ── Data contract ─────────────────────────────────────────────────────────

@dataclass
class FaceDetection:
    """
    Represents a single detected face in a frame.

    Attributes
    ----------
    bounding_box : tuple[int, int, int, int]
        (x, y, w, h) in pixel coordinates.
    confidence : float
        Detection confidence score in [0, 1].
    landmarks : dict[str, tuple[int, int]]
        Five facial landmarks from YuNet:
        left_eye, right_eye, nose, left_mouth, right_mouth.
    face_crop : np.ndarray | None
        Cropped BGR face region, set after detection.
    """
    bounding_box: tuple
    confidence: float
    landmarks: dict = field(default_factory=dict)
    face_crop: object = None   # np.ndarray

    @property
    def x(self) -> int:
        return self.bounding_box[0]

    @property
    def y(self) -> int:
        return self.bounding_box[1]

    @property
    def w(self) -> int:
        return self.bounding_box[2]

    @property
    def h(self) -> int:
        return self.bounding_box[3]

    @property
    def area(self) -> int:
        return self.bounding_box[2] * self.bounding_box[3]

    def to_dict(self) -> dict:
        """Serialise to a JSON-safe dict for the API response."""
        return {
            "x":          self.x,
            "y":          self.y,
            "w":          self.w,
            "h":          self.h,
            "confidence": round(float(self.confidence), 4),
        }


# ── Detector ──────────────────────────────────────────────────────────────

class FaceDetector:
    """
    Face detector backed by OpenCV FaceDetectorYN (YuNet ONNX model).

    Usage
    -----
    detector = FaceDetector()
    faces    = detector.detect(frame)         # list[FaceDetection]
    largest  = detector.detect_largest(frame) # FaceDetection | None

    Parameters
    ----------
    confidence_threshold : float
        Minimum detection score to keep a face (default 0.6).
    nms_threshold : float
        Non-maximum suppression overlap threshold (default 0.3).
    """

    # Keep SUPPORTED_BACKENDS for interface compatibility with original design
    SUPPORTED_BACKENDS = ("yunet", "haar", "opencv_dnn", "mtcnn", "retinaface")

    def __init__(
        self,
        backend: str = "yunet",
        confidence_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        # Legacy Haar params kept for API compatibility — unused
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_face_size: tuple = (30, 30),
    ):
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unknown backend '{backend}'. "
                f"Choose from {self.SUPPORTED_BACKENDS}"
            )
        self.backend              = backend
        self.confidence_threshold = confidence_threshold
        self.nms_threshold        = nms_threshold
        self._model               = None
        self._input_size          = (320, 320)  # default; updated on each detect()

        if backend in ("yunet", "haar", "opencv_dnn"):
            self._load_yunet()
        # mtcnn / retinaface remain stubs until their dependencies are added

    # ── Model loading ─────────────────────────────────────────────────────

    def _load_yunet(self):
        """Load YuNet ONNX from the bundled model file."""
        if not os.path.exists(_YUNET_PATH):
            raise FileNotFoundError(
                f"YuNet model not found at: {_YUNET_PATH}\n"
                "Download it with:\n"
                "  python scripts/download_models.py\n"
                "or manually from:\n"
                "  https://github.com/opencv/opencv_zoo/raw/main/models/"
                "face_detection_yunet/face_detection_yunet_2023mar.onnx"
            )
        self._model = cv2.FaceDetectorYN_create(
            model=_YUNET_PATH,
            config="",
            input_size=self._input_size,
            score_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold,
            top_k=100,
        )

    def _load_model(self):
        """Public entry point for model loading (kept for interface compat)."""
        self._load_yunet()

    # ── Detection ─────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        """
        Detect all faces in a BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            OpenCV BGR image, shape (H, W, 3).

        Returns
        -------
        list[FaceDetection]
            Detected faces, sorted largest first.
            Returns [] if no faces found or frame is invalid.
        """
        if frame is None or frame.size == 0:
            return []
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            return []

        h, w = frame.shape[:2]
        if h < 10 or w < 10:
            return []

        # YuNet requires the input_size to match the frame dimensions
        self._model.setInputSize((w, h))

        _, raw = self._model.detect(frame)

        if raw is None or len(raw) == 0:
            return []

        detections = []
        for row in raw:
            # YuNet output: [x, y, w, h, landmark×10, confidence]
            x, y, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            score        = float(row[-1])

            # Clamp to frame boundaries
            x  = max(0, x);  y  = max(0, y)
            bw = min(bw, w - x);  bh = min(bh, h - y)
            if bw <= 0 or bh <= 0:
                continue

            # Extract 5 landmarks: (lx,ly), (rx,ry), (nx,ny), (lmx,lmy), (rmx,rmy)
            lm = row[4:14].reshape(5, 2).astype(int)
            landmarks = {
                "left_eye":    (int(lm[0][0]), int(lm[0][1])),
                "right_eye":   (int(lm[1][0]), int(lm[1][1])),
                "nose":        (int(lm[2][0]), int(lm[2][1])),
                "left_mouth":  (int(lm[3][0]), int(lm[3][1])),
                "right_mouth": (int(lm[4][0]), int(lm[4][1])),
            }

            face_crop = frame[y : y + bh, x : x + bw].copy()

            detections.append(FaceDetection(
                bounding_box=(x, y, bw, bh),
                confidence=score,
                landmarks=landmarks,
                face_crop=face_crop,
            ))

        detections.sort(key=lambda d: d.area, reverse=True)
        return detections

    def detect_largest(self, frame: np.ndarray) -> "FaceDetection | None":
        """Return only the largest detected face, or None."""
        faces = self.detect(frame)
        return faces[0] if faces else None

    # ── Utilities ─────────────────────────────────────────────────────────

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: list[FaceDetection],
        color: tuple = (0, 230, 118),   # green
        thickness: int = 2,
        draw_landmarks: bool = True,
    ) -> np.ndarray:
        """
        Draw bounding boxes (and optional landmarks) on a copy of the frame.

        Returns an annotated copy — the original is NOT modified.
        """
        annotated = frame.copy()
        for d in detections:
            x, y, bw, bh = d.bounding_box
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, thickness)

            label = f"{d.confidence:.0%}"
            cv2.putText(
                annotated, label, (x, max(y - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, thickness,
            )

            if draw_landmarks:
                for pt in d.landmarks.values():
                    cv2.circle(annotated, pt, 2, (0, 128, 255), -1)

        return annotated


# ── Frame decoding helper ─────────────────────────────────────────────────

def decode_base64_frame(b64_string: str) -> "np.ndarray | None":
    """
    Decode a base64-encoded JPEG/PNG frame from the browser canvas.

    Parameters
    ----------
    b64_string : str
        Raw base64 (without the 'data:image/jpeg;base64,' prefix).

    Returns
    -------
    np.ndarray | None  — BGR image, or None if decoding fails.
    """
    import base64
    if not b64_string:
        return None
    try:
        img_bytes = base64.b64decode(b64_string)
        arr       = np.frombuffer(img_bytes, dtype=np.uint8)
        frame     = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame   # None if imdecode can't parse the bytes
    except Exception:
        return None
