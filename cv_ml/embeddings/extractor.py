"""
Embedding Extractor  —  Feature 2
===================================
Extracts a 128-d face embedding from an aligned face crop using
OpenCV's built-in SFace model (FaceRecognizerSF).

Model
-----
  File : cv_ml/face_detector/models/face_recognition_sface_2021dec.onnx
  Size : ~38 MB
  Input: 112 × 112 BGR image aligned by YuNet's alignCrop()
  Output: 128-d L2-normalised feature vector

Similarity scoring (cosine)
---------------------------
  score = FaceRecognizerSF.match(f1, f2, FR_COSINE)
  Returns a float in [−1, 1].  OpenCV's published threshold:
    score ≥ 0.363  →  same person   (FAR = 1 ×10⁻³)
    score ≥ 0.256  →  same person   (FAR = 1 ×10⁻²)
  We default to 0.363 (stricter) to avoid false positives
  in a classroom setting.

Why SFace over FaceNet/ArcFace?
--------------------------------
- Already available in OpenCV 5 (no extra library needed)
- Works with the same YuNet detector already in use (alignCrop() is the
  official glue between them)
- One ONNX file, no PyTorch/TensorFlow required
- Fast on CPU (~15 ms per embedding on a typical laptop)
"""

import os
import numpy as np

import cv2

# Model path — sibling directory: cv_ml/embeddings/ → ../face_detector/models/
_MODELS_DIR  = os.path.join(os.path.dirname(__file__),
                             "../face_detector/models")
_SFACE_PATH  = os.path.join(_MODELS_DIR,
                             "face_recognition_sface_2021dec.onnx")

# Published OpenCV SFace threshold (cosine similarity, FAR=1e-3)
COSINE_THRESHOLD = 0.363

# Embedding dimension produced by SFace
EMBEDDING_DIM = 128


class EmbeddingExtractor:
    """
    Extracts L2-normalised 128-d face embeddings using SFace.

    Usage
    -----
    extractor = EmbeddingExtractor()
    embedding = extractor.extract_from_aligned(aligned_crop)  # (128,)
    """

    def __init__(self):
        if not os.path.exists(_SFACE_PATH):
            raise FileNotFoundError(
                f"SFace model not found at: {_SFACE_PATH}\n"
                "Download it from:\n"
                "  https://github.com/opencv/opencv_zoo/raw/main/models/"
                "face_recognition_sface/face_recognition_sface_2021dec.onnx\n"
                "and place it in cv_ml/face_detector/models/"
            )
        self._model = cv2.FaceRecognizerSF_create(
            model=_SFACE_PATH, config=""
        )

    def extract_from_aligned(self, aligned_crop: np.ndarray) -> np.ndarray:
        """
        Extract a 128-d embedding from a pre-aligned face crop.

        Parameters
        ----------
        aligned_crop : np.ndarray
            112 × 112 BGR image produced by FaceRecognizerSF.alignCrop().

        Returns
        -------
        np.ndarray
            Shape (128,), L2-normalised.
        """
        feature = self._model.feature(aligned_crop)
        # feature() returns shape (1, 128) — squeeze to (128,) and ensure exact L2-normalisation
        vector = np.array(feature, dtype=np.float32).flatten()
        return self.l2_normalise(vector)

    def align_and_extract(
        self,
        frame: np.ndarray,
        face_row: np.ndarray,
    ) -> np.ndarray:
        """
        Align then extract embedding in one call.

        Parameters
        ----------
        frame    : full BGR frame
        face_row : one row from YuNet's detect() output —
                   a 1-D array [x, y, w, h, lm×10, score]

        Returns
        -------
        np.ndarray  shape (128,), L2-normalised
        """
        aligned = self._model.alignCrop(frame, face_row)
        return self.extract_from_aligned(aligned)

    def cosine_similarity(self, f1: np.ndarray, f2: np.ndarray) -> float:
        """
        Cosine similarity between two embeddings.
        Returns a float in [−1, 1].  ≥ 0.363 → same person.
        """
        score = self._model.match(
            f1.reshape(1, -1).astype(np.float32),
            f2.reshape(1, -1).astype(np.float32),
            cv2.FACE_RECOGNIZER_SF_FR_COSINE,
        )
        return float(score)

    @staticmethod
    def l2_normalise(vector: np.ndarray) -> np.ndarray:
        """L2-normalise a 1-D vector (kept for interface compatibility)."""
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector
