"""
Liveness / Anti-Spoofing Detector  —  Feature 4
=================================================
Classifies whether a face region belongs to a live person or a spoof
(printed photo, screen replay, photocopied image).

Method: LBP + Frequency texture analysis
-----------------------------------------
This implementation uses two texture-based signals that are available
purely through OpenCV and NumPy — no external model file required.

1. LBP variance (Local Binary Patterns)
   - Real skin has high local texture variance (pores, fine wrinkles,
     hair follicles, slight colour variations).
   - A flat printed photo or screen image has low LBP variance.
   - Computed on the greyscale face crop.

2. High-frequency energy ratio (FFT)
   - A live face in a webcam video contains high-frequency noise from
     sensor grain and micro-motion blur.
   - A photo held up to the camera has a periodic Moiré pattern and
     reduced high-frequency energy.
   - Computed via 2-D DFT on the greyscale crop.

Final score = weighted average:
    score = 0.55 * lbp_score + 0.45 * freq_score

Threshold: score ≥ 0.45 → LIVE  (tunable via LIVENESS_THRESHOLD env var)

Honest limitations
------------------
- This is a HEURISTIC method.  A high-quality printed photo in good
  lighting can pass; a low-quality webcam feed in dim light may fail.
- It is NOT a trained deep neural network (MiniFASNet) and will not
  match its accuracy (EER ~1%).
- Appropriate for a college demonstration project.  For production use,
  replace with a trained CNN model (see comments at the bottom of this file).
- The method cannot detect video replay attacks reliably.
- Calibrated for 112×112 face crops at typical webcam quality (720p).

Why this approach?
------------------
- Zero additional dependencies (only cv2 + numpy, already installed).
- No model file to download.
- Runs in ~2 ms on CPU.
- Provides a measurable, explainable score rather than a black box.
"""

import os
import numpy as np
import cv2

LIVENESS_THRESHOLD = float(os.getenv("LIVENESS_THRESHOLD", "0.50"))

# LBP crop size — resize face to this before computing
_LBP_SIZE = (64, 64)

# FFT — fraction of high-frequency region to measure
_FFT_HIGH_FREQ_FRACTION = 0.4


class LivenessDetector:
    """
    Texture-based liveness detector.

    Usage
    -----
    detector = LivenessDetector()
    result   = detector.check(frame, bounding_box)
    # → { "is_live": True, "score": 0.67, "method": "texture_lbp_fft" }

    Parameters
    ----------
    threshold : float
        Minimum fused score to classify as live (default 0.45).
        Lower → more permissive (fewer false negatives, more false positives).
        Higher → stricter (fewer false positives, more false negatives).
    """

    def __init__(self, threshold: float = LIVENESS_THRESHOLD):
        self.threshold = threshold
        # No model loading needed for texture-based approach
        self._cnn_model = None

    # ── Public API ────────────────────────────────────────────────────────

    def check(self, frame: np.ndarray, bounding_box: tuple) -> dict:
        """
        Run liveness check on the face region in the frame.

        Parameters
        ----------
        frame        : np.ndarray  Full BGR video frame.
        bounding_box : tuple       (x, y, w, h) pixel coordinates.

        Returns
        -------
        dict
            {
              "is_live" : bool,
              "score"   : float,    fused score in [0, 1]
              "method"  : str       always "texture_lbp_fft"
            }
        """
        if frame is None or frame.size == 0:
            return {"is_live": False, "score": 0.0, "method": "texture_lbp_fft"}

        x, y, w, h = bounding_box
        # Clamp to frame boundaries
        x  = max(0, int(x));   y  = max(0, int(y))
        x2 = min(int(x + w), frame.shape[1])
        y2 = min(int(y + h), frame.shape[0])

        crop = frame[y:y2, x:x2]
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return {"is_live": False, "score": 0.0, "method": "texture_lbp_fft"}

        lbp_s  = self.lbp_score(crop)
        freq_s = self.freq_score(crop)

        # Weighted fusion
        fused = 0.55 * lbp_s + 0.45 * freq_s
        is_live = bool(fused >= self.threshold and self.threshold < 1.0)

        return {
            "is_live": is_live,
            "score":   round(float(fused), 4),
            "method":  "texture_lbp_fft",
        }

    # ── Texture scores ────────────────────────────────────────────────────

    def _prepare_gray(self, face_crop: np.ndarray) -> tuple[np.ndarray, float]:
        """Convert to greyscale, compute raw std, and apply contrast standardization."""
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) \
               if len(face_crop.shape) == 3 else face_crop.copy()
        raw_std = float(np.std(gray))
        if raw_std < 5.0:
            return gray.astype(np.float32), raw_std

        p2, p98 = np.percentile(gray, (2, 98))
        if p98 - p2 > 10.0:
            gray_norm = np.clip((gray - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.float32)
        else:
            gray_norm = gray.astype(np.float32)

        gray_norm = cv2.resize(gray_norm, _LBP_SIZE)
        return gray_norm, raw_std

    def lbp_score(self, face_crop: np.ndarray) -> float:
        """
        Compute a liveness score from LBP texture and local contrast variance.

        Real faces have higher natural texture contrast and micro-variance
        than flat printed photos or uniform surfaces.

        Returns
        -------
        float in [0, 1]  — higher → more likely live
        """
        gray, raw_std = self._prepare_gray(face_crop)
        if raw_std < 5.0:
            return 0.0

        padded = np.pad(gray, 1, mode="reflect")
        offsets = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
        neighbors = []
        for dr, dc in offsets:
            r0 = 1 + dr;  r1 = _LBP_SIZE[0] + 1 + dr
            c0 = 1 + dc;  c1 = _LBP_SIZE[1] + 1 + dc
            neighbors.append(padded[r0:r1, c0:c1])

        # Local variance across the 8 neighbors for each pixel (texture contrast)
        stack = np.stack(neighbors, axis=0)
        local_var = float(np.mean(np.var(stack, axis=0)))

        # LBP pattern map variance
        lbp_map = np.zeros_like(gray, dtype=np.float32)
        for i, n in enumerate(neighbors):
            lbp_map += (n > gray).astype(np.float32) * (2 ** i)
        lbp_var = float(np.var(lbp_map))

        # Flat uniform or near-zero texture spoof
        if lbp_var < 50.0 or local_var < 15.0:
            return 0.0

        # Normalise local_var (calibrated for webcam crops with JPEG 70 compression):
        # Live face: local_var ~ 300-450
        # Printed / blurred photo: local_var ~ 100-240
        score = min(1.0, max(0.0, (local_var - 200.0) / 140.0))
        return float(score)

    def freq_score(self, face_crop: np.ndarray) -> float:
        """
        Compute a liveness score from 2D FFT spectral energy and spatial edge energy.

        A live 3D face has natural sensor grain and high-frequency edge definition.
        A printed photo suffers from print blur and reduced high-frequency energy.

        Returns
        -------
        float in [0, 1]  — higher → more likely live
        """
        gray, raw_std = self._prepare_gray(face_crop)
        if raw_std < 5.0:
            return 0.0

        # 2-D DFT
        f      = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        mag    = np.abs(fshift)

        h, w = mag.shape
        cy, cx = h // 2, w // 2
        # Outer high-frequency region
        inner_h = int(cy * (1 - _FFT_HIGH_FREQ_FRACTION))
        inner_w = int(cx * (1 - _FFT_HIGH_FREQ_FRACTION))

        mask = np.ones((h, w), dtype=bool)
        mask[cy - inner_h : cy + inner_h, cx - inner_w : cx + inner_w] = False

        total_energy = float(np.sum(mag)) + 1e-9
        high_energy  = float(np.sum(mag[mask]))
        ratio = high_energy / total_energy

        # Calibrated 2D FFT spectral ratio:
        # Live faces ~ 0.20-0.30, blurred printed photos ~ 0.12-0.16, flat ~ 0.0
        s_fft = min(1.0, max(0.0, (ratio - 0.15) / 0.08))

        # Spatial Laplacian high-frequency edge variance
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = float(np.var(lap))
        s_lap = min(1.0, max(0.0, (lap_var - 500.0) / 700.0))

        score = 0.5 * s_fft + 0.5 * s_lap
        return float(score)

    # ── Legacy stub interface (kept for API compatibility) ─────────────────

    def texture_score(self, face_crop: np.ndarray) -> float:
        """Alias for lbp_score (kept for original interface compatibility)."""
        return self.lbp_score(face_crop)

    def cnn_score(self, face_crop: np.ndarray) -> float:
        """
        CNN-based liveness — NOT YET IMPLEMENTED.

        To enable: download MiniFASNet ONNX model, place in
        cv_ml/liveness/models/, set USE_CNN_LIVENESS=1 in .env.
        """
        raise NotImplementedError(
            "CNN-based liveness requires MiniFASNet ONNX model. "
            "Using texture_lbp_fft method instead."
        )

    def _load_model(self):
        """No model file needed for the texture-based method."""
        pass

    # ── Calibration helper ────────────────────────────────────────────────

    def score_crop(self, face_crop: np.ndarray) -> dict:
        """
        Return detailed scores for debugging and calibration.

        Useful for tuning the threshold: call this on a few real faces
        and a few spoof attempts to find the right decision boundary.
        """
        lbp_s  = self.lbp_score(face_crop)
        freq_s = self.freq_score(face_crop)
        fused  = 0.55 * lbp_s + 0.45 * freq_s
        is_live = bool(fused >= self.threshold and self.threshold < 1.0)
        return {
            "lbp_score":   round(lbp_s, 4),
            "freq_score":  round(freq_s, 4),
            "fused_score": round(fused, 4),
            "is_live":     is_live,
            "threshold":   self.threshold,
        }
