"""
Anti-Spoofing / Liveness Detection Service  —  Feature 4
==========================================================
Wraps the LivenessDetector from cv_ml/liveness/liveness_detector.py.

The underlying method is LBP + FFT texture analysis — no external model
file is required.  See liveness_detector.py for a full explanation of
the algorithm, its accuracy, and its limitations.

Singleton pattern
-----------------
One LivenessDetector instance is shared across all requests.
"""

from __future__ import annotations
import sys
import os

_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

_liveness_detector = None


def _get_detector():
    global _liveness_detector
    if _liveness_detector is None:
        from cv_ml.liveness.liveness_detector import LivenessDetector
        thresh = float(os.getenv("LIVENESS_THRESHOLD", "0.50"))
        _liveness_detector = LivenessDetector(threshold=thresh)
    return _liveness_detector


def check_liveness(frame, bounding_box: tuple) -> dict:
    """
    Run liveness check on the face region in the frame.

    Parameters
    ----------
    frame        : np.ndarray   Full BGR video frame.
    bounding_box : tuple        (x, y, w, h) pixel coordinates.

    Returns
    -------
    dict
        {
          "is_live"  : bool,
          "score"    : float,   fused LBP+FFT score in [0, 1]
          "method"   : str      "texture_lbp_fft"
        }

    Notes
    -----
    This is a texture-based heuristic, not a deep neural network.
    It is accurate enough for a college demo project.
    See cv_ml/liveness/liveness_detector.py for limitations.
    """
    detector = _get_detector()
    return detector.check(frame, bounding_box)
