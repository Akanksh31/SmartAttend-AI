"""
Face Aligner
============
Takes a detected face + its landmarks and produces a normalised,
aligned crop suitable for embedding generation.

Alignment strategy
------------------
1. Compute the angle between the two eye centres.
2. Rotate the image to make the eye line horizontal.
3. Crop to a fixed output size (default 112 × 112).

TODO (Module 2):
  - Implement align() using cv2.getRotationMatrix2D
  - Implement batch_align() for multi-face frames
"""

import numpy as np


OUTPUT_SIZE = (112, 112)


def align(frame: np.ndarray, detection) -> np.ndarray:
    """
    Align and crop a face region from the frame.

    Parameters
    ----------
    frame : np.ndarray
        Full BGR frame.
    detection : FaceDetection
        Output from FaceDetector.detect(); must contain landmarks.

    Returns
    -------
    np.ndarray
        Aligned face crop of shape (112, 112, 3).
    """
    raise NotImplementedError("align() — implement in Module 2")


def batch_align(frame: np.ndarray, detections: list) -> list[np.ndarray]:
    """Run align() on every detection and return a list of crops."""
    raise NotImplementedError("batch_align() — implement in Module 2")
