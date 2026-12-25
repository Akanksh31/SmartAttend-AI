"""
Feature Engineering  —  Traditional Machine Learning
=====================================================
Transforms attendance records into numeric features for Logistic Regression.

Features
--------
1. current_percentage  (float, 0–100):
   Attended classes / total classes conducted so far.

2. classes_remaining   (int, >= 0):
   Planned semester classes minus classes conducted so far.

3. recent_trend        (float, 0–100):
   Attendance percentage over the most recent 14 calendar days.
   Captures whether a student is disengaging recently.

4. absence_streak      (int, >= 0):
   Maximum consecutive classes missed. Identifies acute dropouts or illnesses.

5. day_of_week_pattern (float, 0–1):
   Fraction of absences occurring on Monday or Friday (habitual weekend extension).

Data Leakage Prevention
-----------------------
Z-score normalization parameters (mean, std) must be computed ONLY on the
training split. Test data and live inference samples must be scaled using
the saved training parameters.
"""

from __future__ import annotations
import datetime
import numpy as np

FEATURE_NAMES = [
    "current_percentage",
    "classes_remaining",
    "recent_trend",
    "absence_streak",
    "day_of_week_pattern",
]


def build_features(
    student_records: list[dict],
    total_classes: int = 40,
    reference_date: datetime.date | None = None,
) -> np.ndarray:
    """
    Extract the 5 standard features from a student's attendance records.

    Parameters
    ----------
    student_records : list[dict]
        Each record has:
        - "session_date": datetime.date or "YYYY-MM-DD"
        - "status": "present" | "absent" | "late"
    total_classes : int
        Planned classes for the semester (default 40).
    reference_date : datetime.date | None
        Current date for calculating the 14-day recent window.

    Returns
    -------
    np.ndarray of shape (5,) with float64 values.
    """
    if not student_records:
        return np.array([0.0, float(total_classes), 0.0, 0.0, 0.0], dtype=np.float64)

    # Sort chronologically (date, slot)
    sorted_recs = []
    for r in student_records:
        d = r["session_date"]
        if isinstance(d, str):
            d = datetime.date.fromisoformat(d)
        slot = str(r.get("session_slot", ""))
        sorted_recs.append((d, slot, r.get("status", "present").lower()))
    sorted_recs.sort(key=lambda x: (x[0], x[1]))

    N = len(sorted_recs)
    attended = sum(1 for _, _, s in sorted_recs if s in ("present", "late"))

    # 1. Current Percentage
    current_pct = (attended / N) * 100.0 if N > 0 else 0.0

    # 2. Classes Remaining
    classes_rem = max(0, total_classes - N)

    # 3. Recent Trend (last 14 days)
    ref = reference_date or sorted_recs[-1][0]
    fourteen_days_ago = ref - datetime.timedelta(days=14)
    recent = [s for d, _, s in sorted_recs if d >= fourteen_days_ago]
    if recent:
        recent_attended = sum(1 for s in recent if s in ("present", "late"))
        recent_trend = (recent_attended / len(recent)) * 100.0
    else:
        # If no classes in last 14 days, fall back to last 3 sessions
        fallback = [s for _, _, s in sorted_recs[-3:]]
        recent_attended = sum(1 for s in fallback if s in ("present", "late"))
        recent_trend = (recent_attended / len(fallback)) * 100.0

    # 4. Maximum Absence Streak
    max_streak = 0
    cur_streak = 0
    for _, _, s in sorted_recs:
        if s == "absent":
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
        else:
            cur_streak = 0

    # 5. Day-of-Week Pattern (Monday=0, Friday=4 absences fraction)
    absent_records = [d for d, _, s in sorted_recs if s == "absent"]
    if absent_records:
        mon_fri_absences = sum(1 for d in absent_records if d.weekday() in (0, 4))
        day_pattern = mon_fri_absences / len(absent_records)
    else:
        day_pattern = 0.0

    return np.array(
        [current_pct, float(classes_rem), recent_trend, float(max_streak), float(day_pattern)],
        dtype=np.float64,
    )


def normalise(
    X: np.ndarray,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardize features via Z-score normalization: X_norm = (X - μ) / σ.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
    mean : np.ndarray | None
        Precomputed mean vector. If None, computed from X (training mode).
    std : np.ndarray | None
        Precomputed standard deviation vector. If None, computed from X.

    Returns
    -------
    (X_norm, mean, std) : tuple
    """
    X = np.asarray(X, dtype=np.float64)
    if mean is None:
        mean = np.mean(X, axis=0)
    if std is None:
        std = np.std(X, axis=0)

    # Avoid division by zero for constant features
    std_safe = np.where(std == 0.0, 1.0, std)
    X_norm = (X - mean) / std_safe
    return X_norm, mean, std


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split arrays into random train and test subsets without scikit-learn.

    Parameters
    ----------
    X : np.ndarray of shape (N, D)
    y : np.ndarray of shape (N,)
    test_size : float in (0, 1)
    random_state : int

    Returns
    -------
    (X_train, X_test, y_train, y_test)
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).flatten()

    N = X.shape[0]
    rng = np.random.RandomState(random_state)
    indices = rng.permutation(N)

    n_test = max(1, int(N * test_size))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
