"""
generate_benchmark_dataset.py
==============================
Generates an internally consistent, synthetic academic benchmark dataset
for the Smart Attendance Logistic Regression model.

NOTICE:
-------
This dataset is SIMULATED BENCHMARK DATA generated for code verification,
unit testing, and academic demonstration during project viva. It is NOT
real student data and cannot establish real-world predictive validity.

Schema:
-------
current_percentage,classes_remaining,recent_trend,absence_streak,day_of_week_pattern,final_safe
"""

from __future__ import annotations

import os
import sys
import csv
import random
import datetime
import numpy as np

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from cv_ml.prediction_models.feature_engineering import build_features, FEATURE_NAMES

DATA_DIR = os.path.join(_project_root, "cv_ml", "training_data")
OUTPUT_CSV = os.path.join(DATA_DIR, "attendance_training_data.csv")


def generate_benchmark_dataset(num_samples: int = 500, random_seed: int = 42) -> str:
    """
    Generate synthetic student-semester trajectories and derive 5 input features
    plus the ground-truth final_safe outcome label.
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    # 1. Build academic semester calendar: 40 sessions on Mon, Wed, Fri
    start_date = datetime.date(2026, 8, 10)  # Monday
    dates = []
    cur = start_date
    while len(dates) < 40:
        if cur.weekday() in (0, 2, 4):  # Monday, Wednesday, Friday
            dates.append(cur)
        cur += datetime.timedelta(days=1)

    # 2. Behavioral profiles representing diverse academic attendance archetypes
    profiles = [
        # Profile 1: High Attendee (Regular, reliable student)
        {"weight": 46, "p_early": (0.86, 0.98), "p_late": (0.85, 0.98), "mf_penalty": 0.0, "streak": 0},
        # Profile 2: Burnout / Deteriorating (Starts well, sudden mid-semester drop)
        {"weight": 10, "p_early": (0.80, 0.92), "p_late": (0.35, 0.60), "mf_penalty": 0.1, "streak": 1},
        # Profile 3: Recovering (Slow start, notices risk, works hard to catch up)
        {"weight": 12, "p_early": (0.50, 0.68), "p_late": (0.82, 0.96), "mf_penalty": 0.0, "streak": 0},
        # Profile 4: Borderline / Volatile (Fluctuating around 70-80% threshold)
        {"weight": 14, "p_early": (0.72, 0.84), "p_late": (0.70, 0.84), "mf_penalty": 0.05, "streak": 0},
        # Profile 5: Weekend Skipper (Regular mid-week, chronic Monday/Friday absences)
        {"weight": 8,  "p_early": (0.75, 0.90), "p_late": (0.75, 0.90), "mf_penalty": 0.35, "streak": 0},
        # Profile 6: Acute Sickness Event (Single illness streak of 4-6 lectures, then resumes)
        {"weight": 5,  "p_early": (0.85, 0.95), "p_late": (0.85, 0.95), "mf_penalty": 0.0, "streak": 5},
        # Profile 7: Chronic Disengagement (Consistently low attendance throughout)
        {"weight": 5,  "p_early": (0.40, 0.65), "p_late": (0.35, 0.60), "mf_penalty": 0.1, "streak": 2},
    ]

    profile_weights = [p["weight"] for p in profiles]
    samples = []
    seen_features = set()

    while len(samples) < num_samples:
        prof = random.choices(profiles, weights=profile_weights, k=1)[0]
        # Prediction observation point: between 18 and 30 lectures conducted
        t = random.randint(18, 30)

        p1 = random.uniform(*prof["p_early"])
        p2 = random.uniform(*prof["p_late"])

        # Generate full 40-lecture attendance history
        attendance = []
        streak_len = random.randint(4, 6) if prof["streak"] == 5 else 0
        streak_start = random.randint(4, t - streak_len - 1) if (streak_len > 0 and t > 12) else -1

        for i, d in enumerate(dates):
            if streak_start <= i < streak_start + streak_len:
                attendance.append("absent")
                continue
            p = p1 if i < t else p2
            if d.weekday() in (0, 4) and prof["mf_penalty"] > 0:
                p = max(0.1, p - prof["mf_penalty"])
            attendance.append("present" if random.random() < p else "absent")

        # 3. Extract 5 input features strictly from observations up to lecture t
        records = [{"session_date": d, "status": s} for d, s in zip(dates, attendance)]
        obs_records = records[:t]
        feats = build_features(obs_records, total_classes=40)

        feat_tuple = (
            round(float(feats[0]), 1),  # current_percentage
            int(feats[1]),             # classes_remaining
            round(float(feats[2]), 1),  # recent_trend
            int(feats[3]),             # absence_streak
            round(float(feats[4]), 2),  # day_of_week_pattern
        )

        # Deduplication check: ensure distinct feature vectors
        if feat_tuple in seen_features:
            continue
        seen_features.add(feat_tuple)

        # 4. Derive ground-truth semester outcome: 1 if >= 75.0% (>= 30/40), else 0
        total_present = sum(1 for s in attendance if s == "present")
        final_pct = (total_present / 40.0) * 100.0
        final_safe = 1 if final_pct >= 75.0 else 0

        samples.append({
            "current_percentage": feat_tuple[0],
            "classes_remaining": feat_tuple[1],
            "recent_trend": feat_tuple[2],
            "absence_streak": feat_tuple[3],
            "day_of_week_pattern": feat_tuple[4],
            "final_safe": final_safe,
        })

    # 5. Write to CSV file
    os.makedirs(DATA_DIR, exist_ok=True)
    fieldnames = FEATURE_NAMES + ["final_safe"]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(samples)

    return OUTPUT_CSV


def validate_benchmark_dataset(csv_path: str = OUTPUT_CSV) -> dict:
    """
    Validate the generated benchmark dataset for completeness, valid ranges,
    uniqueness, and class balance.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    num_rows = len(rows)
    expected_cols = FEATURE_NAMES + ["final_safe"]

    # 1. Header validation
    if reader.fieldnames != expected_cols:
        raise ValueError(f"Header mismatch. Expected {expected_cols}, got {reader.fieldnames}")

    safe_count = 0
    shortage_count = 0
    seen = set()

    for i, r in enumerate(rows, start=1):
        # 2. Null/empty check
        for col in expected_cols:
            if r[col] is None or r[col].strip() == "":
                raise ValueError(f"Missing value at row {i}, column '{col}'")

        cur_pct = float(r["current_percentage"])
        rem = int(r["classes_remaining"])
        trend = float(r["recent_trend"])
        streak = int(r["absence_streak"])
        day_pat = float(r["day_of_week_pattern"])
        target = int(r["final_safe"])

        # 3. Range checks
        if not (0.0 <= cur_pct <= 100.0):
            raise ValueError(f"Row {i}: current_percentage {cur_pct} out of range [0, 100]")
        if rem < 0:
            raise ValueError(f"Row {i}: classes_remaining {rem} is negative")
        if not (0.0 <= trend <= 100.0):
            raise ValueError(f"Row {i}: recent_trend {trend} out of range [0, 100]")
        if streak < 0:
            raise ValueError(f"Row {i}: absence_streak {streak} is negative")
        if not (0.0 <= day_pat <= 1.0):
            raise ValueError(f"Row {i}: day_of_week_pattern {day_pat} out of range [0, 1]")
        if target not in (0, 1):
            raise ValueError(f"Row {i}: final_safe {target} must be 0 or 1")

        # 4. Uniqueness check
        feat_key = (cur_pct, rem, trend, streak, day_pat)
        if feat_key in seen:
            raise ValueError(f"Duplicate feature vector found at row {i}: {feat_key}")
        seen.add(feat_key)

        if target == 1:
            safe_count += 1
        else:
            shortage_count += 1

    return {
        "csv_path": csv_path,
        "row_count": num_rows,
        "feature_count": len(FEATURE_NAMES),
        "safe_count": safe_count,
        "safe_percentage": round((safe_count / num_rows) * 100.0, 1),
        "shortage_count": shortage_count,
        "shortage_percentage": round((shortage_count / num_rows) * 100.0, 1),
        "duplicates": 0,
        "null_count": 0,
        "is_valid": True,
    }


if __name__ == "__main__":
    path = generate_benchmark_dataset()
    print(f"[+] Successfully generated benchmark dataset at:\n    {path}")
    metrics = validate_benchmark_dataset(path)
    print("\nDataset Validation Report:")
    print(f"  • Row count           : {metrics['row_count']}")
    print(f"  • Features per row    : {metrics['feature_count']}")
    print(f"  • Safe (y=1)          : {metrics['safe_count']} ({metrics['safe_percentage']}%)")
    print(f"  • Shortage (y=0)      : {metrics['shortage_count']} ({metrics['shortage_percentage']}%)")
    print(f"  • Duplicate rows      : {metrics['duplicates']}")
    print(f"  • Missing / NaN values: {metrics['null_count']}")
    print(f"  • Validation status   : {'PASSED' if metrics['is_valid'] else 'FAILED'}")
