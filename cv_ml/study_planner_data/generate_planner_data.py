"""
Study Planner Synthetic Priority Dataset Generator
==================================================
Generates a reproducible, structured dataset representing realistic student
study-planning scenarios for training a DecisionTreeClassifier.

DISCLOSURE NOTICE:
------------------
The target priority labels ('High', 'Medium', 'Low') are deterministically
generated using the pedagogical rule-based multi-factor scoring formula of the
SmartAttend AI Study Planner. The machine learning model trained on this dataset
learns to approximate this rule-based decision boundary; these labels do NOT
represent observed clinical student outcomes or externally validated ground truth.

Features:
  - days_until_exam       : int, days remaining until subject exam [0, 60]
  - syllabus_completion   : float, percentage of syllabus completed [0.0, 100.0]
  - confidence_level      : str, self-reported confidence ('low', 'medium', 'high')
  - quiz_score            : float, optional recent quiz percentage [0.0, 100.0] or NaN
  - weak_topics_count     : int, number of identified weak topics [0, 6]

Target:
  - priority              : str ('High', 'Medium', 'Low')
"""

import os
import argparse
import numpy as np
import pandas as pd

RANDOM_SEED = 42
CONFIDENCE_LEVELS = ["low", "medium", "high"]

# Scoring weights matching the service layer
WEIGHT_URGENCY     = 0.35
WEIGHT_SYLLABUS    = 0.20
WEIGHT_CONFIDENCE  = 0.20
WEIGHT_QUIZ        = 0.15
WEIGHT_WEAK_TOPICS = 0.10

CONFIDENCE_DEFICIT_MAP = {
    "low": 100.0,
    "medium": 50.0,
    "high": 15.0,
}


def compute_urgency_score(days: int) -> float:
    """Compute urgency component from days until exam."""
    if days == 0:
        return 100.0
    elif days == 1:
        return 95.0
    elif days <= 3:
        return 85.0
    elif days <= 7:
        return 70.0
    elif days <= 14:
        return 50.0
    elif days <= 30:
        return 30.0
    else:
        return 15.0


def compute_rule_label(
    days: int,
    syllabus: float,
    confidence: str,
    quiz: float,
    weak_count: int,
) -> str:
    """
    Compute ground-truth rule-based priority label according to pedagogical policy.
    """
    urgency = compute_urgency_score(days)
    syllabus_deficit = 100.0 - syllabus
    confidence_deficit = CONFIDENCE_DEFICIT_MAP.get(confidence, 50.0)
    quiz_deficit = (100.0 - quiz) if (quiz is not None and not np.isnan(quiz)) else confidence_deficit
    weak_score = min(100.0, weak_count * 25.0)

    total_score = (
        (WEIGHT_URGENCY * urgency) +
        (WEIGHT_SYLLABUS * syllabus_deficit) +
        (WEIGHT_CONFIDENCE * confidence_deficit) +
        (WEIGHT_QUIZ * quiz_deficit) +
        (WEIGHT_WEAK_TOPICS * weak_score)
    )

    if days == 0 or total_score >= 70.0:
        return "High"
    elif total_score >= 45.0:
        return "Medium"
    else:
        return "Low"


def generate_synthetic_study_data(
    num_samples: int = 1200,
    seed: int = RANDOM_SEED,
    missing_quiz_rate: float = 0.15,
) -> pd.DataFrame:
    """
    Generate realistic multi-archetype student study scenario records.
    Produces a balanced representation across High, Medium, and Low priorities.
    """
    rng = np.random.default_rng(seed)
    records = []

    # Archetype quotas (summing to num_samples)
    n_crisis     = int(num_samples * 0.28)  # 0-4 days, lagging or low conf -> predominantly High
    n_stressed   = int(num_samples * 0.22)  # 3-10 days, moderate deficit -> High & Medium
    n_steady     = int(num_samples * 0.26)  # 8-22 days, steady progress -> predominantly Medium
    n_ontrack    = int(num_samples * 0.14)  # 18-35 days, good coverage -> Medium & Low
    n_distant    = num_samples - (n_crisis + n_stressed + n_steady + n_ontrack) # 30-60 days -> predominantly Low

    # 1. Crisis / High Urgency Archetype (0-4 days)
    for _ in range(n_crisis):
        days = int(rng.choice([0, 1, 2, 3, 4], p=[0.20, 0.25, 0.25, 0.15, 0.15]))
        syllabus = float(np.clip(rng.normal(38, 14), 10.0, 75.0))
        conf = rng.choice(["low", "medium", "high"], p=[0.70, 0.25, 0.05])
        quiz = float(np.clip(rng.normal(46, 15), 15.0, 85.0)) if rng.uniform() > missing_quiz_rate else np.nan
        weak_count = int(rng.choice([2, 3, 4, 5, 6], p=[0.20, 0.35, 0.25, 0.15, 0.05]))
        records.append((days, round(syllabus, 1), conf, round(quiz, 1) if not np.isnan(quiz) else np.nan, weak_count))

    # 2. Imminent Exam / Stressed Archetype (3-10 days)
    for _ in range(n_stressed):
        days = int(rng.integers(3, 11))
        syllabus = float(np.clip(rng.normal(48, 15), 15.0, 85.0))
        conf = rng.choice(["low", "medium", "high"], p=[0.55, 0.35, 0.10])
        quiz = float(np.clip(rng.normal(52, 15), 18.0, 90.0)) if rng.uniform() > missing_quiz_rate else np.nan
        weak_count = int(rng.choice([1, 2, 3, 4, 5], p=[0.15, 0.30, 0.30, 0.15, 0.10]))
        records.append((days, round(syllabus, 1), conf, round(quiz, 1) if not np.isnan(quiz) else np.nan, weak_count))

    # 3. Steady Pace Archetype (8-22 days)
    for _ in range(n_steady):
        days = int(rng.integers(8, 23))
        syllabus = float(np.clip(rng.normal(64, 15), 25.0, 95.0))
        conf = rng.choice(["low", "medium", "high"], p=[0.20, 0.55, 0.25])
        quiz = float(np.clip(rng.normal(66, 14), 25.0, 95.0)) if rng.uniform() > missing_quiz_rate else np.nan
        weak_count = int(rng.choice([0, 1, 2, 3, 4], p=[0.10, 0.30, 0.35, 0.15, 0.10]))
        records.append((days, round(syllabus, 1), conf, round(quiz, 1) if not np.isnan(quiz) else np.nan, weak_count))

    # 4. On Track / Moderate Horizon Archetype (18-35 days)
    for _ in range(n_ontrack):
        days = int(rng.integers(18, 36))
        syllabus = float(np.clip(rng.normal(74, 13), 35.0, 100.0))
        conf = rng.choice(["low", "medium", "high"], p=[0.10, 0.45, 0.45])
        quiz = float(np.clip(rng.normal(74, 13), 35.0, 100.0)) if rng.uniform() > missing_quiz_rate else np.nan
        weak_count = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.40, 0.20, 0.10]))
        records.append((days, round(syllabus, 1), conf, round(quiz, 1) if not np.isnan(quiz) else np.nan, weak_count))

    # 5. Distant Horizon / Advance Prep Archetype (30-60 days)
    for _ in range(n_distant):
        days = int(rng.integers(30, 61))
        syllabus = float(np.clip(rng.normal(80, 12), 40.0, 100.0))
        conf = rng.choice(["low", "medium", "high"], p=[0.05, 0.35, 0.60])
        quiz = float(np.clip(rng.normal(82, 11), 45.0, 100.0)) if rng.uniform() > missing_quiz_rate else np.nan
        weak_count = int(rng.choice([0, 1, 2], p=[0.55, 0.35, 0.10]))
        records.append((days, round(syllabus, 1), conf, round(quiz, 1) if not np.isnan(quiz) else np.nan, weak_count))

    df = pd.DataFrame(records, columns=[
        "days_until_exam",
        "syllabus_completion",
        "confidence_level",
        "quiz_score",
        "weak_topics_count",
    ])

    # Assign target labels deterministically using pedagogical formula
    df["priority"] = [
        compute_rule_label(
            row["days_until_exam"],
            row["syllabus_completion"],
            row["confidence_level"],
            row["quiz_score"],
            row["weak_topics_count"],
        )
        for _, row in df.iterrows()
    ]

    # Ensure no exact duplicate feature rows
    df = df.drop_duplicates(subset=["days_until_exam", "syllabus_completion", "confidence_level", "quiz_score", "weak_topics_count"]).reset_index(drop=True)

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic study priority dataset.")
    parser.add_argument("--samples", type=int, default=1200, help="Number of samples to generate.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed for reproducibility.")
    parser.add_argument("--output", type=str, default="cv_ml/study_planner_data/study_priority_data.csv", help="Output CSV path.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df = generate_synthetic_study_data(num_samples=args.samples, seed=args.seed)

    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} samples saved to: {args.output}")
    print("\nClass distribution:")
    print(df["priority"].value_counts(normalize=True).apply(lambda p: f"{p*100:.1f}%"))
    print("\nSummary statistics:")
    print(df.describe(include="all"))


if __name__ == "__main__":
    main()
