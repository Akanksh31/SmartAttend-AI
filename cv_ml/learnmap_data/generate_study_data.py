"""
generate_study_data.py
======================
Generates a synthetic study-behaviour benchmark dataset for unsupervised
clustering with K-Means (LearnMap AI module).

Dataset contains 5 student study behaviour features:
  1. study_hours_per_week    (float: 1.0 - 45.0 hrs/week)
  2. revision_frequency      (ordinal: 1=Rarely/Exams, 2=Monthly, 3=Weekly, 4=Daily)
  3. practical_frequency     (ordinal: 1=Rarely, 2=Monthly, 3=Weekly, 4=Daily)
  4. attendance_percentage   (float: 0.0 - 100.0%)
  5. current_marks           (float: 0.0 - 100.0%)

IMPORTANT SCIENTIFIC DISCLOSURE:
This is a synthetic benchmark dataset generated specifically for development,
algorithmic verification, and evaluation of K-Means clustering. It is NOT
collected from real students or RV University institutional records.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(DATA_DIR, "study_behaviour_data.csv")
README_PATH = os.path.join(DATA_DIR, "README.md")


def generate_cluster_samples(
    n_samples: int,
    archetype_name: str,
    study_hours_mean: float,
    study_hours_std: float,
    revision_freq_probs: list[float],
    practical_freq_probs: list[float],
    attendance_mean: float,
    attendance_std: float,
    marks_mean: float,
    marks_std: float,
) -> pd.DataFrame:
    """Generate realistic synthetic student samples for a pedagogical learning pattern."""
    hours = np.clip(np.random.normal(study_hours_mean, study_hours_std, n_samples), 1.0, 45.0).round(1)
    rev_freq = np.random.choice([1, 2, 3, 4], size=n_samples, p=revision_freq_probs)
    prac_freq = np.random.choice([1, 2, 3, 4], size=n_samples, p=practical_freq_probs)
    attendance = np.clip(np.random.normal(attendance_mean, attendance_std, n_samples), 15.0, 100.0).round(1)
    marks = np.clip(np.random.normal(marks_mean, marks_std, n_samples), 10.0, 100.0).round(1)

    return pd.DataFrame({
        "study_hours_per_week": hours,
        "revision_frequency": rev_freq,
        "practical_frequency": prac_freq,
        "attendance_percentage": attendance,
        "current_marks": marks,
        "ground_truth_archetype": archetype_name,
    })


def main() -> None:
    print("[1/3] Generating 5-feature study behaviour benchmark dataset...")

    # 4 learning archetypes (total 520 records)
    # 1. Consistent Learners
    df_consistent = generate_cluster_samples(
        n_samples=135,
        archetype_name="Consistent Learners",
        study_hours_mean=26.0,
        study_hours_std=4.5,
        revision_freq_probs=[0.02, 0.08, 0.45, 0.45],  # Weekly / daily
        practical_freq_probs=[0.02, 0.10, 0.50, 0.38],
        attendance_mean=91.0,
        attendance_std=4.5,
        marks_mean=86.5,
        marks_std=5.5,
    )

    # 2. Hands-on Learners
    df_hands_on = generate_cluster_samples(
        n_samples=130,
        archetype_name="Hands-on Learners",
        study_hours_mean=18.5,
        study_hours_std=3.8,
        revision_freq_probs=[0.10, 0.30, 0.45, 0.15],
        practical_freq_probs=[0.00, 0.05, 0.30, 0.65], # High practical practice
        attendance_mean=81.0,
        attendance_std=6.0,
        marks_mean=76.0,
        marks_std=6.5,
    )

    # 3. Students Who Need a Revision Plan
    df_revision_plan = generate_cluster_samples(
        n_samples=130,
        archetype_name="Students Who Need a Revision Plan",
        study_hours_mean=10.5,
        study_hours_std=3.0,
        revision_freq_probs=[0.55, 0.30, 0.12, 0.03],  # Infrequent revision
        practical_freq_probs=[0.25, 0.45, 0.25, 0.05],
        attendance_mean=73.0,
        attendance_std=6.5,
        marks_mean=60.0,
        marks_std=7.0,
    )

    # 4. Students Who May Benefit from Extra Support
    df_extra_support = generate_cluster_samples(
        n_samples=125,
        archetype_name="Students Who May Benefit from Extra Support",
        study_hours_mean=4.8,
        study_hours_std=2.0,
        revision_freq_probs=[0.75, 0.18, 0.05, 0.02],
        practical_freq_probs=[0.60, 0.30, 0.08, 0.02],
        attendance_mean=52.0,
        attendance_std=8.0,
        marks_mean=39.0,
        marks_std=7.5,
    )

    df_combined = pd.concat([df_consistent, df_hands_on, df_revision_plan, df_extra_support], ignore_index=True)
    df_combined = df_combined.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"[2/3] Generated {len(df_combined)} student records across 4 learning patterns.")
    df_combined.to_csv(CSV_PATH, index=False)
    print(f"[3/3] Saved dataset to: {CSV_PATH}")

    # Write README.md with clear disclosure
    readme_content = f"""# LearnMap AI: Student Study Behaviour Benchmark Dataset

## 1. Overview & Disclosure
- **Dataset File:** `study_behaviour_data.csv`
- **Total Records:** {len(df_combined)}
- **Generator Script:** `generate_study_data.py`
- **Random Seed:** {RANDOM_SEED}
- **Nature:** **SYNTHETIC BENCHMARK DATASET**

> **IMPORTANT SCIENTIFIC NOTICE:**
> This dataset was generated synthetically for development, algorithmic verification, and evaluation
> of the unsupervised K-Means clustering pipeline. It is **NOT** collected from real human subjects or
> RV University students, and clusters have not been validated on real students.

## 2. Feature Schema (5 Relevant Academic & Study Habit Features)

| Feature Name | Type | Permitted Range | Description |
|---|---|---|---|
| `study_hours_per_week` | Continuous (Float) | 0.0 to 80.0 hrs | Self-study hours outside classroom lectures |
| `revision_frequency` | Ordinal (Integer) | 1 to 4 | 1 = Rarely / before exams, 2 = Monthly, 3 = Weekly, 4 = Daily |
| `practical_frequency` | Ordinal (Integer) | 1 to 4 | 1 = Rarely / theory only, 2 = Monthly labs, 3 = Weekly hands-on, 4 = Daily practice |
| `attendance_percentage`| Continuous (Float) | 0.0% to 100.0% | Class lecture attendance percentage |
| `current_marks` | Continuous (Float) | 0.0 to 100.0% | Academic assessment marks or percentage |

*Note: `ground_truth_archetype` is included strictly for offline reference and is never supplied to the unsupervised K-Means model.*

## 3. Strict Boundary Compliance
- **NO** demographic, family income, parents' occupation, or lifestyle questions are collected.
- **NO** subjective learning style or AI tool questions.
"""
    with open(README_PATH, "w", encoding="utf-8") as f:
        f.write(readme_content.strip() + "\n")
    print(f"Documentation saved to: {README_PATH}")


if __name__ == "__main__":
    main()
