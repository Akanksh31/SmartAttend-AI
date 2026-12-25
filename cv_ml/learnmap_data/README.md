# LearnMap AI: Student Study Behaviour Benchmark Dataset

## 1. Overview & Disclosure
- **Dataset File:** `study_behaviour_data.csv`
- **Total Records:** 520
- **Generator Script:** `generate_study_data.py`
- **Random Seed:** 42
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
