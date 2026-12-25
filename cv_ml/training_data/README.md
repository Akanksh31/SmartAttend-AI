# Simulated Academic Benchmark Dataset Documentation
=====================================================

> [!IMPORTANT]
> **NOTICE: SIMULATED BENCHMARK DATA**
> This dataset (`attendance_training_data.csv`) consists entirely of **synthetically generated academic attendance trajectories**. It does **NOT** contain real student personal records or empirical university data. It is developed solely for code verification, unit testing, optimizer convergence demonstration, and academic evaluation during 3rd-semester CSE AIML viva defense.
>
> Results obtained from this dataset verify mathematical correctness and pipeline mechanics, but **cannot establish real-world empirical predictive validity**.

---

## 1. Motivation and Context

In a production deployment, attendance prediction models are trained on multi-year longitudinal institutional attendance databases. In our current local development environment:
- The local SQLite database (`smart_attendance_dev.db`) contains only live webcam test sessions (8 records across 2 registered students).
- Institutional student attendance records were not collected due to student privacy constraints.
- To rigorously verify our custom **Logistic Regression trained via Gradient Descent** pipeline (feature scaling, binary cross-entropy loss, gradient updates, decision boundary evaluation), an internally consistent benchmark dataset was required.

---

## 2. Dataset Overview

- **File Path**: `cv_ml/training_data/attendance_training_data.csv`
- **Total Samples**: 500 student-semester observation instances
- **Feature Count**: 5 predictive behavioral features
- **Target Label**: `final_safe` (Binary: `1` = Safe / Eligible, `0` = Shortage / At Risk)
- **Class Balance**:
  - Safe (`y = 1`): 272 samples (54.4%)
  - Shortage (`y = 0`): 228 samples (45.6%)
- **Data Quality**: 0 missing values, 0 out-of-range values, 0 duplicate feature vectors.

---

## 3. Semester Simulation Assumptions

The dataset models a standard Indian university undergraduate semester:
1. **Curriculum Length**: 40 total lectures scheduled across 14 weeks on **Mondays, Wednesdays, and Fridays** (simulated from August 10, 2026 to November 9, 2026).
2. **Observation Point ($t$)**: Attendance predictions are evaluated mid-semester when between **18 and 30 lectures** have occurred. The remaining classes ($40 - t$) range from 10 to 22 lectures.
3. **Institutional Eligibility Rule**:
   $$\text{Final Attendance Percentage} = \frac{\text{Total Lectures Attended}}{40} \times 100$$
   $$\text{final\_safe} = \begin{cases} 1 & \text{if Final Percentage} \ge 75.0\% \text{ (Attended } \ge 30 \text{ lectures)} \\ 0 & \text{if Final Percentage} < 75.0\% \text{ (Attended } < 30 \text{ lectures)} \end{cases}$$

---

## 4. Behavioral Student Archetypes

To ensure realistic, non-trivial data distributions, student trajectories are generated using 7 academic behavioral archetypes with distinct early-semester and late-semester attendance probabilities ($p_{\text{early}}, p_{\text{late}}$):

| Archetype | Weight | Early $p$ | Late $p$ | Behavioral Pattern & Dynamics |
| :--- | :---: | :---: | :---: | :--- |
| **1. High Attendee** | 46% | 86% – 98% | 85% – 98% | Consistent, highly disciplined students who comfortably maintain $\ge 85\%$ attendance. |
| **2. Burnout / Deteriorating** | 10% | 80% – 92% | 35% – 60% | Strong early attendance followed by a sharp drop due to project fatigue, midterms, or disengagement. |
| **3. Recovering Student** | 12% | 50% – 68% | 82% – 96% | Poor initial attendance; upon receiving an early shortage warning, the student accelerates attendance to reach eligibility. |
| **4. Borderline / Volatile** | 14% | 72% – 84% | 70% – 84% | Hovering near the 75% boundary with fluctuating attendance; outcome depends heavily on remaining classes. |
| **5. Weekend / Mon-Fri Skipper** | 8% | 75% – 90% | 75% – 90% | Strong mid-week attendance but frequent Monday/Friday absences (35% penalty on Mon/Fri). |
| **6. Acute Sickness Event** | 5% | 85% – 95% | 85% – 95% | Generally regular student suffering a single consecutive illness streak (4 to 6 missed lectures). |
| **7. Chronic Disengagement** | 5% | 40% – 65% | 35% – 60% | Consistently low attendance across the entire semester, resulting in definitive shortage. |

---

## 5. Feature Engineering and Non-Triviality (No Data Leakage)

All 5 input features are computed strictly from attendance records **prior to or at the observation point $t$** using the project's canonical `cv_ml.prediction_models.feature_engineering.build_features()` function:

| Feature Name | Type | Range | Description & Signal |
| :--- | :---: | :---: | :--- |
| `current_percentage` | Float | 0.0 – 100.0 | Attended lectures up to observation point $t$ divided by $t \times 100$. |
| `classes_remaining` | Integer | 10 – 22 | Remaining scheduled lectures ($40 - t$). |
| `recent_trend` | Float | 0.0 – 100.0 | Attendance rate over the most recent 14 calendar days (captures immediate velocity). |
| `absence_streak` | Integer | $\ge 0$ | Maximum consecutive lectures missed up to point $t$. |
| `day_of_week_pattern`| Float | 0.0 – 1.0 | Proportion of missed classes occurring on Mondays or Fridays. |
| `final_safe` | Integer | 0 or 1 | Ground-truth semester outcome label (Target). |

### Preventing Feature Leakage
The model cannot trivially predict `final_safe` from `current_percentage` alone:
- A student at lecture 20 with $70\%$ attendance who adopts a "Recovering" pattern ($p_{\text{late}} \approx 90\%$) can finish with $80\%$ (`final_safe = 1`).
- A student at lecture 20 with $80\%$ attendance who experiences "Burnout" ($p_{\text{late}} \approx 40\%$) will finish with $60\%$ (`final_safe = 0`).
- Multi-variable patterns (such as a high `absence_streak` or high `day_of_week_pattern` combined with low `classes_remaining`) provide essential predictive signal that single-threshold heuristics cannot capture.

---

## 6. Methodological Limitations

When presenting this project in an academic viva or project review, the following limitations must be noted:
1. **Synthetic Nature**: Human absenteeism involves complex psychological, medical, familial, and transport factors that no stochastic generator can fully encapsulate.
2. **Predictive Validity**: While the model achieves high accuracy and low cross-entropy loss on this benchmark dataset, this demonstrates **internal consistency and algorithmic correctness**, not empirical real-world validation.
3. **Transferability**: In an actual university setting, retraining on genuine multi-semester institutional logs is required before relying on predictions for official administrative decisions.

---

## 7. Dataset Generation and Validation

The benchmark dataset can be re-generated or re-validated at any time using:

```powershell
# Generate dataset and execute internal validation suite
.\venv\Scripts\python.exe cv_ml/training_data/generate_benchmark_dataset.py
```

### Validation Checks Performed:
- **Header conformity**: Matches exact feature schema.
- **Null / NaN detection**: Rejects any missing fields.
- **Range verification**: Confirms percentage $\in [0, 100]$, remaining $\ge 0$, day pattern $\in [0, 1]$, target $\in \{0, 1\}$.
- **Uniqueness**: Guarantees zero duplicate feature vectors.
- **Class balance**: Confirms both positive and negative classes are well represented.
