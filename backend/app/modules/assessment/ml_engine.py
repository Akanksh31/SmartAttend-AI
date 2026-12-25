"""
Assessment Performance ML Engine
================================
Implements Random Forest Regressor to analyze students' historical assessment patterns
(assignments, quizzes, internal assessments, subject trends, topic weaknesses) and predict
expected marks in upcoming assessments.
"""

import os
import joblib
import numpy as np
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from sklearn.ensemble import RandomForestRegressor

FEATURE_NAMES = [
    "avg_assignment_pct",
    "avg_quiz_pct",
    "avg_internal_pct",
    "recent_trend_slope",
    "completion_rate",
    "subject_historical_avg",
    "weak_topic_ratio",
]

FEATURE_DISPLAY_NAMES = {
    "avg_assignment_pct": "Assignment Performance History",
    "avg_quiz_pct": "Quiz Scores & Conceptual Retention",
    "avg_internal_pct": "Internal Assessment (IA) Standing",
    "recent_trend_slope": "Recent Performance Trajectory",
    "completion_rate": "Assessment Submission Consistency",
    "subject_historical_avg": "Subject-Wise Academic Baseline",
    "weak_topic_ratio": "Topic Weakness Burden",
}

MODEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../../../cv_ml/assessment_models")
)
MODEL_PATH = os.path.join(MODEL_DIR, "rf_performance_regressor.joblib")


class AssessmentMLEngine:
    def __init__(self):
        self.model: Optional[RandomForestRegressor] = None
        self.is_trained: bool = False
        self.feature_names = FEATURE_NAMES
        self._load_or_train_initial()

    def _load_or_train_initial(self):
        """Load persisted Random Forest Regressor or train baseline."""
        if os.path.exists(MODEL_PATH):
            try:
                saved = joblib.load(MODEL_PATH)
                if isinstance(saved, dict) and "model" in saved:
                    self.model = saved["model"]
                else:
                    self.model = saved
                self.is_trained = True
                return
            except Exception as e:
                print(f"[AssessmentMLEngine] Could not load saved model ({e}), retraining baseline...")

        self.train_baseline_model()

    def generate_synthetic_training_data(self, n_samples: int = 600) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate realistic synthetic historical assessment patterns for bootstrapping.
        Models correlations between assignment discipline, quiz mastery, IA scores, and final assessment outcome.
        """
        np.random.seed(42)

        # Baseline latent student capability (0 to 100)
        latent_ability = np.random.normal(70, 15, n_samples)
        latent_ability = np.clip(latent_ability, 30, 98)

        # Assignments (tend to be slightly higher with effort)
        avg_assignment_pct = np.clip(latent_ability + np.random.normal(5, 6, n_samples), 20, 100)

        # Quizzes (test conceptual grasp, moderate variance)
        avg_quiz_pct = np.clip(latent_ability + np.random.normal(-2, 8, n_samples), 15, 100)

        # Internal Assessments (formal exams under time limits)
        avg_internal_pct = np.clip(latent_ability + np.random.normal(-4, 9, n_samples), 10, 100)

        # Recent trend slope (-20 to +20 score points change)
        recent_trend_slope = np.random.normal(0, 8, n_samples)
        recent_trend_slope = np.clip(recent_trend_slope, -25.0, 25.0)

        # Completion rate (submission consistency, 50% to 100%)
        completion_rate = np.clip(np.random.normal(88, 12, n_samples), 40, 100)

        # Subject historical baseline
        subject_historical_avg = np.clip(latent_ability + np.random.normal(0, 7, n_samples), 20, 100)

        # Weak topic ratio (higher when latent ability is low)
        weak_topic_ratio = np.clip((100 - latent_ability) / 100.0 + np.random.normal(0, 0.1, n_samples), 0.0, 1.0)

        X = np.column_stack([
            avg_assignment_pct,
            avg_quiz_pct,
            avg_internal_pct,
            recent_trend_slope,
            completion_rate,
            subject_historical_avg,
            weak_topic_ratio,
        ])

        # Target expected next assessment marks:
        # Weighted combination + trend boost + penalty for weak topics and low completion
        y = (
            0.30 * avg_internal_pct +
            0.25 * avg_quiz_pct +
            0.20 * avg_assignment_pct +
            0.15 * subject_historical_avg +
            0.35 * recent_trend_slope -
            12.0 * weak_topic_ratio +
            0.05 * (completion_rate - 80)
        )
        y = np.clip(y + np.random.normal(0, 3, n_samples), 0.0, 100.0)

        return X, y

    def train_baseline_model(self):
        """Train Random Forest Regressor on synthetic baseline data and save artifact."""
        X, y = self.generate_synthetic_training_data()
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=4,
            random_state=42,
            n_jobs=1,
        )
        rf.fit(X, y)
        self.model = rf
        self.is_trained = True

        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump({
            "model": rf,
            "feature_names": FEATURE_NAMES,
            "trained_at": datetime.utcnow().isoformat(),
            "data_source": "synthetic_baseline",
        }, MODEL_PATH)

    def extract_features_from_records(
        self,
        scores: List[Any],
        target_subject_id: Optional[int] = None,
        total_assignments: int = 0,
        submitted_assignments: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any], bool]:
        """
        Extract the 7-dimensional feature vector from actual assessment scores.
        Returns:
            features: 1D np.ndarray of shape (7,)
            metadata: dict with extracted intermediate metrics
            is_synthetic: bool indicating whether fallback synthetic defaults were used
        """
        if not scores:
            # Fallback to neutral default vector with synthetic flag
            features = np.array([70.0, 68.0, 65.0, 0.0, 85.0, 68.0, 0.25], dtype=float)
            meta = {
                "avg_assignment_pct": 70.0,
                "avg_quiz_pct": 68.0,
                "avg_internal_pct": 65.0,
                "recent_trend_slope": 0.0,
                "completion_rate": 85.0,
                "subject_historical_avg": 68.0,
                "weak_topic_ratio": 0.25,
                "sample_count": 0,
                "data_source": "synthetic_baseline",
            }
            return features, meta, True

        # Group by assessment type
        asgn_pcts = []
        quiz_pcts = []
        ia_pcts = []
        subj_pcts = []
        all_pcts_chronological = []
        weak_count = 0

        # Sort chronologically if possible
        sorted_scores = sorted(
            scores,
            key=lambda s: getattr(s, "assessment_date", None) or getattr(s, "created_at", None) or datetime.min
        )

        for s in sorted_scores:
            pct = float(getattr(s, "percentage", 0.0))
            all_pcts_chronological.append(pct)
            if pct < 60.0:
                weak_count += 1

            atype = str(getattr(s, "assessment_type", "assignment")).lower()
            if "assignment" in atype:
                asgn_pcts.append(pct)
            elif "quiz" in atype:
                quiz_pcts.append(pct)
            elif "internal" in atype or "ia" in atype or "midterm" in atype:
                ia_pcts.append(pct)

            sid = getattr(s, "subject_id", None)
            if target_subject_id is None or sid == target_subject_id:
                subj_pcts.append(pct)

        overall_avg = float(np.mean(all_pcts_chronological)) if all_pcts_chronological else 65.0

        avg_asgn = float(np.mean(asgn_pcts)) if asgn_pcts else overall_avg
        avg_quiz = float(np.mean(quiz_pcts)) if quiz_pcts else overall_avg
        avg_ia = float(np.mean(ia_pcts)) if ia_pcts else overall_avg
        subj_avg = float(np.mean(subj_pcts)) if subj_pcts else overall_avg

        # Calculate recent trend slope (difference between recent 3 and earlier scores)
        if len(all_pcts_chronological) >= 4:
            half = len(all_pcts_chronological) // 2
            first_half_avg = float(np.mean(all_pcts_chronological[:half]))
            second_half_avg = float(np.mean(all_pcts_chronological[half:]))
            trend_slope = float(np.clip(second_half_avg - first_half_avg, -25.0, 25.0))
        elif len(all_pcts_chronological) >= 2:
            trend_slope = float(np.clip(all_pcts_chronological[-1] - all_pcts_chronological[0], -25.0, 25.0))
        else:
            trend_slope = 0.0

        # Completion rate
        if total_assignments > 0:
            comp_rate = float(np.clip((submitted_assignments / total_assignments) * 100.0, 0.0, 100.0))
        else:
            comp_rate = 90.0

        weak_ratio = float(weak_count / len(all_pcts_chronological)) if all_pcts_chronological else 0.2

        features = np.array([
            avg_asgn,
            avg_quiz,
            avg_ia,
            trend_slope,
            comp_rate,
            subj_avg,
            weak_ratio,
        ], dtype=float)

        meta = {
            "avg_assignment_pct": round(avg_asgn, 1),
            "avg_quiz_pct": round(avg_quiz, 1),
            "avg_internal_pct": round(avg_ia, 1),
            "recent_trend_slope": round(trend_slope, 2),
            "completion_rate": round(comp_rate, 1),
            "subject_historical_avg": round(subj_avg, 1),
            "weak_topic_ratio": round(weak_ratio, 2),
            "sample_count": len(all_pcts_chronological),
            "data_source": "real_records",
        }
        return features, meta, False

    def predict_performance(
        self,
        scores: List[Any],
        target_subject_id: Optional[int] = None,
        total_assignments: int = 0,
        submitted_assignments: int = 0,
    ) -> Dict[str, Any]:
        """
        Analyze performance pattern and predict expected marks for upcoming assessment
        using the Random Forest Regressor.
        """
        if self.model is None:
            self.train_baseline_model()

        features, meta, is_synthetic = self.extract_features_from_records(
            scores=scores,
            target_subject_id=target_subject_id,
            total_assignments=total_assignments,
            submitted_assignments=submitted_assignments,
        )

        pred_val = float(self.model.predict(features.reshape(1, -1))[0])
        pred_val = round(float(np.clip(pred_val, 0.0, 100.0)), 1)

        # Historical average
        hist_avg = meta["subject_historical_avg"]

        # Trend direction
        slope = meta["recent_trend_slope"]
        if slope >= 3.0:
            trend_dir = "improving"
        elif slope <= -3.0:
            trend_dir = "declining"
        else:
            trend_dir = "steady"

        # Feature importances from the Random Forest model
        raw_importances = getattr(self.model, "feature_importances_", None)
        if raw_importances is None or len(raw_importances) != len(FEATURE_NAMES):
            raw_importances = [0.25, 0.22, 0.20, 0.15, 0.08, 0.06, 0.04]

        # Normalize to percentages
        total_imp = sum(raw_importances) or 1.0
        influencing_factors = []
        for name, imp in zip(FEATURE_NAMES, raw_importances):
            pct_imp = round((imp / total_imp) * 100.0, 1)
            influencing_factors.append({
                "factor_key": name,
                "factor_name": FEATURE_DISPLAY_NAMES.get(name, name),
                "importance_pct": pct_imp,
                "student_metric": meta.get(name),
            })

        # Sort factors descending by importance
        influencing_factors.sort(key=lambda x: x["importance_pct"], reverse=True)

        return {
            "predicted_marks": pred_val,
            "historical_average": hist_avg,
            "trend_direction": trend_dir,
            "trend_value": slope,
            "influencing_factors": influencing_factors,
            "metrics": meta,
            "is_synthetic": is_synthetic,
            "data_source": meta.get("data_source", "real_records"),
            "model_metadata": {
                "algorithm": "RandomForestRegressor",
                "n_estimators": getattr(self.model, "n_estimators", 100),
                "framework": "scikit-learn",
            },
        }


# Singleton engine instance
assessment_ml_engine = AssessmentMLEngine()
