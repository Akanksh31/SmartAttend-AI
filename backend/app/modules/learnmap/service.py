"""
service.py
==========
Core business logic and inference service for LearnMap AI:
Student Study Behaviour Clustering & Personalized Learning Recommendations.

Uses unsupervised K-Means clustering (scikit-learn) with supportive,
student-friendly pedagogical guidance across five core study metrics:
  1. study_hours_per_week
  2. revision_frequency
  3. practical_frequency
  4. attendance_percentage
  5. current_marks
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

_current_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_current_dir, "../../../../"))
SAVED_MODELS_DIR = os.path.join(PROJECT_ROOT, "cv_ml", "learnmap_models", "saved_models")

FEATURE_ORDER = [
    "study_hours_per_week",
    "revision_frequency",
    "practical_frequency",
    "attendance_percentage",
    "current_marks",
]

# Scale mappings for ordinal inputs (friendly labels & integer scales)
REVISION_FREQ_MAP = {
    "1": 1, 1: 1, "rarely": 1, "rarely / before exams": 1, "before exams": 1, "exams": 1, "only before exams": 1,
    "2": 2, 2: 2, "monthly": 2, "bi-weekly": 2, "bi-weekly / monthly": 2, "occasional": 2, "monthly review": 2,
    "3": 3, 3: 3, "weekly": 3, "weekly regular": 3, "weekly regular review": 3, "regular": 3, "weekly review": 3,
    "4": 4, 4: 4, "daily": 4, "daily structured": 4, "daily structured revision": 4, "daily review": 4,
}

PRACTICAL_FREQ_MAP = {
    "1": 1, 1: 1, "rarely": 1, "rarely / theory only": 1, "theory only": 1, "rare": 1,
    "2": 2, 2: 2, "monthly": 2, "monthly labs": 2, "occasional": 2, "monthly lab exercises": 2,
    "3": 3, 3: 3, "weekly": 3, "weekly hands-on": 3, "weekly coding": 3, "regular": 3, "weekly lab work": 3,
    "4": 4, 4: 4, "daily": 4, "daily hands-on": 4, "daily coding/projects": 4, "daily projects": 4, "daily practice": 4,
}

REVISION_FREQ_LABELS = {
    4: "daily structured revision",
    3: "weekly regular review",
    2: "monthly review",
    1: "rarely (before exams)",
}

PRACTICAL_FREQ_LABELS = {
    4: "daily hands-on practice & projects",
    3: "weekly coding & lab exercises",
    2: "monthly lab exercises",
    1: "rarely (theory-focused only)",
}


def _format_stat(val: float, is_pct: bool = False) -> str:
    """Format numerical value cleanly without redundant decimal zeros."""
    formatted = f"{float(val):g}"
    return f"{formatted}%" if is_pct else formatted


class LearnMapService:
    """Service handling K-Means study behavior clustering and supportive recommendations."""

    def __init__(self) -> None:
        self._pipeline = None
        self._cluster_profiles: Optional[Dict[str, Any]] = None
        self._metrics_data: Optional[Dict[str, Any]] = None

    def _load_artifacts(self) -> None:
        """Lazy-load saved pipeline and metadata artifacts."""
        if self._pipeline is not None and self._cluster_profiles is not None:
            return

        pipeline_path = os.path.join(SAVED_MODELS_DIR, "kmeans_pipeline.joblib")
        profiles_path = os.path.join(SAVED_MODELS_DIR, "cluster_profiles.json")
        metrics_path = os.path.join(SAVED_MODELS_DIR, "clustering_metrics.json")

        if not os.path.exists(pipeline_path):
            raise FileNotFoundError(f"Learned K-Means pipeline not found at: {pipeline_path}")
        if not os.path.exists(profiles_path):
            raise FileNotFoundError(f"Cluster profiles not found at: {profiles_path}")

        self._pipeline = joblib.load(pipeline_path)

        with open(profiles_path, "r", encoding="utf-8") as f:
            self._cluster_profiles = json.load(f)

        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                self._metrics_data = json.load(f)
        else:
            self._metrics_data = {}

    def validate_inputs(self, raw_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate, coerce, and normalize raw user inputs against the five-feature schema."""
        if not isinstance(raw_data, dict):
            raise ValueError("Input data must be a JSON object dictionary.")

        cleaned: Dict[str, Any] = {}

        # 1. Weekly study hours
        if "study_hours_per_week" not in raw_data or raw_data["study_hours_per_week"] is None:
            raise ValueError("Please provide your weekly study hours outside of class.")
        try:
            hours = float(raw_data["study_hours_per_week"])
        except (ValueError, TypeError):
            raise ValueError("Weekly study hours must be a valid number.")
        if hours < 0.0 or hours > 80.0:
            raise ValueError("Please enter weekly study hours between 0 and 80 hours per week.")
        cleaned["study_hours_per_week"] = round(hours, 1)

        # 2. Revision frequency
        if "revision_frequency" not in raw_data or raw_data["revision_frequency"] is None:
            raise ValueError("Please select how often you review course material.")
        rev_raw = str(raw_data["revision_frequency"]).strip().lower()
        if rev_raw not in REVISION_FREQ_MAP:
            raise ValueError(
                "Please select a valid revision frequency (Daily, Weekly, Monthly, or Only before exams)."
            )
        cleaned["revision_frequency"] = REVISION_FREQ_MAP[rev_raw]

        # 3. Practical learning frequency
        if "practical_frequency" not in raw_data or raw_data["practical_frequency"] is None:
            raise ValueError("Please select how often you engage in practical or lab activities.")
        prac_raw = str(raw_data["practical_frequency"]).strip().lower()
        if prac_raw not in PRACTICAL_FREQ_MAP:
            raise ValueError(
                "Please select a valid practical activity frequency (Daily, Weekly, Monthly, or Rarely)."
            )
        cleaned["practical_frequency"] = PRACTICAL_FREQ_MAP[prac_raw]

        # 4. Attendance percentage
        if "attendance_percentage" not in raw_data or raw_data["attendance_percentage"] is None:
            raise ValueError("Please provide your current lecture attendance percentage.")
        try:
            att = float(raw_data["attendance_percentage"])
        except (ValueError, TypeError):
            raise ValueError("Attendance percentage must be a valid number.")
        if att < 0.0 or att > 100.0:
            raise ValueError("Attendance percentage must be between 0% and 100%.")
        cleaned["attendance_percentage"] = round(att, 1)

        # 5. Current marks
        if "current_marks" not in raw_data or raw_data["current_marks"] is None:
            raise ValueError("Please provide your current academic marks or assessment score.")
        try:
            marks = float(raw_data["current_marks"])
        except (ValueError, TypeError):
            raise ValueError("Current marks must be a valid number.")
        if marks < 0.0 or marks > 100.0:
            raise ValueError("Current marks must be between 0% and 100%.")
        cleaned["current_marks"] = round(marks, 1)

        return cleaned

    def analyze_student(self, raw_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assign student study profile to nearest learned cluster and generate
        supportive, practical recommendations.
        """
        self._load_artifacts()
        cleaned = self.validate_inputs(raw_data)

        df_input = pd.DataFrame([cleaned])[FEATURE_ORDER]

        scaler = self._pipeline.named_steps["scaler"]
        kmeans = self._pipeline.named_steps["kmeans"]

        X_scaled = scaler.transform(df_input)

        cluster_id = int(kmeans.predict(X_scaled)[0])
        cluster_key = str(cluster_id)

        # Compute Euclidean distance to cluster centroids
        centroids = kmeans.cluster_centers_
        distances = np.linalg.norm(centroids - X_scaled, axis=1)
        dist_to_assigned = float(distances[cluster_id])

        max_dist = float(np.max(distances)) if float(np.max(distances)) > 0 else 1.0
        fit_confidence_pct = round(max(15.0, min(99.0, (1.0 - (dist_to_assigned / (max_dist + 1e-6))) * 100)), 1)

        profile = self._cluster_profiles.get(cluster_key, {
            "cluster_id": cluster_id,
            "name": f"Learning Group {cluster_id}",
            "badge_class": "primary",
            "explanation": "Your study habits match an established learning pattern in the benchmark cohort.",
            "key_observations": [],
            "practical_recommendations": [
                "Establish a steady weekly study routine.",
                "Review class material regularly to reinforce memory.",
                "Engage in lab exercises to connect concepts to practice.",
            ],
            "weekly_study_plan": [
                "Set aside 1–2 hours on weekdays for reviewing class notes.",
                "Dedicate one weekend block for problem-solving and lab practice.",
            ],
            "centroid_stats": {},
        })

        centroid_stats = profile.get("centroid_stats", {})

        # Context-sensitive supportive tips based on student's personal inputs
        helpful_tips = []
        if cleaned["attendance_percentage"] < 75.0:
            helpful_tips.append(
                f"Attendance Tip: Your current attendance is {cleaned['attendance_percentage']}%. "
                "Attending your upcoming lectures consistently will help you comfortably reach the recommended 75% threshold."
            )
        if cleaned["revision_frequency"] <= 2:
            helpful_tips.append(
                "Revision Tip: Reviewing your notes within 24 hours of each lecture takes just 15–20 minutes and makes exam preparation much easier."
            )
        if cleaned["study_hours_per_week"] < 8.0:
            helpful_tips.append(
                "Study Habit Tip: Try adding 25-minute focused study sessions to your schedule. Small daily habits quickly build strong momentum."
            )

        metric_comparison = {
            "study_hours": {
                "label": "Weekly Study Time",
                "student": cleaned["study_hours_per_week"],
                "cluster_avg": centroid_stats.get("study_hours_mean", 15.0),
                "unit": "hrs/week",
                "max": 40,
            },
            "revision_frequency": {
                "label": "Revision Frequency",
                "student": cleaned["revision_frequency"],
                "cluster_avg": centroid_stats.get("revision_freq_mean", 2.5),
                "unit": "scale 1–4",
                "max": 4,
            },
            "practical_frequency": {
                "label": "Practical Activity",
                "student": cleaned["practical_frequency"],
                "cluster_avg": centroid_stats.get("practical_freq_mean", 2.5),
                "unit": "scale 1–4",
                "max": 4,
            },
            "attendance": {
                "label": "Lecture Attendance",
                "student": cleaned["attendance_percentage"],
                "cluster_avg": centroid_stats.get("attendance_mean", 75.0),
                "unit": "%",
                "max": 100,
            },
            "marks": {
                "label": "Current Marks",
                "student": cleaned["current_marks"],
                "cluster_avg": centroid_stats.get("marks_mean", 65.0),
                "unit": "%",
                "max": 100,
            },
        }

        key_observations = self.generate_personalized_observations(cleaned, profile, cluster_id)

        return {
            "learning_group": {
                "cluster_id": cluster_id,
                "name": profile.get("name"),
                "badge_class": profile.get("badge_class", "primary"),
                "match_percentage": fit_confidence_pct,
                "distance_to_center": round(dist_to_assigned, 3),
            },
            "study_pattern_summary": profile.get("explanation"),
            "key_observations": key_observations,
            "practical_recommendations": profile.get("practical_recommendations", []),
            "weekly_study_plan": profile.get("weekly_study_plan", []),
            "helpful_tips": helpful_tips,
            "metric_comparison": metric_comparison,
            "student_inputs": cleaned,
            "benchmark_notice": (
                "LearnMap AI groups study patterns using unsupervised K-Means clustering. "
                "The reference model was trained on a synthetic study behavior dataset for development and testing; "
                "clusters have not been validated on real students."
            ),
        }

    def generate_personalized_observations(
        self, cleaned: Dict[str, Any], profile: Dict[str, Any], cluster_id: int
    ) -> List[str]:
        """
        Generate key observations reflecting the current student's actual submitted inputs,
        with clearly distinguished learning group benchmark comparisons.
        """
        hours_str = _format_stat(cleaned["study_hours_per_week"])
        att_str = _format_stat(cleaned["attendance_percentage"], is_pct=True)
        marks_str = _format_stat(cleaned["current_marks"], is_pct=True)

        rev_val = cleaned.get("revision_frequency", 3)
        prac_val = cleaned.get("practical_frequency", 3)
        rev_desc = REVISION_FREQ_LABELS.get(rev_val, "regular review")
        prac_desc = PRACTICAL_FREQ_LABELS.get(prac_val, "practical activities")

        stats = profile.get("centroid_stats", {})
        avg_hours = _format_stat(stats.get("study_hours_mean", 15.0))
        avg_att = _format_stat(stats.get("attendance_mean", 75.0), is_pct=True)
        avg_marks = _format_stat(stats.get("marks_mean", 65.0), is_pct=True)

        if cluster_id == 3:  # Consistent Learners
            return [
                f"Weekly study commitment of {hours_str} hours per week outside class (learning group average: {avg_hours} hrs).",
                f"Strong lecture attendance at {att_str} (learning group average: {avg_att}).",
                f"Revision and practice cadence: {rev_desc} with {prac_desc}.",
                f"Academic assessment performance of {marks_str} (learning group average: {avg_marks}).",
            ]
        elif cluster_id == 2:  # Hands-on Learners
            return [
                f"Practical learning activity: {prac_desc} (core engagement driver for your profile).",
                f"Class attendance of {att_str} (learning group average: {avg_att}).",
                f"Current academic assessment marks of {marks_str} (learning group average: {avg_marks}).",
                f"Weekly study time of {hours_str} hours per week outside class (learning group average: {avg_hours} hrs).",
            ]
        elif cluster_id == 1:  # Students Who Need a Revision Plan
            return [
                f"Weekly study time outside class of {hours_str} hours per week (learning group average: {avg_hours} hrs).",
                f"Class attendance at {att_str} (learning group average: {avg_att}).",
                f"Current revision routine is {rev_desc} (establishing weekly reviews will reinforce retention).",
                f"Current marks of {marks_str} (learning group average: {avg_marks}), with strong potential to improve with regular review.",
            ]
        else:  # Cluster 0 or default: Students Who May Benefit from Extra Support
            return [
                f"Current weekly study time of {hours_str} hours per week outside class (learning group average: {avg_hours} hrs).",
                f"Lecture attendance is currently {att_str} (learning group average: {avg_att}, recommended guideline: 75%).",
                f"Current study routine features {rev_desc} and {prac_desc}.",
                f"Assessment score is currently {marks_str} (learning group average: {avg_marks}), showing room for significant growth with targeted support.",
            ]

    def get_metadata(self) -> Dict[str, Any]:
        """Return feature specifications, scale mappings, and model evaluation metrics."""
        self._load_artifacts()
        return {
            "module_name": "LearnMap AI",
            "algorithm": "K-Means Clustering (Unsupervised Machine Learning)",
            "features": [
                {
                    "name": "study_hours_per_week",
                    "type": "float",
                    "min": 0.0,
                    "max": 80.0,
                    "default": 16.0,
                    "label": "Weekly Study Time (Hours outside class)",
                    "helper": "Estimated self-study and homework hours per week.",
                },
                {
                    "name": "revision_frequency",
                    "type": "ordinal",
                    "scale": [
                        {"value": 4, "label": "Daily structured revision"},
                        {"value": 3, "label": "Weekly regular review"},
                        {"value": 2, "label": "Monthly review"},
                        {"value": 1, "label": "Rarely / Only before exams"},
                    ],
                    "default": 3,
                    "label": "Revision Frequency",
                    "helper": "How often you actively review previously taught concepts.",
                },
                {
                    "name": "practical_frequency",
                    "type": "ordinal",
                    "scale": [
                        {"value": 4, "label": "Daily hands-on practice & projects"},
                        {"value": 3, "label": "Weekly coding & lab exercises"},
                        {"value": 2, "label": "Monthly lab exercises"},
                        {"value": 1, "label": "Rarely / Theory-focused only"},
                    ],
                    "default": 3,
                    "label": "Practical Learning Activity Frequency",
                    "helper": "How often you engage in coding, lab work, or hands-on practice.",
                },
                {
                    "name": "attendance_percentage",
                    "type": "float",
                    "min": 0.0,
                    "max": 100.0,
                    "default": 80.0,
                    "label": "Lecture Attendance Percentage",
                    "helper": "Your current class attendance percentage (university guideline: 75%).",
                },
                {
                    "name": "current_marks",
                    "type": "float",
                    "min": 0.0,
                    "max": 100.0,
                    "default": 72.0,
                    "label": "Current Academic Marks (%)",
                    "helper": "Your average score on recent assignments or mid-term assessments.",
                },
            ],
            "cluster_profiles": self._cluster_profiles,
            "clustering_metrics": self._metrics_data,
        }


# Singleton service instance
learnmap_service = LearnMapService()
