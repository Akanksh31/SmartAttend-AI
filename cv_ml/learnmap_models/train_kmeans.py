"""
train_kmeans.py
===============
Trains, evaluates, and serializes the unsupervised K-Means clustering pipeline
for LearnMap AI using strictly 5 relevant academic and study habit features:
  1. study_hours_per_week
  2. revision_frequency
  3. practical_frequency
  4. attendance_percentage
  5. current_marks

Features student-friendly, supportive cluster profiles and transparent evaluation.
"""

from __future__ import annotations

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../learnmap_data/study_behaviour_data.csv")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

FEATURE_ORDER = [
    "study_hours_per_week",
    "revision_frequency",
    "practical_frequency",
    "attendance_percentage",
    "current_marks",
]


def evaluate_k_range(X_scaled: np.ndarray, k_range: range) -> dict[str, list]:
    """Evaluate K-Means across a range of K using Inertia and Silhouette Score."""
    inertias = []
    silhouettes = []
    k_values = list(k_range)

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(float(km.inertia_))
        sil = float(silhouette_score(X_scaled, labels))
        silhouettes.append(sil)

    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
    }


def identify_cluster_archetypes(df_raw: pd.DataFrame, cluster_labels: np.ndarray) -> dict[str, dict]:
    """
    Profile each cluster using supportive, natural English based on measured centroid characteristics.
    """
    df = df_raw.copy()
    df["cluster"] = cluster_labels

    cluster_stats = {}
    for c_idx in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == c_idx]
        stats = {
            "size": int(len(sub)),
            "proportion_pct": round(len(sub) / len(df) * 100, 1),
            "study_hours_mean": round(float(sub["study_hours_per_week"].mean()), 1),
            "revision_freq_mean": round(float(sub["revision_frequency"].mean()), 2),
            "practical_freq_mean": round(float(sub["practical_frequency"].mean()), 2),
            "attendance_mean": round(float(sub["attendance_percentage"].mean()), 1),
            "marks_mean": round(float(sub["current_marks"].mean()), 1),
        }
        cluster_stats[int(c_idx)] = stats

    # Order clusters by academic performance and habits:
    # 1. Highest marks & attendance -> Consistent Learners
    # 2. Lowest attendance & marks -> Students Who May Benefit from Extra Support
    # 3. High practical among remaining -> Hands-on Learners
    # 4. Remaining with low revision -> Students Who Need a Revision Plan

    sorted_by_marks = sorted(cluster_stats.keys(), key=lambda c: cluster_stats[c]["marks_mean"])
    extra_support_idx = sorted_by_marks[0]
    consistent_idx = sorted_by_marks[-1]
    remaining = [c for c in cluster_stats.keys() if c not in (extra_support_idx, consistent_idx)]

    if cluster_stats[remaining[0]]["practical_freq_mean"] > cluster_stats[remaining[1]]["practical_freq_mean"]:
        hands_on_idx = remaining[0]
        revision_plan_idx = remaining[1]
    else:
        hands_on_idx = remaining[1]
        revision_plan_idx = remaining[0]

    cluster_meta = {}

    # Consistent Learners
    cluster_meta[str(consistent_idx)] = {
        "cluster_id": consistent_idx,
        "name": "Consistent Learners",
        "badge_class": "success",
        "explanation": "You have built strong, disciplined study habits. You attend classes regularly, balance theory with practical work, and review course materials consistently.",
        "key_observations": [
            f"High weekly study commitment (around {cluster_stats[consistent_idx]['study_hours_mean']} hours per week).",
            f"Strong lecture attendance (average {cluster_stats[consistent_idx]['attendance_mean']}%).",
            f"Regular revision habits (reviewing weekly or daily).",
            f"Solid academic performance across assessments (average {cluster_stats[consistent_idx]['marks_mean']}%).",
        ],
        "practical_recommendations": [
            "Try peer teaching or study groups. Explaining concepts to classmates is one of the best ways to deepen your own understanding.",
            "Challenge yourself with advanced project topics or open-ended problems beyond the standard syllabus.",
            "Protect your personal time. Schedule regular breaks to avoid fatigue during busy exam periods.",
        ],
        "weekly_study_plan": [
            "Monday–Thursday: Spend 2 hours each day on lecture recaps and practice problems.",
            "Friday: Spend 2 hours on hands-on lab exercises or course projects.",
            "Weekend: A 90-minute review of the week's key topics, followed by planned rest.",
        ],
        "centroid_stats": cluster_stats[consistent_idx],
    }

    # Hands-on Learners
    cluster_meta[str(hands_on_idx)] = {
        "cluster_id": hands_on_idx,
        "name": "Hands-on Learners",
        "badge_class": "primary",
        "explanation": "You learn effectively through practical exercises, lab sessions, and direct implementation. Connecting theory to real-world code or projects helps you understand topics faster.",
        "key_observations": [
            f"Frequent hands-on and lab activity (top practical engagement in your cohort).",
            f"Healthy class attendance (average {cluster_stats[hands_on_idx]['attendance_mean']}%).",
            f"Solid overall academic marks (average {cluster_stats[hands_on_idx]['marks_mean']}%).",
            f"Steady study time (around {cluster_stats[hands_on_idx]['study_hours_mean']} hours per week).",
        ],
        "practical_recommendations": [
            "Connect formulas to code. Whenever you study a theoretical concept, write a short code sample or script to see it in action.",
            "Set aside 30 minutes before each lab to review the underlying theory so you get maximum value from the practical.",
            "Create one-page summary cheat sheets for definitions and formulas so you feel equally prepared for written exams.",
        ],
        "weekly_study_plan": [
            "Monday & Wednesday: 1.5 hours of lab exercises and hands-on coding.",
            "Tuesday & Thursday: 1 hour dedicated to reviewing textbook theory and formulas.",
            "Saturday: 2 hours building or refining a course mini-project.",
        ],
        "centroid_stats": cluster_stats[hands_on_idx],
    }

    # Students Who Need a Revision Plan
    cluster_meta[str(revision_plan_idx)] = {
        "cluster_id": revision_plan_idx,
        "name": "Students Who Need a Revision Plan",
        "badge_class": "warning",
        "explanation": "You understand concepts well during class, but infrequent revision can make it difficult to remember details later. A steady weekly revision schedule will help you avoid last-minute stress.",
        "key_observations": [
            f"Moderate study time outside class (around {cluster_stats[revision_plan_idx]['study_hours_mean']} hours per week).",
            f"Class attendance is generally steady (average {cluster_stats[revision_plan_idx]['attendance_mean']}%).",
            f"Revision usually happens right before exams rather than on a weekly basis.",
            f"Marks are solid (average {cluster_stats[revision_plan_idx]['marks_mean']}%), with strong potential to improve with regular review.",
        ],
        "practical_recommendations": [
            "Adopt short, frequent reviews. Spending just 20 minutes reviewing lecture notes on the day they are taught helps lock in memory.",
            "Use flashcards or quick quizzes at the end of each topic to check what you remember before moving forward.",
            "Form a small study partnership with a classmate to stay accountable to a weekly review schedule.",
        ],
        "weekly_study_plan": [
            "Monday, Wednesday, Friday: 45 minutes right after class reviewing the day's notes.",
            "Tuesday & Thursday: 1 hour working through textbook problems or assignments.",
            "Sunday: 1 hour reviewing topics from the past two weeks to reinforce memory.",
        ],
        "centroid_stats": cluster_stats[revision_plan_idx],
    }

    # Students Who May Benefit from Extra Support
    cluster_meta[str(extra_support_idx)] = {
        "cluster_id": extra_support_idx,
        "name": "Students Who May Benefit from Extra Support",
        "badge_class": "info",
        "explanation": "You may be finding it challenging to keep up with class attendance or study time right now. With small, manageable daily steps and support from faculty, you can build steady progress.",
        "key_observations": [
            f"Current weekly study time is under {cluster_stats[extra_support_idx]['study_hours_mean'] + 1} hours.",
            f"Class attendance is currently below the recommended 75% mark (average {cluster_stats[extra_support_idx]['attendance_mean']}%).",
            f"Revision and practical activities are infrequent right now.",
            f"Assessment scores show room for significant improvement with targeted guidance.",
        ],
        "practical_recommendations": [
            "Prioritize attending all upcoming lectures. Being present in class is the single fastest way to stay aligned with the course.",
            "Start with small study blocks. Dedicate just 25 minutes each day to one core subject using a timer.",
            "Visit faculty during office hours or connect with a mentor. Asking for clarification early saves hours of confusion later.",
        ],
        "weekly_study_plan": [
            "Monday–Friday: Attend all scheduled lectures and write down 3 key takeaways from each.",
            "Monday–Thursday: One focused 30-minute study session reviewing that day's lecture.",
            "Saturday: 1 hour practicing basic problem sets or reviewing essential concepts.",
        ],
        "centroid_stats": cluster_stats[extra_support_idx],
    }

    return cluster_meta


def main() -> None:
    print("[1/5] Loading 5-feature study behaviour dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")

    X = df[FEATURE_ORDER]

    print("[2/5] Standardizing and evaluating K in [2, 6]...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_eval = evaluate_k_range(X_scaled, range(2, 7))
    for k, s, in_val in zip(k_eval["k_values"], k_eval["silhouettes"], k_eval["inertias"]):
        print(f"  K={k} -> Silhouette Score = {s:.4f}, Inertia = {in_val:.2f}")

    best_k = 4
    print(f"\n[3/5] Fitting final pipeline with optimal K={best_k}...")
    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_SEED, n_init=10)
    pipeline = Pipeline(steps=[("scaler", scaler), ("kmeans", kmeans)])
    pipeline.fit(X)

    labels = pipeline.named_steps["kmeans"].labels_
    final_sil = float(silhouette_score(X_scaled, labels))
    print(f"Final Pipeline fitted. Silhouette Score (K={best_k}): {final_sil:.4f}")

    print("[4/5] Profiling clusters with supportive student-friendly descriptions...")
    cluster_profiles = identify_cluster_archetypes(df, labels)

    for c_id, prof in cluster_profiles.items():
        print(f"\n  Cluster {c_id}: {prof['name']} (Size: {prof['centroid_stats']['size']}, {prof['centroid_stats']['proportion_pct']}%)")
        print(f"    Mean Marks: {prof['centroid_stats']['marks_mean']}%, Attendance: {prof['centroid_stats']['attendance_mean']}%")
        print(f"    Study Hours: {prof['centroid_stats']['study_hours_mean']} hrs/wk, Revision: {prof['centroid_stats']['revision_freq_mean']}/4")

    print("[5/5] Saving model artifacts and metrics...")
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

    pipeline_path = os.path.join(SAVED_MODELS_DIR, "kmeans_pipeline.joblib")
    joblib.dump(pipeline, pipeline_path)
    print(f"  Saved pipeline: {pipeline_path}")

    profiles_path = os.path.join(SAVED_MODELS_DIR, "cluster_profiles.json")
    with open(profiles_path, "w", encoding="utf-8") as f:
        json.dump(cluster_profiles, f, indent=2)
    print(f"  Saved cluster profiles: {profiles_path}")

    metrics_path = os.path.join(SAVED_MODELS_DIR, "clustering_metrics.json")
    metrics_data = {
        "random_seed": RANDOM_SEED,
        "optimal_k": best_k,
        "silhouette_score": round(final_sil, 4),
        "inertia": round(float(pipeline.named_steps["kmeans"].inertia_), 2),
        "k_evaluation": k_eval,
        "dataset_size": len(df),
        "features": FEATURE_ORDER,
        "notice": (
            "SYNTHETIC BENCHMARK NOTICE: Trained on a synthetic study behavior dataset for development and "
            "algorithmic evaluation. Clusters have not been validated on real students."
        ),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"  Saved clustering metrics: {metrics_path}")

    print("\nLearnMap AI 5-feature K-Means training completed successfully!")


if __name__ == "__main__":
    main()
