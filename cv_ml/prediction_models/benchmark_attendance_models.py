"""
benchmark_attendance_models.py
==============================
Rigorous, leak-free comparative evaluation of binary classification models
for attendance shortage risk prediction.

Evaluates 5 candidate classifiers on the simulated academic attendance dataset:
1. Baseline: Custom NumPy Logistic Regression (Gradient Descent)
2. Scikit-learn Logistic Regression (L2 regularized)
3. Decision Tree Classifier (pruned for 5 features)
4. Random Forest Classifier (bagged ensemble)
5. Support Vector Machine (SVM with RBF kernel and Platt probability scaling)

ACADEMIC INTEGRITY & SIMULATED DATA NOTICE:
------------------------------------------
The attendance dataset (attendance_training_data.csv) consists of SIMULATED
academic benchmark trajectories. Benchmark test scores reflect relative inductive
biases, variance-reduction benefits, and algorithmic behavior under controlled
simulation conditions; they DO NOT establish empirical real-world predictive
validity for human university students.
"""

from __future__ import annotations

import os
import sys
import json
import warnings
import joblib
import numpy as np

# Suppress sklearn deprecation/future warnings during benchmark runs
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure project root is available in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split as sk_train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from cv_ml.prediction_models.train_model import load_dataset
from cv_ml.prediction_models.attendance_predictor import AttendancePredictor
from cv_ml.prediction_models.model_evaluator import evaluate_model
from cv_ml.prediction_models.feature_engineering import normalise, FEATURE_NAMES

DATA_DIR = os.path.join(_project_root, "cv_ml", "training_data")
DEFAULT_CSV = os.path.join(DATA_DIR, "attendance_training_data.csv")
BENCHMARK_DIR = os.path.join(_project_root, "cv_ml", "prediction_models", "benchmark_results")


def run_attendance_model_benchmark(
    data_path: str = DEFAULT_CSV,
    output_dir: str = BENCHMARK_DIR,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """
    Execute a leak-free cross-validated comparison across 5 classification models.

    Parameters
    ----------
    data_path : str
        Path to labeled attendance CSV dataset.
    output_dir : str
        Directory to persist benchmark metrics and candidate pipelines.
    test_size : float
        Fraction of data reserved for held-out evaluation (default: 0.25).
    random_state : int
        Seed for reproducible splitting and stochastic model training.

    Returns
    -------
    dict containing comparative metrics, hyperparameter configs, and metadata.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load dataset
    X, y, feature_names = load_dataset(data_path)
    N, D = X.shape

    # 2. Stratified train/test split (leakage prevention: test set strictly held out)
    X_train, X_test, y_train, y_test = sk_train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 3. Fit scaler strictly on training split
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5-fold cross-validation scheme for hyperparameter tuning within training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    results = {}
    saved_pipelines = {}

    # ── Model 1: Baseline Custom NumPy Logistic Regression ─────────
    print("  [1/5] Training Baseline: Custom NumPy Logistic Regression...", flush=True)
    custom_predictor = AttendancePredictor(
        learning_rate=0.05,
        max_iterations=800,
        batch_size=16,
    )
    # Fit Z-score normalizer on training split
    X_train_custom_norm, c_mean, c_std = normalise(X_train)
    custom_predictor.scaler_mean_ = c_mean
    custom_predictor.scaler_std_ = c_std
    custom_predictor.optimiser.run(X_train_custom_norm, y_train)
    custom_predictor._is_trained = True

    # Transform test set using training parameters
    X_test_custom_norm, _, _ = normalise(X_test, mean=c_mean, std=c_std)
    y_pred_custom = custom_predictor.optimiser.predict(X_test_custom_norm, threshold=0.5)
    y_prob_custom = custom_predictor.optimiser.predict_proba(X_test_custom_norm)

    # 5-Fold cross-validation for baseline custom model
    cv_f1s_custom = []
    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]
        X_tr_norm, tr_m, tr_s = normalise(X_tr)
        X_val_norm, _, _ = normalise(X_val, mean=tr_m, std=tr_s)
        p = AttendancePredictor(learning_rate=0.05, max_iterations=800, batch_size=16)
        p.optimiser.run(X_tr_norm, y_tr)
        val_preds = p.optimiser.predict(X_val_norm, threshold=0.5)
        m = evaluate_model(y_val, val_preds)
        cv_f1s_custom.append(m["f1_score"])

    custom_metrics = evaluate_model(y_test, y_pred_custom, y_prob_custom)
    results["Custom_Logistic_Regression_GD"] = {
        "model_type": "Logistic Regression (Custom NumPy GD)",
        "is_baseline": True,
        "best_params": {
            "learning_rate": 0.05,
            "max_iterations": 800,
            "batch_size": 16,
            "loss": "Binary Cross-Entropy",
        },
        "train_cv_f1_mean": round(float(np.mean(cv_f1s_custom)), 4),
        "train_cv_f1_std": round(float(np.std(cv_f1s_custom)), 4),
        **custom_metrics,
    }

    # ── Model 2: Scikit-learn Logistic Regression ─────────────────
    print("  [2/5] Tuning & Training: Scikit-Learn Logistic Regression...", flush=True)
    param_grid_lr = {
        "C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "solver": ["lbfgs"],
    }
    grid_lr = GridSearchCV(
        SklearnLogisticRegression(max_iter=1000, random_state=random_state),
        param_grid_lr,
        cv=cv,
        scoring="f1",
    )
    grid_lr.fit(X_train_scaled, y_train)
    best_lr = grid_lr.best_estimator_

    y_pred_lr = best_lr.predict(X_test_scaled)
    y_prob_lr = best_lr.predict_proba(X_test_scaled)[:, 1]
    results["Sklearn_Logistic_Regression"] = {
        "model_type": "Logistic Regression (Scikit-Learn L-BFGS)",
        "is_baseline": False,
        "best_params": grid_lr.best_params_,
        "train_cv_f1_mean": round(float(grid_lr.best_score_), 4),
        "train_cv_f1_std": round(float(grid_lr.cv_results_["std_test_score"][grid_lr.best_index_]), 4),
        **evaluate_model(y_test, y_pred_lr, y_prob_lr),
    }
    saved_pipelines["Sklearn_Logistic_Regression"] = best_lr

    # ── Model 3: Decision Tree Classifier ──────────────────────────
    print("  [3/5] Tuning & Training: Decision Tree Classifier...", flush=True)
    param_grid_dt = {
        "max_depth": [2, 3, 4, 5, None],
        "min_samples_split": [2, 5],
        "criterion": ["gini", "entropy"],
    }
    grid_dt = GridSearchCV(
        DecisionTreeClassifier(random_state=random_state),
        param_grid_dt,
        cv=cv,
        scoring="f1",
    )
    grid_dt.fit(X_train_scaled, y_train)
    best_dt = grid_dt.best_estimator_

    y_pred_dt = best_dt.predict(X_test_scaled)
    y_prob_dt = best_dt.predict_proba(X_test_scaled)[:, 1]
    results["Decision_Tree"] = {
        "model_type": "Decision Tree Classifier",
        "is_baseline": False,
        "best_params": grid_dt.best_params_,
        "train_cv_f1_mean": round(float(grid_dt.best_score_), 4),
        "train_cv_f1_std": round(float(grid_dt.cv_results_["std_test_score"][grid_dt.best_index_]), 4),
        **evaluate_model(y_test, y_pred_dt, y_prob_dt),
    }
    saved_pipelines["Decision_Tree"] = best_dt

    # ── Model 4: Random Forest Classifier ──────────────────────────
    print("  [4/5] Tuning & Training: Random Forest Classifier...", flush=True)
    param_grid_rf = {
        "n_estimators": [50, 100],
        "max_depth": [3, 5, None],
        "min_samples_split": [2, 5],
    }
    grid_rf = GridSearchCV(
        RandomForestClassifier(random_state=random_state),
        param_grid_rf,
        cv=cv,
        scoring="f1",
    )
    grid_rf.fit(X_train_scaled, y_train)
    best_rf = grid_rf.best_estimator_

    y_pred_rf = best_rf.predict(X_test_scaled)
    y_prob_rf = best_rf.predict_proba(X_test_scaled)[:, 1]
    results["Random_Forest"] = {
        "model_type": "Random Forest Classifier",
        "is_baseline": False,
        "best_params": grid_rf.best_params_,
        "train_cv_f1_mean": round(float(grid_rf.best_score_), 4),
        "train_cv_f1_std": round(float(grid_rf.cv_results_["std_test_score"][grid_rf.best_index_]), 4),
        **evaluate_model(y_test, y_pred_rf, y_prob_rf),
    }
    saved_pipelines["Random_Forest"] = best_rf

    # ── Model 5: Support Vector Machine (SVM) ──────────────────────
    print("  [5/5] Tuning & Training: Support Vector Machine (SVC)...", flush=True)
    param_grid_svm = {
        "C": [0.5, 1.0, 5.0],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
    }
    grid_svm = GridSearchCV(
        SVC(probability=True, random_state=random_state),
        param_grid_svm,
        cv=cv,
        scoring="f1",
    )
    grid_svm.fit(X_train_scaled, y_train)
    best_svm = grid_svm.best_estimator_

    y_pred_svm = best_svm.predict(X_test_scaled)
    y_prob_svm = best_svm.predict_proba(X_test_scaled)[:, 1]
    results["Support_Vector_Machine"] = {
        "model_type": "Support Vector Machine (SVC)",
        "is_baseline": False,
        "best_params": grid_svm.best_params_,
        "train_cv_f1_mean": round(float(grid_svm.best_score_), 4),
        "train_cv_f1_std": round(float(grid_svm.cv_results_["std_test_score"][grid_svm.best_index_]), 4),
        **evaluate_model(y_test, y_pred_svm, y_prob_svm),
    }
    saved_pipelines["Support_Vector_Machine"] = best_svm

    # 4. Save preprocessing scaler and candidate models for inspection
    joblib.dump(scaler, os.path.join(output_dir, "benchmark_scaler.joblib"))
    for name, model_obj in saved_pipelines.items():
        joblib.dump(model_obj, os.path.join(output_dir, f"{name.lower()}_pipeline.joblib"))

    # Determine top-performing model on held-out test F1 score
    best_model_key = max(results.keys(), key=lambda k: (results[k]["f1_score"], results[k].get("roc_auc", 0.0)))

    summary_payload = {
        "dataset_notice": (
            "SIMULATED BENCHMARK DATA: Results are derived from synthetic student attendance "
            "trajectories (attendance_training_data.csv). They evaluate algorithmic mechanics and "
            "comparative behavior under identical benchmark conditions, but cannot prove real-world "
            "predictive validity for empirical university cohorts."
        ),
        "dataset_path": data_path,
        "total_samples": N,
        "feature_names": feature_names,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "test_class_distribution": {
            "safe_y1": int(np.sum(y_test == 1)),
            "shortage_y0": int(np.sum(y_test == 0)),
        },
        "random_state": random_state,
        "cv_folds": 5,
        "models": results,
        "best_benchmark_model": {
            "key": best_model_key,
            "model_type": results[best_model_key]["model_type"],
            "test_accuracy": results[best_model_key]["accuracy"],
            "test_f1": results[best_model_key]["f1_score"],
            "test_roc_auc": results[best_model_key].get("roc_auc"),
        },
    }

    # Save summary report JSON
    report_path = os.path.join(output_dir, "attendance_model_comparison.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload


def print_benchmark_table(payload: dict) -> None:
    """Print a clean ASCII comparison table to the terminal."""
    print("\n" + "=" * 90)
    print(" ATTENDANCE SHORTAGE RISK CLASSIFIER BENCHMARK (STAGE 2)")
    print(" NOTICE: Evaluated on SIMULATED BENCHMARK DATA (attendance_training_data.csv)")
    print("=" * 90)
    print(f" Dataset Split : {payload['train_samples']} Train / {payload['test_samples']} Test (75/25 Stratified)")
    print(f" Test Balance  : Safe (y=1): {payload['test_class_distribution']['safe_y1']} | Shortage (y=0): {payload['test_class_distribution']['shortage_y0']}")
    print("-" * 90)

    header = f"{'Model':<30} | {'CV F1':<7} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<7} | {'F1':<7} | {'ROC-AUC':<7}"
    print(header)
    print("-" * 90)

    for k, m in payload["models"].items():
        name = m["model_type"][:28]
        if m.get("is_baseline"):
            name += " *"
        cv_f1 = f"{m['train_cv_f1_mean']:.4f}"
        acc = f"{m['accuracy'] * 100:.2f}%"
        prec = f"{m['precision']:.4f}"
        rec = f"{m['recall']:.4f}"
        f1 = f"{m['f1_score']:.4f}"
        auc = f"{m.get('roc_auc', 0.0):.4f}"
        print(f"{name:<30} | {cv_f1:<7} | {acc:<8} | {prec:<9} | {rec:<7} | {f1:<7} | {auc:<7}")

    print("-" * 90)
    print(" * Denotes Baseline Model")
    best = payload["best_benchmark_model"]
    print(f" Highest Test F1 Score: {best['model_type']} (F1: {best['test_f1']}, ROC-AUC: {best['test_roc_auc']})")
    print("=" * 90)


if __name__ == "__main__":
    benchmark_data = run_attendance_model_benchmark()
    print_benchmark_table(benchmark_data)
