"""
train_academic_models.py
========================
Trains, tunes, and evaluates regression models for academic final mark (G3) prediction
using the official UCI Student Performance benchmark dataset (Mathematics course),
focused strictly on Academic Metrics (Four-Feature Model):
  - G1 (First Period Grade, 0-20)
  - G2 (Second Period Grade, 0-20)
  - failures (Past class failures, 0-4)
  - studytime (Weekly study time, 1-4)

Eliminates school absences and noisy demographic/family background features to ensure
honest, transparent, and viva-ready modeling without data leakage.

Models Compared:
- Linear Regression (Ordinary Least Squares baseline)
- Decision Tree Regressor (Orthogonal partitioning)
- Random Forest Regressor (Bagged ensemble of decision trees)

DISCLAIMER & VIVA NOTICE:
-------------------------
The UCI dataset represents Portuguese secondary school pupils (Cortez & Silva, 2008)
graded on a 0–20 scale. It is an educational machine learning benchmark demonstrating
regression mechanics, cross-validation, and error metrics. It is NOT representative of
RV University engineering students or Indian university semester grading systems.
"""

from __future__ import annotations

import os
import sys
import json
import csv
import warnings
import joblib
import numpy as np
import pandas as pd

# Suppress sklearn future/user warnings during training runs
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure project root is available in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from sklearn.model_selection import KFold, GridSearchCV, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from cv_ml.academic_models.academic_evaluator import evaluate_regression

DATA_DIR = os.path.join(_project_root, "cv_ml", "academic_data")
CSV_PATH = os.path.join(DATA_DIR, "student-mat.csv")
SAVED_DIR = os.path.join(_project_root, "cv_ml", "academic_models", "saved_models")

# Strictly Academic features (Four-feature schema: G1, G2, studytime, failures)
NUMERICAL_FEATURES_ACADEMIC = ["G1", "G2", "studytime", "failures"]
NUMERICAL_FEATURES_EARLY = ["studytime", "failures"]
CATEGORICAL_FEATURES: list[str] = []

TARGET_VARIABLE = "G3"


def load_academic_dataset(csv_path: str = CSV_PATH) -> list[dict]:
    """Load and parse the semicolon-delimited UCI math dataset."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Academic dataset not found at: {csv_path}")

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        rows = list(reader)

    if not rows:
        raise ValueError(f"Dataset at {csv_path} is empty.")

    return rows


def build_feature_matrices(rows: list[dict], scenario: str = "mid"):
    """
    Construct feature dictionary list X and target array y for academic/attendance features.

    Parameters
    ----------
    rows : list of dicts from CSV
    scenario : 'mid' (Academic & Attendance with G1, G2) or 'early' (Pre-exam non-grade only)
    """
    if scenario == "mid":
        num_cols = NUMERICAL_FEATURES_ACADEMIC
    elif scenario == "early":
        num_cols = NUMERICAL_FEATURES_EARLY
    else:
        raise ValueError(f"Unknown scenario: {scenario}. Choose 'mid' or 'early'.")

    X_dict = []
    y_list = []

    for r in rows:
        item = {}
        for c in num_cols:
            item[c] = float(r[c])
        X_dict.append(item)
        y_list.append(float(r[TARGET_VARIABLE]))

    return X_dict, np.array(y_list, dtype=np.float64), num_cols, []


def build_preprocessor(num_cols: list[str]) -> ColumnTransformer:
    """Build leak-free preprocessor applying StandardScaler to numeric features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
        ]
    )


def train_and_evaluate_scenario(
    rows: list[dict],
    scenario: str = "mid",
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """
    Train, cross-validate, and test Linear Regression, Decision Tree, and Random Forest
    using strictly academic and attendance metrics under leak-free conditions.
    """
    X_dict, y, num_cols, _ = build_feature_matrices(rows, scenario=scenario)
    df = pd.DataFrame(X_dict)

    # 1. Held-out train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=test_size, random_state=random_state
    )

    # 2. 5-Fold cross-validation scheme within training split
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    scenario_name = (
        "Academic & Attendance Metrics (with G1 & G2)"
        if scenario == "mid"
        else "Early Academic & Attendance Metrics (Pre-Exam Only)"
    )
    print(f"\n=========================================================================")
    print(f" TRAINING: {scenario_name}")
    print(f" Split: {len(X_train)} Train / {len(X_test)} Test (80/20, seed={random_state})")
    print(f" Input Features ({len(num_cols)}): {num_cols}")
    print(f"=========================================================================")

    models_eval = {}
    fitted_pipelines = {}

    # ── Model 1: Linear Regression ─────────────────────────────────
    print(f"  [1/3] Training & Cross-Validating: Linear Regression (OLS)...", flush=True)
    pipe_lr = Pipeline([
        ("preprocessor", build_preprocessor(num_cols)),
        ("regressor", LinearRegression()),
    ])

    cv_scores_lr = cross_validate(
        pipe_lr, X_train, y_train, cv=cv,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    )
    pipe_lr.fit(X_train, y_train)
    y_pred_lr = pipe_lr.predict(X_test)
    test_metrics_lr = evaluate_regression(y_test, y_pred_lr)

    models_eval["Linear_Regression"] = {
        "model_name": "Linear Regression",
        "best_params": {"fit_intercept": True},
        "cv_mae_mean": round(float(-np.mean(cv_scores_lr["test_mae"])), 4),
        "cv_mae_std": round(float(np.std(cv_scores_lr["test_mae"])), 4),
        "cv_rmse_mean": round(float(-np.mean(cv_scores_lr["test_rmse"])), 4),
        "cv_rmse_std": round(float(np.std(cv_scores_lr["test_rmse"])), 4),
        "cv_r2_mean": round(float(np.mean(cv_scores_lr["test_r2"])), 4),
        "cv_r2_std": round(float(np.std(cv_scores_lr["test_r2"])), 4),
        "test_mae": test_metrics_lr["mae"],
        "test_rmse": test_metrics_lr["rmse"],
        "test_r2": test_metrics_lr["r2"],
    }
    fitted_pipelines["Linear_Regression"] = pipe_lr

    # ── Model 2: Decision Tree Regressor ───────────────────────────
    print(f"  [2/3] Tuning & Cross-Validating: Decision Tree Regressor...", flush=True)
    pipe_dt = Pipeline([
        ("preprocessor", build_preprocessor(num_cols)),
        ("regressor", DecisionTreeRegressor(random_state=random_state)),
    ])
    param_grid_dt = {
        "regressor__max_depth": [2, 3, 4, 5, 6, None],
        "regressor__min_samples_split": [2, 5, 10],
        "regressor__min_samples_leaf": [1, 2, 4],
    }
    grid_dt = GridSearchCV(
        pipe_dt, param_grid_dt, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1
    )
    grid_dt.fit(X_train, y_train)
    best_pipe_dt = grid_dt.best_estimator_

    best_dt_cv = cross_validate(
        best_pipe_dt, X_train, y_train, cv=cv,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    )
    y_pred_dt = best_pipe_dt.predict(X_test)
    test_metrics_dt = evaluate_regression(y_test, y_pred_dt)

    models_eval["Decision_Tree"] = {
        "model_name": "Decision Tree Regressor",
        "best_params": {k.replace("regressor__", ""): v for k, v in grid_dt.best_params_.items()},
        "cv_mae_mean": round(float(-np.mean(best_dt_cv["test_mae"])), 4),
        "cv_mae_std": round(float(np.std(best_dt_cv["test_mae"])), 4),
        "cv_rmse_mean": round(float(-np.mean(best_dt_cv["test_rmse"])), 4),
        "cv_rmse_std": round(float(np.std(best_dt_cv["test_rmse"])), 4),
        "cv_r2_mean": round(float(np.mean(best_dt_cv["test_r2"])), 4),
        "cv_r2_std": round(float(np.std(best_dt_cv["test_r2"])), 4),
        "test_mae": test_metrics_dt["mae"],
        "test_rmse": test_metrics_dt["rmse"],
        "test_r2": test_metrics_dt["r2"],
    }
    fitted_pipelines["Decision_Tree"] = best_pipe_dt

    # ── Model 3: Random Forest Regressor ───────────────────────────
    print(f"  [3/3] Tuning & Cross-Validating: Random Forest Regressor...", flush=True)
    pipe_rf = Pipeline([
        ("preprocessor", build_preprocessor(num_cols)),
        ("regressor", RandomForestRegressor(random_state=random_state)),
    ])
    param_grid_rf = {
        "regressor__n_estimators": [50, 100],
        "regressor__max_depth": [3, 5, 8, None],
        "regressor__min_samples_split": [2, 5],
    }
    grid_rf = GridSearchCV(
        pipe_rf, param_grid_rf, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1
    )
    grid_rf.fit(X_train, y_train)
    best_pipe_rf = grid_rf.best_estimator_

    best_rf_cv = cross_validate(
        best_pipe_rf, X_train, y_train, cv=cv,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    )
    y_pred_rf = best_pipe_rf.predict(X_test)
    test_metrics_rf = evaluate_regression(y_test, y_pred_rf)

    models_eval["Random_Forest"] = {
        "model_name": "Random Forest Regressor",
        "best_params": {k.replace("regressor__", ""): v for k, v in grid_rf.best_params_.items()},
        "cv_mae_mean": round(float(-np.mean(best_rf_cv["test_mae"])), 4),
        "cv_mae_std": round(float(np.std(best_rf_cv["test_mae"])), 4),
        "cv_rmse_mean": round(float(-np.mean(best_rf_cv["test_rmse"])), 4),
        "cv_rmse_std": round(float(np.std(best_rf_cv["test_rmse"])), 4),
        "cv_r2_mean": round(float(np.mean(best_rf_cv["test_r2"])), 4),
        "cv_r2_std": round(float(np.std(best_rf_cv["test_r2"])), 4),
        "test_mae": test_metrics_rf["mae"],
        "test_rmse": test_metrics_rf["rmse"],
        "test_r2": test_metrics_rf["r2"],
    }
    fitted_pipelines["Random_Forest"] = best_pipe_rf

    best_model_key = min(models_eval.keys(), key=lambda k: models_eval[k]["cv_mae_mean"])

    # Extract feature names & importances from the selected best model (Linear Regression)
    selected_pipe = fitted_pipelines[best_model_key]
    selected_reg = selected_pipe.named_steps["regressor"]
    selected_prep = selected_pipe.named_steps["preprocessor"]
    transformed_feature_names = selected_prep.get_feature_names_out().tolist()

    if hasattr(selected_reg, "coef_"):
        abs_coefs = np.abs(selected_reg.coef_)
        total_abs = float(np.sum(abs_coefs))
        rel_importances = (abs_coefs / total_abs) if total_abs > 0 else np.zeros_like(abs_coefs)
        feature_importance_list = sorted(
            [
                {
                    "feature": f.replace("num__", ""),
                    "importance": round(float(imp), 4),
                    "coefficient": round(float(c), 4),
                    "abs_coefficient": round(float(abs_c), 4),
                    "direction": "positive" if float(c) >= 0 else "negative",
                    "method": "relative_absolute_standardized_coefficient",
                }
                for f, imp, c, abs_c in zip(transformed_feature_names, rel_importances, selected_reg.coef_, abs_coefs)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )
    else:
        importances = selected_reg.feature_importances_.tolist()
        feature_importance_list = sorted(
            [{"feature": f.replace("num__", ""), "importance": round(imp, 4)}
             for f, imp in zip(transformed_feature_names, importances)],
            key=lambda x: x["importance"],
            reverse=True,
        )

    return {
        "scenario_key": scenario,
        "scenario_name": scenario_name,
        "input_features": {
            "numerical": num_cols,
            "categorical": [],
            "total_pre_encoded": len(num_cols),
            "total_encoded": len(transformed_feature_names),
        },
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "models": models_eval,
        "best_model_key": best_model_key,
        "best_model_name": models_eval[best_model_key]["model_name"],
        "fitted_pipelines": fitted_pipelines,
        "feature_importances": feature_importance_list,
    }


def run_academic_training(
    csv_path: str = CSV_PATH,
    saved_dir: str = SAVED_DIR,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """Run training and comparison across academic & attendance features."""
    os.makedirs(saved_dir, exist_ok=True)
    rows = load_academic_dataset(csv_path)

    # 1. Train Mid-Semester (G1, G2, studytime, failures)
    res_a = train_and_evaluate_scenario(
        rows, scenario="mid", test_size=test_size, random_state=random_state
    )

    # 2. Train Early-Semester (studytime, failures)
    res_b = train_and_evaluate_scenario(
        rows, scenario="early", test_size=test_size, random_state=random_state
    )

    # 3. Save best pipelines via joblib
    best_pipe_a = res_a["fitted_pipelines"][res_a["best_model_key"]]
    joblib.dump(best_pipe_a, os.path.join(saved_dir, "setting_a_best_model.joblib"))

    best_pipe_b = res_b["fitted_pipelines"][res_b["best_model_key"]]
    joblib.dump(best_pipe_b, os.path.join(saved_dir, "setting_b_best_model.joblib"))

    # Also save Random Forest pipelines specifically
    joblib.dump(res_a["fitted_pipelines"]["Random_Forest"], os.path.join(saved_dir, "setting_a_random_forest.joblib"))
    joblib.dump(res_b["fitted_pipelines"]["Random_Forest"], os.path.join(saved_dir, "setting_b_random_forest.joblib"))

    # Save feature importances to JSON
    with open(os.path.join(saved_dir, "setting_a_feature_importance.json"), "w", encoding="utf-8") as f:
        json.dump(res_a["feature_importances"], f, indent=2)

    with open(os.path.join(saved_dir, "setting_b_feature_importance.json"), "w", encoding="utf-8") as f:
        json.dump(res_b["feature_importances"], f, indent=2)

    comparison_report = {
        "notice": (
            "EDUCATIONAL BENCHMARK NOTICE: Trained on the UCI Mathematics Student Performance dataset "
            "(Cortez & Silva, 2008) using strictly Academic & Attendance features. Results reflect model capacity, "
            "error characteristics, and scenario differences on this benchmark. They are NOT representative of "
            "RV University students or Indian engineering grading standards."
        ),
        "dataset_source": "UCI Machine Learning Repository: Student Performance (student-mat.csv)",
        "total_records": len(rows),
        "target": "G3 (Final Grade, 0-20 scale)",
        "train_samples": res_a["train_samples"],
        "test_samples": res_a["test_samples"],
        "split_ratio": "80/20",
        "random_state": random_state,
        "cv_folds": 5,
        "scenarios": {
            "setting_a_mid_semester": {
                "name": res_a["scenario_name"],
                "features": res_a["input_features"],
                "best_model": res_a["best_model_name"],
                "models": res_a["models"],
            },
            "setting_b_early_semester": {
                "name": res_b["scenario_name"],
                "features": res_b["input_features"],
                "best_model": res_b["best_model_name"],
                "models": res_b["models"],
            },
        },
    }

    report_path = os.path.join(saved_dir, "academic_model_comparison.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=2)

    return comparison_report


def print_comparison_tables(report: dict) -> None:
    """Print structured comparison tables for both scenarios."""
    print("\n" + "=" * 90)
    print(" ACADEMIC PERFORMANCE REGRESSION BENCHMARK")
    print(" Target: G3 (Final Examination Grade, 0–20 Scale)")
    print(" Features: Academic & Attendance Metrics Only")
    print(" NOTICE: Evaluated on UCI Student Performance Benchmark (student-mat.csv)")
    print("=" * 90)

    for scen_key, scen in report["scenarios"].items():
        print(f"\n--- {scen['name']} ---")
        print(f"Features ({len(scen['features']['numerical'])}): {scen['features']['numerical']}")
        print("-" * 90)
        hdr = f"{'Model':<26} | {'CV MAE':<12} | {'Test MAE':<9} | {'Test RMSE':<10} | {'Test R²':<8} | Best Hyperparameters"
        print(hdr)
        print("-" * 90)

        for m_key, m in scen["models"].items():
            cv_mae = f"{m['cv_mae_mean']:.3f} ± {m['cv_mae_std']:.3f}"
            t_mae = f"{m['test_mae']:.3f}"
            t_rmse = f"{m['test_rmse']:.3f}"
            t_r2 = f"{m['test_r2']:+.3f}"
            params = str(m["best_params"])
            print(f"{m['model_name']:<26} | {cv_mae:<12} | {t_mae:<9} | {t_rmse:<10} | {t_r2:<8} | {params}")

        print("-" * 90)
        print(f"  Recommended by Cross-Validation: {scen['best_model']}")


if __name__ == "__main__":
    rep = run_academic_training()
    print_comparison_tables(rep)
