"""
train_model.py  —  Train Attendance Logistic Regression Model
==============================================================
Standalone training and evaluation script.

Usage:
  python cv_ml/prediction_models/train_model.py
  python cv_ml/prediction_models/train_model.py --data_path cv_ml/training_data/my_attendance_data.csv
  python cv_ml/prediction_models/train_model.py --lr 0.05 --epochs 2000
"""

from __future__ import annotations
import argparse
import sys
import os
import numpy as np

# Ensure project root is on sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from cv_ml.prediction_models.attendance_predictor import AttendancePredictor, DEFAULT_MODEL_PATH
from cv_ml.prediction_models.feature_engineering import FEATURE_NAMES

DATA_DIR = os.path.join(_project_root, "cv_ml", "training_data")
DEFAULT_CSV = os.path.join(DATA_DIR, "attendance_training_data.csv")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Attendance Logistic Regression Model")
    parser.add_argument(
        "--data_path",
        type=str,
        default=DEFAULT_CSV,
        help="Path to labeled training CSV dataset",
    )
    parser.add_argument("--lr", type=float, default=0.05, help="Learning rate for gradient descent")
    parser.add_argument("--epochs", type=int, default=1500, help="Maximum gradient descent iterations")
    parser.add_argument("--batch_size", type=int, default=16, help="Mini-batch size (None for full batch)")
    parser.add_argument("--test_size", type=float, default=0.25, help="Test set split fraction")
    parser.add_argument("--out_path", type=str, default=DEFAULT_MODEL_PATH, help="Destination model JSON")
    return parser.parse_args()


def load_dataset(csv_path: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load training CSV and validate feature columns.
    Expected CSV columns:
      current_percentage,classes_remaining,recent_trend,absence_streak,day_of_week_pattern,final_safe
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Training dataset not found at: {csv_path}")

    import csv
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"Dataset at {csv_path} is empty.")

    X_list = []
    y_list = []

    for idx, row in enumerate(rows):
        try:
            feats = [float(row[col.strip()]) for col in FEATURE_NAMES]
            # Label: 1 = safe (>=75%), 0 = shortage (<75%)
            if "final_safe" in row:
                label = int(float(row["final_safe"]))
            elif "target" in row:
                label = int(float(row["target"]))
            elif "final_below_75" in row:
                # Invert if label was defined as 'below 75'
                label = 1 if int(float(row["final_below_75"])) == 0 else 0
            else:
                raise KeyError("CSV must contain a label column: 'final_safe' (1=Safe, 0=Shortage).")

            X_list.append(feats)
            y_list.append(label)
        except Exception as exc:
            raise ValueError(f"Error parsing row {idx + 1} in {csv_path}: {exc}")

    return np.array(X_list, dtype=np.float64), np.array(y_list, dtype=int), FEATURE_NAMES


def main():
    args = parse_args()
    print("=" * 65)
    print(" Smart Attendance — Logistic Regression Training Pipeline")
    print("=" * 65)
    print(f"Data source   : {args.data_path}")
    print(f"Learning rate : {args.lr}")
    print(f"Max epochs    : {args.epochs}")
    print(f"Batch size    : {args.batch_size}")
    print(f"Test split    : {args.test_size * 100:.0f}%\n")

    if not os.path.exists(args.data_path):
        print(f"[!] Training data file not found: {args.data_path}")
        print("    A documented template is located at:")
        print(f"    {os.path.join(DATA_DIR, 'attendance_training_template.csv')}")
        print("    Place your labeled historical attendance records there to train the model.")
        return 1

    X, y, feat_names = load_dataset(args.data_path)
    print(f"[+] Loaded {len(X)} samples with {len(feat_names)} features.")
    print(f"    Safe (y=1): {int(np.sum(y == 1))} | Shortage (y=0): {int(np.sum(y == 0))}\n")

    predictor = AttendancePredictor(
        learning_rate=args.lr,
        max_iterations=args.epochs,
        batch_size=args.batch_size,
    )

    metrics = predictor.train(X, y, test_size=args.test_size, random_state=42)
    saved_path = predictor.save(args.out_path)

    print("[+] Model training complete!")
    print(f"    Saved model weights to: {saved_path}")
    print("-" * 65)
    print(" Evaluation Metrics on Held-Out Test Set:")
    print(f"   • Train set size : {metrics['train_size']} samples")
    print(f"   • Test set size  : {metrics['test_size']} samples")
    print(f"   • Test Accuracy  : {metrics['accuracy'] * 100:.2f}%")
    print(f"   • Precision      : {metrics['precision']:.4f}")
    print(f"   • Recall         : {metrics['recall']:.4f}")
    print(f"   • F1-Score       : {metrics['f1_score']:.4f}")
    cm = metrics['confusion_matrix']
    print(f"   • Confusion Matrix: [[TN={cm['tn']}, FP={cm['fp']}], [FN={cm['fn']}, TP={cm['tp']}]]")
    print("-" * 65)
    print(" Learned Feature Weights (w):")
    for feat, w in zip(feat_names, predictor.optimiser.weights_):
        print(f"   • {feat:<22} : {w:+.4f}")
    print(f"   • {'bias (b)':<22} : {predictor.optimiser.bias_:+.4f}")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
