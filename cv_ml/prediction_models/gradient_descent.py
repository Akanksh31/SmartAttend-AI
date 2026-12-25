"""
Gradient Descent Optimiser  —  Traditional Machine Learning
===========================================================
Pure Python + NumPy implementation of Gradient Descent for training
a binary Logistic Regression model.

Mathematical Formulation
------------------------
1. Linear Combination:
   z = X @ w + b

2. Activation (Sigmoid):
   y_hat = σ(z) = 1 / (1 + e^(-z))

3. Loss Function (Binary Cross-Entropy):
   L(w, b) = - (1 / N) * Σ [ y * ln(y_hat) + (1 - y) * ln(1 - y_hat) ]

4. Gradients (derived via chain rule: ∂L/∂w = ∂L/∂y_hat * ∂y_hat/∂z * ∂z/∂w):
   ∂L/∂w = (1 / N) * X^T @ (y_hat - y)
   ∂L/∂b = (1 / N) * Σ (y_hat - y)

5. Parameter Update Rule:
   w ← w - α * ∂L/∂w
   b ← b - α * ∂L/∂b
   where α is the learning rate.
"""

from __future__ import annotations
import numpy as np


class GradientDescent:
    """
    Gradient Descent optimiser for Logistic Regression.

    Parameters
    ----------
    learning_rate : float
        Step size α for parameter updates (default 0.01).
    max_iterations : int
        Maximum number of training epochs (default 1000).
    batch_size : int | None
        Size of mini-batches. None → full-batch gradient descent.
    tolerance : float
        Early-stopping threshold on loss improvement (default 1e-6).
    random_state : int | None
        Seed for reproducible batch shuffling.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iterations: int = 1000,
        batch_size: int | None = 32,
        tolerance: float = 1e-6,
        random_state: int | None = 42,
    ):
        self.learning_rate = float(learning_rate)
        self.max_iterations = int(max_iterations)
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.tolerance = float(tolerance)
        self.random_state = random_state

        # Trained parameters
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    # ── Activation ───────────────────────────────────────────────────

    @staticmethod
    def sigmoid(z: np.ndarray | float) -> np.ndarray:
        """
        Compute σ(z) = 1 / (1 + e^(-z)) with numerical stability against overflow.
        Clips input into [-250.0, 250.0] where float64 exponentiation is exact and overflow-free.
        """
        z_arr = np.clip(np.asarray(z, dtype=np.float64), -250.0, 250.0)
        return 1.0 / (1.0 + np.exp(-z_arr))

    # ── Loss ─────────────────────────────────────────────────────────

    @staticmethod
    def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute average binary cross-entropy loss:
        L = - (1 / N) * Σ [ y * ln(y_pred) + (1 - y) * ln(1 - y_pred) ]
        """
        y_true = np.asarray(y_true, dtype=np.float64).flatten()
        y_pred = np.asarray(y_pred, dtype=np.float64).flatten()

        eps = 1e-12  # prevent log(0)
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
        return float(loss)

    # ── Gradients ────────────────────────────────────────────────────

    @staticmethod
    def compute_gradients(
        X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """
        Compute ∂L/∂w and ∂L/∂b.

        Parameters
        ----------
        X : np.ndarray of shape (N, D)
        y_true : np.ndarray of shape (N,)
        y_pred : np.ndarray of shape (N,)

        Returns
        -------
        (dw, db) : tuple
            dw : shape (D,) gradient w.r.t weights
            db : float gradient w.r.t bias
        """
        N = X.shape[0]
        error = y_pred - y_true
        dw = (1.0 / N) * (X.T @ error)
        db = float(np.mean(error))
        return dw, db

    # ── Single Step ──────────────────────────────────────────────────

    def step(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Perform one parameter update step using gradient descent.
        Returns the loss computed on this batch before update.
        """
        if self.weights_ is None:
            self.weights_ = np.zeros(X.shape[1], dtype=np.float64)
            self.bias_ = 0.0

        # 1. Forward pass
        z = X @ self.weights_ + self.bias_
        y_pred = self.sigmoid(z)

        # 2. Compute loss
        loss = self.binary_cross_entropy(y, y_pred)

        # 3. Compute gradients
        dw, db = self.compute_gradients(X, y, y_pred)

        # 4. Update parameters
        self.weights_ -= self.learning_rate * dw
        self.bias_ -= self.learning_rate * db

        return loss

    # ── Training Loop ────────────────────────────────────────────────

    def run(self, X: np.ndarray, y: np.ndarray) -> GradientDescent:
        """
        Run the full gradient descent optimisation loop until max_iterations
        or until the loss change falls below tolerance (early stopping).
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).flatten()

        N, D = X.shape
        self.weights_ = np.zeros(D, dtype=np.float64)
        self.bias_ = 0.0
        self.loss_history_ = []

        rng = np.random.RandomState(self.random_state)
        prev_loss = float("inf")

        for iteration in range(self.max_iterations):
            if self.batch_size is None or self.batch_size >= N:
                # Full-batch gradient descent
                loss = self.step(X, y)
            else:
                # Mini-batch gradient descent with random shuffling
                indices = rng.permutation(N)
                batch_losses = []
                for start_idx in range(0, N, self.batch_size):
                    batch_idx = indices[start_idx : start_idx + self.batch_size]
                    X_batch = X[batch_idx]
                    y_batch = y[batch_idx]
                    b_loss = self.step(X_batch, y_batch)
                    batch_losses.append(b_loss)
                loss = float(np.mean(batch_losses))

            self.loss_history_.append(loss)

            # Early stopping check
            if abs(prev_loss - loss) < self.tolerance:
                break
            prev_loss = loss

        return self

    # ── Inference ────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return predicted probability P(y = 1 | X).
        """
        if self.weights_ is None:
            raise RuntimeError("Model has not been trained yet. Call run() first.")
        X = np.asarray(X, dtype=np.float64)
        z = X @ self.weights_ + self.bias_
        return self.sigmoid(z)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Return binary classification label: 1 if P(y=1) >= threshold else 0.
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


# Top-level functional aliases for direct mathematical utility
sigmoid = GradientDescent.sigmoid
binary_cross_entropy = GradientDescent.binary_cross_entropy
