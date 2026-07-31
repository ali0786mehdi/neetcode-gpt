import numpy as np
from typing import List


class Solution:
    def forward_and_backward(
        self,
        x: List[float],
        W1: List[List[float]], b1: List[float],
        W2: List[List[float]], b2: List[float],
        y_true: List[float]
    ) -> dict:

    # Convert inputs to NumPy arrays
        x = np.array(x, dtype=np.float64)
        W1 = np.array(W1, dtype=np.float64)
        b1 = np.array(b1, dtype=np.float64)
        W2 = np.array(W2, dtype=np.float64)
        b2 = np.array(b2, dtype=np.float64)
        y_true = np.array(y_true, dtype=np.float64)

    # ---------- Forward Pass ----------

    # First Linear Layer
        z1 = np.dot(W1, x) + b1

    # ReLU Activation
        a1 = np.maximum(0, z1)

    # Second Linear Layer (Prediction)
        y_pred = np.dot(W2, a1) + b2

    # Mean Squared Error Loss
        loss = np.mean((y_pred - y_true) ** 2)

    # ---------- Backward Pass ----------

    # Gradient of MSE Loss w.r.t. predictions
        n = y_true.size
        dz2 = (2 / n) * (y_pred - y_true)

    # Gradients for W2 and b2
        dW2 = np.outer(dz2, a1)
        db2 = dz2

    # Gradient flowing back into hidden layer
        da1 = np.dot(W2.T, dz2)

    # ReLU derivative
        dz1 = da1 * (z1 > 0)

    # Gradients for W1 and b1
        dW1 = np.outer(dz1, x)
        db1 = dz1

    # ---------- Return ----------

        return {
            "loss": round(float(loss), 4),
            "dW1": np.round(dW1, 4).tolist(),
            "db1": np.round(db1, 4).tolist(),
            "dW2": np.round(dW2, 4).tolist(),
            "db2": np.round(db2, 4).tolist()
        }
