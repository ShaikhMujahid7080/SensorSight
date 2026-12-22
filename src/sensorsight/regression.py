"""NumPy implementations of simple linear regression training."""

import numpy as np


def mse(y_true, y_pred):
    """Return mean squared error for matching nonempty vectors."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("Expected matching nonempty vectors")
    return float(np.mean((predicted - actual) ** 2))


def cost_function(x, y, w, b):
    """Return half the mean squared error for predictions w*x + b."""
    return mse(y, w * np.asarray(x, dtype=float) + b) / 2


def gradient_descent(x, y, learning_rate=0.05, iterations=1000):
    """Fit a line on a one-dimensional feature and return weights and costs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not x.size:
        raise ValueError("Expected matching nonempty vectors")
    if learning_rate <= 0 or iterations < 1:
        raise ValueError("Learning rate and iterations must be positive")
    w, b = 0.0, 0.0
    costs = [cost_function(x, y, w, b)]
    for _ in range(iterations):
        error = w * x + b - y
        dw = np.mean(error * x)
        db = np.mean(error)
        w -= learning_rate * dw
        b -= learning_rate * db
        costs.append(cost_function(x, y, w, b))
    return float(w), float(b), np.asarray(costs)
