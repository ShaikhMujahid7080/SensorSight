"""Validation-based comparisons of linear, Ridge and Lasso regression."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

ALPHAS = (0, 0.001, 0.01, 0.1, 1, 10, 100)


def alpha_sweep(X_train, y_train, X_val, y_val, alphas=ALPHAS):
    """Fit models on training features and return scores and fitted estimators.

    At alpha zero both penalties vanish, so the OLS fit is reused for both
    model labels. Features should be scaled using training statistics.
    """
    baseline = LinearRegression().fit(X_train, y_train)
    models = {("Linear", 0): baseline}
    for alpha in alphas:
        if alpha < 0:
            raise ValueError("Alpha must be nonnegative")
        if alpha == 0:
            models[("Ridge", 0)] = baseline
            models[("Lasso", 0)] = baseline
        else:
            models[("Ridge", alpha)] = Ridge(alpha=alpha).fit(X_train, y_train)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                lasso = Lasso(alpha=alpha, max_iter=100000, tol=1e-4).fit(X_train, y_train)
            lasso.converged_ = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            models[("Lasso", alpha)] = lasso

    rows = []
    for (name, alpha), model in models.items():
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        rows.append({"model": name, "alpha": alpha,
                     "train_r2": r2_score(y_train, train_pred),
                     "train_mse": mean_squared_error(y_train, train_pred),
                     "val_r2": r2_score(y_val, val_pred),
                     "val_mse": mean_squared_error(y_val, val_pred),
                     "nonzero_coefficients": int(np.count_nonzero(model.coef_)),
                     "converged": getattr(model, "converged_", True)})
    return pd.DataFrame(rows), models
