"""Binary logistic regression and validation threshold utilities."""

from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sensorsight.pipeline import build_preprocessing_pipeline


def sigmoid(z):
    """Map linear scores to probabilities, clipping for numerical stability."""
    return 1 / (1 + np.exp(-np.clip(z, -709, 709)))


def train_logistic(X_train, y_train, class_weight=None):
    """Fit preprocessing and logistic regression on training rows only."""
    model = Pipeline([
        ("preprocessing", build_preprocessing_pipeline()),
        ("classifier", LogisticRegression(class_weight=class_weight, max_iter=2000, random_state=1111)),
    ])
    return model.fit(X_train, y_train)


def metrics_from_scratch(y_true, y_pred):
    """Compute precision, recall and F1 from binary confusion counts."""
    actual, predicted = np.asarray(y_true), np.asarray(y_pred)
    if actual.ndim != 1 or actual.shape != predicted.shape or not np.isin(actual, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("Expected matching binary vectors.")
    tn = np.sum((actual == 0) & (predicted == 0))
    fp = np.sum((actual == 0) & (predicted == 1))
    fn = np.sum((actual == 1) & (predicted == 0))
    tp = np.sum((actual == 1) & (predicted == 1))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": float(precision), "recall": float(recall), "f1": float(f1)}


def recall_focused_threshold(y_true, probabilities, min_recall=0.90):
    """Maximize validation precision subject to the requested minimum recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    eligible = np.flatnonzero((recall[:-1] >= min_recall) & (thresholds < 0.5))
    if not len(eligible):
        raise ValueError("No threshold meets the requested recall.")
    best = max(eligible, key=lambda i: (precision[i], thresholds[i]))
    return float(thresholds[best])


def train_knn(X_train, y_train, k=5):
    """Return a fitted Euclidean KNN classifier and fit time in seconds."""
    model = KNeighborsClassifier(n_neighbors=k, metric="minkowski", p=2,
                                 algorithm="brute", n_jobs=1)
    start = perf_counter()
    model.fit(X_train, y_train)
    return model, perf_counter() - start


def train_naive_bayes(X_train, y_train):
    """Return a fitted Gaussian NB classifier and fit time in seconds."""
    model = GaussianNB()
    start = perf_counter()
    model.fit(X_train, y_train)
    return model, perf_counter() - start


def train_decision_tree(X_train, y_train, criterion="gini", max_depth=5):
    """Fit a balanced decision tree on preprocessed training features."""
    return DecisionTreeClassifier(criterion=criterion, max_depth=max_depth,
                                  class_weight="balanced", random_state=1313).fit(X_train, y_train)


def train_svm(X_train, y_train, kernel="rbf"):
    """Fit a balanced support vector classifier on scaled training features."""
    return SVC(kernel=kernel, C=1.0, gamma="scale", class_weight="balanced").fit(X_train, y_train)
