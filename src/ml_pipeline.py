"""
Feature extraction (BoW, TF-IDF), dimensionality reduction (Chi2, Mutual Info, TruncatedSVD),
and traditional ML models with GridSearchCV for UCS551.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def build_features(
    train_texts: list[str],
    val_texts: list[str],
    test_texts: list[str],
    method: str = "tfidf",
    max_features: int = 1500,
    ngram_range: tuple[int, int] = (1, 2),
) -> tuple[Any, Any, Any, Any]:
    """Extract BoW or TF-IDF features."""
    if method == "bow":
        vec = CountVectorizer(max_features=max_features, ngram_range=ngram_range)
    elif method == "tfidf":
        vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, sublinear_tf=True)
    else:
        raise ValueError(f"Unknown feature method: {method}")

    X_train = vec.fit_transform(train_texts)
    X_val = vec.transform(val_texts)
    X_test = vec.transform(test_texts)
    return X_train, X_val, X_test, vec


def apply_dim_reduction(
    X_train: Any,
    y_train: np.ndarray,
    X_val: Any,
    X_test: Any,
    method: str = "none",
    k: int = 300,
) -> tuple[Any, Any, Any]:
    """Apply Chi-square, Mutual Information, or TruncatedSVD."""
    if method == "none":
        return X_train, X_val, X_test

    n_features = X_train.shape[1]
    k_eff = min(k, n_features - 1) if n_features > 1 else n_features

    if method == "chi2":
        selector = SelectKBest(chi2, k=k_eff)
        return selector.fit_transform(X_train, y_train), selector.transform(X_val), selector.transform(X_test)
    if method == "mutual_info":
        selector = SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=42), k=k_eff)
        return selector.fit_transform(X_train, y_train), selector.transform(X_val), selector.transform(X_test)
    if method == "svd":
        svd = TruncatedSVD(n_components=min(k_eff, X_train.shape[0] - 1), random_state=42)
        return svd.fit_transform(X_train), svd.transform(X_val), svd.transform(X_test)
    raise ValueError(f"Unknown reduction method: {method}")


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute standard classification metrics."""
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc_ovr"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr"))
        except Exception:
            metrics["roc_auc_ovr"] = None
    else:
        metrics["roc_auc_ovr"] = None
    return metrics


def get_ml_model_configs(allow_negative: bool = False) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Return traditional ML models and hyperparameter grids."""
    configs: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "KNN": (
            KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7, 11], "metric": ["cosine", "euclidean"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {"max_depth": [5, 10, 20, None], "min_samples_split": [2, 5, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42),
            {"n_estimators": [50, 100, 200], "max_depth": [10, 20, None]},
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"C": [0.1, 1.0, 10.0]},
        ),
        "SVM": (
            LinearSVC(random_state=42, max_iter=2000),
            {"C": [0.1, 1.0, 10.0]},
        ),
    }
    if not allow_negative:
        configs["Naive Bayes"] = (
            MultinomialNB(),
            {"alpha": [0.1, 0.5, 1.0]},
        )
    return configs


def train_and_evaluate_ml(
    X_train: Any,
    y_train: np.ndarray,
    X_test: Any,
    y_test: np.ndarray,
    allow_negative: bool = False,
) -> list[dict[str, Any]]:
    """Run GridSearchCV for all traditional ML models and evaluate on test set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results: list[dict[str, Any]] = []

    for name, (estimator, param_grid) in get_ml_model_configs(allow_negative=allow_negative).items():
        t0 = time.perf_counter()
        grid = GridSearchCV(estimator, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        grid.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        best_model = grid.best_estimator_
        t1 = time.perf_counter()
        y_pred = best_model.predict(X_test)
        inf_time = time.perf_counter() - t1

        y_proba = best_model.predict_proba(X_test) if hasattr(best_model, "predict_proba") else None
        metrics = evaluate_predictions(y_test, y_pred, y_proba)
        metrics.update(
            {
                "model": name,
                "best_params": grid.best_params_,
                "cv_f1_macro": float(grid.best_score_),
                "train_time_s": float(train_time),
                "inference_time_s": float(inf_time),
            }
        )
        results.append(metrics)

    return results
