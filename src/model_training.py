"""
Model training, cross-validation, hyperparameter tuning, and evaluation
for the 5-class road anomaly classification task.

Trains Random Forest, XGBoost, SVM (RBF), KNN, and MLP classifiers,
performs stratified K-fold CV, grid-search tuning, and generates
publication-quality evaluation artefacts.
"""

import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    CV_FOLDS,
    FIGURES_DIR,
    MODEL_HYPERPARAMS,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Model definitions
# ------------------------------------------------------------------ #

def get_base_models() -> Dict[str, Any]:
    """Return a dictionary of model name → untrained estimator.

    Returns:
        Ordered dict of classifiers with sensible defaults.
    """
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=RANDOM_SEED,
            verbosity=0,
        ),
        "SVM": SVC(
            kernel="rbf", C=10, gamma="scale",
            probability=True, random_state=RANDOM_SEED,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            max_iter=1000,
            early_stopping=True,
            random_state=RANDOM_SEED,
        ),
    }


# ------------------------------------------------------------------ #
#  Cross-validation
# ------------------------------------------------------------------ #

def cross_validate_models(
    X: np.ndarray,
    y: np.ndarray,
    models: Optional[Dict[str, Any]] = None,
    cv_folds: int = CV_FOLDS,
) -> pd.DataFrame:
    """Run stratified K-fold cross-validation for every model.

    Args:
        X: Feature matrix (scaled, selected).
        y: Encoded labels.
        models: Dict of model name → estimator. Defaults to base models.
        cv_folds: Number of CV folds.

    Returns:
        DataFrame with per-model mean ± std metrics.
    """
    if models is None:
        models = get_base_models()

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    scoring = ["accuracy", "f1_weighted", "f1_macro", "precision_weighted", "recall_weighted"]

    results: List[Dict[str, Any]] = []

    for name, estimator in models.items():
        logger.info("Cross-validating %s (%d-fold) …", name, cv_folds)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            cv_results = cross_validate(
                estimator, X, y, cv=skf, scoring=scoring,
                return_train_score=False, n_jobs=-1,
            )

        row: Dict[str, Any] = {"Model": name}
        for metric in scoring:
            key = f"test_{metric}"
            mean = float(np.mean(cv_results[key]))
            std = float(np.std(cv_results[key]))
            row[f"{metric}_mean"] = round(mean, 4)
            row[f"{metric}_std"] = round(std, 4)
        results.append(row)

        logger.info(
            "  %s  →  Accuracy=%.4f (±%.4f)  F1_w=%.4f (±%.4f)",
            name,
            row["accuracy_mean"], row["accuracy_std"],
            row["f1_weighted_mean"], row["f1_weighted_std"],
        )

    return pd.DataFrame(results)


# ------------------------------------------------------------------ #
#  Hyperparameter tuning
# ------------------------------------------------------------------ #

def tune_hyperparameters(
    X: np.ndarray,
    y: np.ndarray,
    models: Optional[Dict[str, Any]] = None,
    cv_folds: int = CV_FOLDS,
) -> Dict[str, Any]:
    """Grid-search hyperparameter tuning for each model.

    Args:
        X: Training feature matrix.
        y: Training labels.
        models: Dict of model name → estimator.
        cv_folds: Number of CV folds.

    Returns:
        Dict of model name → best fitted estimator.
    """
    if models is None:
        models = get_base_models()

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    best_models: Dict[str, Any] = {}

    for name, estimator in models.items():
        param_grid = MODEL_HYPERPARAMS.get(name)
        if param_grid is None:
            logger.warning("No hyperparameter grid for %s – using defaults", name)
            estimator.fit(X, y)
            best_models[name] = estimator
            continue

        logger.info("Tuning %s via GridSearchCV …", name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs = GridSearchCV(
                estimator, param_grid,
                cv=skf, scoring="f1_weighted",
                n_jobs=-1, refit=True, verbose=0,
            )
            gs.fit(X, y)

        best_models[name] = gs.best_estimator_
        logger.info(
            "  %s best params: %s  |  best CV F1_w=%.4f",
            name, gs.best_params_, gs.best_score_,
        )

    return best_models


# ------------------------------------------------------------------ #
#  Test-set evaluation
# ------------------------------------------------------------------ #

def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    model_name: str = "Model",
) -> Dict[str, Any]:
    """Evaluate a single model on the held-out test set.

    Args:
        model: Trained classifier.
        X_test: Test feature matrix.
        y_test: True test labels (encoded).
        class_names: Ordered list of class names.
        model_name: Display name for logging.

    Returns:
        Dict containing all evaluation metrics.
    """
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1_w = f1_score(y_test, y_pred, average="weighted")
    f1_m = f1_score(y_test, y_pred, average="macro")
    prec_w = precision_score(y_test, y_pred, average="weighted")
    rec_w = recall_score(y_test, y_pred, average="weighted")

    display_names = [CLASS_DISPLAY_NAMES.get(c, c) for c in class_names]
    report = classification_report(y_test, y_pred, target_names=display_names)

    # ROC-AUC (one-vs-rest)
    roc_auc = None
    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)
        y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
        try:
            roc_auc = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="weighted")
        except ValueError:
            roc_auc = None

    logger.info(
        "%s test results  →  Acc=%.4f  F1_w=%.4f  F1_m=%.4f  ROC-AUC=%s",
        model_name, acc, f1_w, f1_m,
        f"{roc_auc:.4f}" if roc_auc is not None else "N/A",
    )
    logger.info("\n%s", report)

    return {
        "model_name": model_name,
        "accuracy": acc,
        "f1_weighted": f1_w,
        "f1_macro": f1_m,
        "precision_weighted": prec_w,
        "recall_weighted": rec_w,
        "roc_auc_weighted": roc_auc,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def evaluate_all_models(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Evaluate every model and return a comparison table.

    Args:
        models: Dict of model name → trained estimator.
        X_test: Test feature matrix.
        y_test: True test labels (encoded).
        class_names: Ordered class names.

    Returns:
        Tuple of (comparison DataFrame, dict of per-model eval results).
    """
    all_results: Dict[str, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []

    for name, model in models.items():
        res = evaluate_model(model, X_test, y_test, class_names, name)
        all_results[name] = res
        summary_rows.append({
            "Model": name,
            "Accuracy": round(res["accuracy"], 4),
            "F1 (Weighted)": round(res["f1_weighted"], 4),
            "F1 (Macro)": round(res["f1_macro"], 4),
            "Precision (Weighted)": round(res["precision_weighted"], 4),
            "Recall (Weighted)": round(res["recall_weighted"], 4),
            "ROC-AUC (Weighted)": round(res["roc_auc_weighted"], 4)
            if res["roc_auc_weighted"] is not None else "N/A",
        })

    comparison_df = pd.DataFrame(summary_rows)
    return comparison_df, all_results


# ------------------------------------------------------------------ #
#  Plotting helpers
# ------------------------------------------------------------------ #

def plot_confusion_matrices(
    all_results: Dict[str, Dict[str, Any]],
    class_names: List[str],
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Save a confusion-matrix heatmap for every evaluated model.

    Args:
        all_results: Dict of model name → evaluation result dict.
        class_names: Ordered class names.
        output_dir: Directory to save figures.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    display_names = [CLASS_DISPLAY_NAMES.get(c, c) for c in class_names]

    for name, res in all_results.items():
        cm = res["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=display_names, yticklabels=display_names, ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix – {name}")
        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        fig.savefig(output_dir / f"confusion_matrix_{name}.png", dpi=150)
        plt.close(fig)

    logger.info("Saved confusion matrix plots for %d models", len(all_results))


def plot_roc_curves(
    all_results: Dict[str, Dict[str, Any]],
    y_test: np.ndarray,
    class_names: List[str],
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot one-vs-rest ROC curves for each model in a single figure.

    Args:
        all_results: Dict of model name → evaluation result dict.
        y_test: True test labels (encoded).
        class_names: Ordered class names.
        output_dir: Directory to save figure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    display_names = [CLASS_DISPLAY_NAMES.get(c, c) for c in class_names]
    n_classes = len(class_names)
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    for name, res in all_results.items():
        y_proba = res.get("y_proba")
        if y_proba is None:
            continue

        fig, ax = plt.subplots(figsize=(9, 7))
        colors = sns.color_palette("tab10", n_classes)

        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=colors[i], lw=1.5,
                    label=f"{display_names[i]} (AUC={roc_auc_val:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves (One-vs-Rest) – {name}")
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        fig.savefig(output_dir / f"roc_curves_{name}.png", dpi=150)
        plt.close(fig)

    logger.info("Saved ROC curve plots")


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Bar chart comparing accuracy and F1 across all models.

    Args:
        comparison_df: DataFrame from ``evaluate_all_models``.
        output_dir: Directory to save figure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = ["Accuracy", "F1 (Weighted)", "F1 (Macro)"]
    plot_data = comparison_df[["Model"] + metrics].copy()
    for col in metrics:
        plot_data[col] = pd.to_numeric(plot_data[col], errors="coerce")

    melted = plot_data.melt(id_vars="Model", var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax, palette="viridis")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison")
    ax.set_ylabel("Score")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    plt.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(fig)
    logger.info("Saved model comparison bar chart")


def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    model_name: str = "Model",
    top_n: int = 20,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot feature importances for tree-based models.

    Args:
        model: Trained tree-based estimator.
        feature_names: Feature names matching the model's input.
        model_name: Display name.
        top_n: Number of top features to show.
        output_dir: Directory to save figure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        logger.info("Model %s has no feature_importances_ – skipping plot", model_name)
        return

    indices = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] for i in indices]
    top_values = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top_names)), top_values[::-1], color="steelblue")
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=8)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances – {model_name}")
    plt.tight_layout()
    fig.savefig(output_dir / f"feature_importance_{model_name}.png", dpi=150)
    plt.close(fig)
    logger.info("Saved feature importance plot for %s", model_name)


def plot_feature_correlation(
    X: np.ndarray,
    feature_names: List[str],
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Plot a correlation heatmap of the feature matrix.

    Args:
        X: Feature matrix.
        feature_names: Feature names.
        output_dir: Directory to save figure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(X, columns=feature_names)
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax,
                xticklabels=True, yticklabels=True,
                linewidths=0.3, fmt=".1f")
    ax.set_title("Feature Correlation Matrix")
    ax.tick_params(axis="both", labelsize=6)
    plt.tight_layout()
    fig.savefig(output_dir / "feature_correlation_heatmap.png", dpi=150)
    plt.close(fig)
    logger.info("Saved feature correlation heatmap")


# ------------------------------------------------------------------ #
#  Report saving
# ------------------------------------------------------------------ #

def save_reports(
    comparison_df: pd.DataFrame,
    cv_results_df: pd.DataFrame,
    all_results: Dict[str, Dict[str, Any]],
    output_dir: Path = REPORTS_DIR,
) -> None:
    """Persist evaluation reports to disk.

    Args:
        comparison_df: Test-set comparison table.
        cv_results_df: Cross-validation results table.
        all_results: Dict of per-model evaluation results.
        output_dir: Directory to save reports.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(output_dir / "model_comparison_test.csv", index=False)
    cv_results_df.to_csv(output_dir / "model_comparison_cv.csv", index=False)

    for name, res in all_results.items():
        report_path = output_dir / f"classification_report_{name}.txt"
        report_path.write_text(res["classification_report"], encoding="utf-8")

    logger.info("Saved all evaluation reports to %s", output_dir)
