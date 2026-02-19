"""
Severity classification module.

Maps the 5 road-anomaly classes to a 4-level severity scale and trains
a dedicated severity classifier, reporting its performance separately.

Severity Scale:
    0 – No Issue (Safe)      ← regular_road
    1 – Low Severity          ← worn_out_road
    2 – Medium Severity       ← asphalt_bumps, metal_bumps
    3 – High Severity (Crit.) ← potholes
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SEVERITY_LEVEL_NAMES,
    SEVERITY_MAP,
)

logger = logging.getLogger(__name__)


def map_labels_to_severity(
    labels_encoded: np.ndarray,
    class_names: List[str],
) -> np.ndarray:
    """Convert 5-class encoded labels to 4-level severity integers.

    Args:
        labels_encoded: Array of integer-encoded class labels.
        class_names: Ordered class names matching the encoding.

    Returns:
        Array of severity-level integers (0–3).
    """
    severity = np.zeros_like(labels_encoded)
    for idx, cname in enumerate(class_names):
        severity[labels_encoded == idx] = SEVERITY_MAP[cname]["level"]
    return severity


def get_severity_display_name(level: int) -> str:
    """Return a human-readable severity label for a numeric level.

    Args:
        level: Severity level (0–3).

    Returns:
        Human-readable string.
    """
    return SEVERITY_LEVEL_NAMES.get(level, f"Unknown ({level})")


def train_severity_models(
    X_train: np.ndarray,
    y_train_severity: np.ndarray,
    X_test: np.ndarray,
    y_test_severity: np.ndarray,
    cv_folds: int = CV_FOLDS,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Train and evaluate classifiers on the 4-level severity task.

    Args:
        X_train: Training feature matrix (scaled / selected).
        y_train_severity: Training severity labels (0–3).
        X_test: Test feature matrix.
        y_test_severity: Test severity labels.
        cv_folds: Number of CV folds.

    Returns:
        Tuple of (comparison DataFrame, best_models dict, eval results dict).
    """
    severity_names = [SEVERITY_LEVEL_NAMES[i] for i in sorted(SEVERITY_LEVEL_NAMES)]

    models = {
        "RF_Severity": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1,
        ),
        "XGB_Severity": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.1,
            use_label_encoder=False, eval_metric="mlogloss",
            random_state=RANDOM_SEED, verbosity=0,
        ),
    }

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    scoring = ["accuracy", "f1_weighted"]

    cv_rows: List[Dict[str, Any]] = []
    eval_results: Dict[str, Dict[str, Any]] = {}
    best_models: Dict[str, Any] = {}

    for name, estimator in models.items():
        logger.info("Severity CV: %s (%d-fold) …", name, cv_folds)
        cv_res = cross_validate(
            estimator, X_train, y_train_severity,
            cv=skf, scoring=scoring, n_jobs=-1,
        )
        cv_rows.append({
            "Model": name,
            "CV_Accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "CV_Accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
            "CV_F1w_mean": round(float(np.mean(cv_res["test_f1_weighted"])), 4),
            "CV_F1w_std": round(float(np.std(cv_res["test_f1_weighted"])), 4),
        })

        estimator.fit(X_train, y_train_severity)
        best_models[name] = estimator

        y_pred = estimator.predict(X_test)
        acc = accuracy_score(y_test_severity, y_pred)
        f1w = f1_score(y_test_severity, y_pred, average="weighted")
        cm = confusion_matrix(y_test_severity, y_pred)
        report = classification_report(
            y_test_severity, y_pred, target_names=severity_names,
        )

        eval_results[name] = {
            "accuracy": acc,
            "f1_weighted": f1w,
            "confusion_matrix": cm,
            "classification_report": report,
            "y_pred": y_pred,
        }
        logger.info("%s severity test  →  Acc=%.4f  F1_w=%.4f", name, acc, f1w)
        logger.info("\n%s", report)

    comparison_df = pd.DataFrame(cv_rows)
    return comparison_df, best_models, eval_results


def plot_severity_results(
    eval_results: Dict[str, Dict[str, Any]],
    output_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> None:
    """Save confusion matrices and reports for severity classifiers.

    Args:
        eval_results: Dict from ``train_severity_models``.
        output_dir: Figures directory.
        reports_dir: Reports directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    severity_names = [SEVERITY_LEVEL_NAMES[i] for i in sorted(SEVERITY_LEVEL_NAMES)]

    for name, res in eval_results.items():
        cm = res["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Oranges",
            xticklabels=severity_names, yticklabels=severity_names, ax=ax,
        )
        ax.set_xlabel("Predicted Severity")
        ax.set_ylabel("Actual Severity")
        ax.set_title(f"Severity Confusion Matrix – {name}")
        plt.xticks(rotation=25, ha="right", fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()
        fig.savefig(output_dir / f"severity_cm_{name}.png", dpi=150)
        plt.close(fig)

        report_path = reports_dir / f"severity_report_{name}.txt"
        report_path.write_text(res["classification_report"], encoding="utf-8")

    logger.info("Saved severity evaluation artefacts")
