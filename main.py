"""
Main pipeline orchestrator for the Pothole Detection & Severity
Classification ML module.

Runs the full pipeline end-to-end:
    Load data → EDA → Feature engineering → Feature selection →
    Cross-validation → Hyperparameter tuning → Test evaluation →
    Severity classification → Save best model

Usage:
    python main.py --data-dir ./data --output-dir ./outputs
    python main.py --skip-eda --model-only
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import (
    CLASS_NAMES,
    CV_FOLDS,
    DATA_DIR,
    FEATURE_SELECTION_K,
    FIGURES_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_SIZE,
)
from src.data_loader import generate_eda_report, load_dataset
from src.inference import save_model_bundle, predict
from src.model_training import (
    cross_validate_models,
    evaluate_all_models,
    plot_confusion_matrices,
    plot_feature_correlation,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curves,
    save_reports,
    tune_hyperparameters,
)
from src.preprocessing import (
    build_feature_matrix,
    scale_features,
    select_features,
)
from src.severity import (
    map_labels_to_severity,
    plot_severity_results,
    train_severity_models,
)

# Suppress non-critical warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

logger = logging.getLogger("pothole_ml")


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Pothole Detection & Severity Classification ML Pipeline",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR,
        help="Root directory containing class sub-folders of CSVs",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help="Root output directory for figures, models, and reports",
    )
    parser.add_argument(
        "--skip-eda", action="store_true",
        help="Skip EDA report generation",
    )
    parser.add_argument(
        "--model-only", action="store_true",
        help="Skip EDA and feature plots; train + evaluate only",
    )
    parser.add_argument(
        "--cv-folds", type=int, default=CV_FOLDS,
        help="Number of stratified CV folds",
    )
    parser.add_argument(
        "--test-size", type=float, default=TEST_SIZE,
        help="Fraction of data for test set",
    )
    parser.add_argument(
        "--feature-k", type=int, default=FEATURE_SELECTION_K,
        help="Number of features to select (SelectKBest)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable debug-level logging",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the complete ML pipeline."""
    args = parse_args()
    _setup_logging(args.verbose)

    np.random.seed(RANDOM_SEED)

    data_dir: Path = args.data_dir
    figures_dir: Path = args.output_dir / "figures"
    models_dir: Path = args.output_dir / "models"
    reports_dir: Path = args.output_dir / "reports"

    for d in (figures_dir, models_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- #
    # 1. Data loading
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 1: Loading dataset from %s", data_dir)
    logger.info("=" * 60)

    signals, labels = load_dataset(data_dir)
    if not signals:
        logger.error("No signals loaded. Check --data-dir path.")
        sys.exit(1)

    class_names = sorted(set(labels))
    logger.info("Classes detected: %s", class_names)

    # ---------------------------------------------------------------- #
    # 2. EDA
    # ---------------------------------------------------------------- #
    if not args.skip_eda and not args.model_only:
        logger.info("=" * 60)
        logger.info("STEP 2: Exploratory Data Analysis")
        logger.info("=" * 60)
        generate_eda_report(signals, labels, figures_dir, reports_dir)
    else:
        logger.info("Skipping EDA (--skip-eda / --model-only)")

    # ---------------------------------------------------------------- #
    # 3. Feature engineering
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 3: Feature Engineering")
    logger.info("=" * 60)

    X, y, feature_names = build_feature_matrix(signals, labels)
    logger.info("Feature matrix: %s   Labels: %s", X.shape, np.unique(y, return_counts=True))

    # ---------------------------------------------------------------- #
    # 4. Train / test split
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 4: Stratified Train/Test Split (test_size=%.2f)", args.test_size)
    logger.info("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size,
        stratify=y, random_state=RANDOM_SEED,
    )
    logger.info("Train: %s   Test: %s", X_train.shape, X_test.shape)

    # ---------------------------------------------------------------- #
    # 5. Scaling
    # ---------------------------------------------------------------- #
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # ---------------------------------------------------------------- #
    # 6. Feature selection
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 5: Feature Selection (k=%d)", args.feature_k)
    logger.info("=" * 60)

    X_train_sel, X_test_sel, selected_names, selector = select_features(
        X_train_sc, y_train, feature_names, X_test_sc, k=args.feature_k,
    )

    if not args.model_only:
        plot_feature_correlation(X_train_sel, selected_names, figures_dir)

    # ---------------------------------------------------------------- #
    # 7. Cross-validation
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 6: Cross-Validation (%d-fold)", args.cv_folds)
    logger.info("=" * 60)

    cv_results_df = cross_validate_models(
        X_train_sel, y_train, cv_folds=args.cv_folds,
    )
    logger.info("CV Results:\n%s", cv_results_df.to_string(index=False))

    # ---------------------------------------------------------------- #
    # 8. Hyperparameter tuning
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 7: Hyperparameter Tuning (GridSearchCV)")
    logger.info("=" * 60)

    tuned_models = tune_hyperparameters(
        X_train_sel, y_train, cv_folds=args.cv_folds,
    )

    # ---------------------------------------------------------------- #
    # 9. Test-set evaluation
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 8: Test-Set Evaluation")
    logger.info("=" * 60)

    comparison_df, all_results = evaluate_all_models(
        tuned_models, X_test_sel, y_test, class_names,
    )
    logger.info("Test Comparison:\n%s", comparison_df.to_string(index=False))

    # ---------------------------------------------------------------- #
    # 10. Plots
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 9: Generating Evaluation Plots")
    logger.info("=" * 60)

    plot_confusion_matrices(all_results, class_names, figures_dir)
    plot_roc_curves(all_results, y_test, class_names, figures_dir)
    plot_model_comparison(comparison_df, figures_dir)

    for name, model in tuned_models.items():
        plot_feature_importance(model, selected_names, name, output_dir=figures_dir)

    save_reports(comparison_df, cv_results_df, all_results, reports_dir)

    # ---------------------------------------------------------------- #
    # 11. Select and save best model
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 10: Saving Best Model")
    logger.info("=" * 60)

    best_model_name = comparison_df.sort_values("F1 (Weighted)", ascending=False).iloc[0]["Model"]
    best_model = tuned_models[best_model_name]
    logger.info("Best model: %s", best_model_name)

    save_model_bundle(
        model=best_model,
        scaler=scaler,
        selector=selector,
        class_names=class_names,
        feature_names=feature_names,
        selected_feature_names=selected_names,
        model_name=best_model_name,
        output_dir=models_dir,
    )

    # ---------------------------------------------------------------- #
    # 12. Severity classification
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 11: Severity Classification (4-level)")
    logger.info("=" * 60)

    y_train_sev = map_labels_to_severity(y_train, class_names)
    y_test_sev = map_labels_to_severity(y_test, class_names)

    sev_comparison, sev_models, sev_results = train_severity_models(
        X_train_sel, y_train_sev, X_test_sel, y_test_sev,
        cv_folds=args.cv_folds,
    )
    logger.info("Severity CV:\n%s", sev_comparison.to_string(index=False))

    sev_comparison.to_csv(reports_dir / "severity_comparison.csv", index=False)
    plot_severity_results(sev_results, figures_dir, reports_dir)

    # ---------------------------------------------------------------- #
    # 13. Quick inference demo
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("STEP 12: Inference Demo")
    logger.info("=" * 60)

    sample_csv = next(data_dir.rglob("*.csv"), None)
    if sample_csv:
        result = predict(sample_csv, model_dir=models_dir)
        logger.info(
            "Demo prediction on %s  →  Class=%s  Severity=%d (%s)  Confidence=%.2f%%",
            sample_csv.name,
            result.display_name,
            result.severity_level,
            result.severity_label,
            result.confidence * 100,
        )

    # ---------------------------------------------------------------- #
    # Done
    # ---------------------------------------------------------------- #
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("  Figures  → %s", figures_dir)
    logger.info("  Models   → %s", models_dir)
    logger.info("  Reports  → %s", reports_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
