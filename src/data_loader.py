"""
Data loading and Exploratory Data Analysis (EDA) for the Gonzalez 2017
road surface disruption dataset.

Each CSV file contains a single column ``acc_z`` representing vertical
acceleration sampled at 50 Hz from a MEMS accelerometer.  Labels are
derived from the parent directory name.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CLASS_DISPLAY_NAMES,
    FIGURES_DIR,
    REPORTS_DIR,
    SAMPLING_RATE,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Data loading
# ------------------------------------------------------------------ #

def load_single_csv(file_path: Path) -> np.ndarray:
    """Load a single CSV file and return the acceleration signal.

    Args:
        file_path: Path to the CSV file.

    Returns:
        1-D numpy array of vertical acceleration values.

    Raises:
        ValueError: If the CSV has no usable numeric column.
    """
    df = pd.read_csv(file_path)

    if "acc_z" in df.columns:
        signal = df["acc_z"].values.astype(np.float64)
    elif df.shape[1] == 1:
        signal = df.iloc[:, 0].values.astype(np.float64)
    else:
        raise ValueError(
            f"Cannot determine acceleration column in {file_path}. "
            f"Columns found: {list(df.columns)}"
        )

    if np.any(np.isnan(signal)):
        nan_count = int(np.sum(np.isnan(signal)))
        logger.warning("%s contains %d NaN values – forward-filling", file_path.name, nan_count)
        signal = pd.Series(signal).ffill().bfill().values

    return signal


def load_dataset(data_dir: Path) -> Tuple[List[np.ndarray], List[str]]:
    """Recursively load all CSV signals and infer labels from directory names.

    Args:
        data_dir: Root directory containing one sub-folder per class.

    Returns:
        Tuple of (list of signal arrays, list of string labels).
    """
    signals: List[np.ndarray] = []
    labels: List[str] = []

    class_dirs = sorted(
        [d for d in data_dir.iterdir() if d.is_dir()],
        key=lambda p: p.name,
    )

    if not class_dirs:
        raise FileNotFoundError(f"No class sub-directories found in {data_dir}")

    for class_dir in class_dirs:
        label = class_dir.name
        csv_files = sorted(class_dir.glob("*.csv"))
        logger.info("Loading %d files for class '%s'", len(csv_files), label)

        for csv_file in csv_files:
            try:
                signal = load_single_csv(csv_file)
                signals.append(signal)
                labels.append(label)
            except Exception:
                logger.exception("Failed to load %s", csv_file)

    logger.info(
        "Dataset loaded: %d signals across %d classes",
        len(signals),
        len(set(labels)),
    )
    return signals, labels


# ------------------------------------------------------------------ #
#  EDA report generation
# ------------------------------------------------------------------ #

def _plot_class_distribution(
    labels: List[str], output_dir: Path
) -> None:
    unique, counts = np.unique(labels, return_counts=True)
    display = [CLASS_DISPLAY_NAMES.get(u, u) for u in unique]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(display, counts, color=sns.color_palette("viridis", len(unique)))
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(count), ha="center", va="bottom", fontweight="bold")
    ax.set_xlabel("Road Surface Class")
    ax.set_ylabel("Number of Samples")
    ax.set_title("Class Distribution in Dataset")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close(fig)
    logger.info("Saved class distribution plot")


def _plot_signal_lengths(
    signals: List[np.ndarray],
    labels: List[str],
    output_dir: Path,
) -> None:
    lengths_by_class: Dict[str, List[int]] = {}
    for sig, lab in zip(signals, labels):
        lengths_by_class.setdefault(lab, []).append(len(sig))

    sorted_classes = sorted(lengths_by_class.keys())
    data = [lengths_by_class[c] for c in sorted_classes]
    display = [CLASS_DISPLAY_NAMES.get(c, c) for c in sorted_classes]

    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(data, labels=display, patch_artist=True)
    colors = sns.color_palette("viridis", len(sorted_classes))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_xlabel("Road Surface Class")
    ax.set_ylabel("Signal Length (samples)")
    ax.set_title("Signal Length Distribution by Class")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(output_dir / "signal_length_distribution.png", dpi=150)
    plt.close(fig)
    logger.info("Saved signal length distribution plot")


def _plot_sample_waveforms(
    signals: List[np.ndarray],
    labels: List[str],
    output_dir: Path,
    samples_per_class: int = 3,
) -> None:
    sorted_classes = sorted(set(labels))
    n_classes = len(sorted_classes)

    fig, axes = plt.subplots(
        n_classes, samples_per_class,
        figsize=(5 * samples_per_class, 3 * n_classes),
        squeeze=False,
    )

    for row, class_name in enumerate(sorted_classes):
        class_signals = [s for s, l in zip(signals, labels) if l == class_name]
        for col in range(min(samples_per_class, len(class_signals))):
            sig = class_signals[col]
            t = np.arange(len(sig)) / SAMPLING_RATE
            axes[row, col].plot(t, sig, linewidth=0.7, color="steelblue")
            axes[row, col].set_title(
                f"{CLASS_DISPLAY_NAMES.get(class_name, class_name)} #{col + 1}",
                fontsize=9,
            )
            axes[row, col].set_xlabel("Time (s)", fontsize=8)
            axes[row, col].set_ylabel("Acc (m/s²)", fontsize=8)
            axes[row, col].tick_params(labelsize=7)

    plt.suptitle("Sample Waveforms per Class", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(output_dir / "sample_waveforms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved sample waveforms plot")


def _generate_summary_statistics(
    signals: List[np.ndarray],
    labels: List[str],
    output_dir: Path,
) -> pd.DataFrame:
    rows = []
    for class_name in sorted(set(labels)):
        class_signals = [s for s, l in zip(signals, labels) if l == class_name]
        all_vals = np.concatenate(class_signals)
        lengths = [len(s) for s in class_signals]
        rows.append({
            "Class": CLASS_DISPLAY_NAMES.get(class_name, class_name),
            "Count": len(class_signals),
            "Mean": round(float(np.mean(all_vals)), 4),
            "Std": round(float(np.std(all_vals)), 4),
            "Min": round(float(np.min(all_vals)), 4),
            "Max": round(float(np.max(all_vals)), 4),
            "Avg Length": round(float(np.mean(lengths)), 1),
            "Min Length": min(lengths),
            "Max Length": max(lengths),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "eda_summary_statistics.csv", index=False)
    logger.info("EDA summary statistics:\n%s", df.to_string(index=False))
    return df


def generate_eda_report(
    signals: List[np.ndarray],
    labels: List[str],
    figures_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> pd.DataFrame:
    """Generate a comprehensive EDA report with plots and statistics.

    Args:
        signals: List of acceleration signal arrays.
        labels: Corresponding class labels.
        figures_dir: Directory to save plot images.
        reports_dir: Directory to save CSV reports.

    Returns:
        DataFrame containing summary statistics per class.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    missing_count = sum(1 for s in signals if np.any(np.isnan(s)))
    logger.info("Signals with NaN values: %d / %d", missing_count, len(signals))

    _plot_class_distribution(labels, figures_dir)
    _plot_signal_lengths(signals, labels, figures_dir)
    _plot_sample_waveforms(signals, labels, figures_dir)
    stats_df = _generate_summary_statistics(signals, labels, reports_dir)

    return stats_df
