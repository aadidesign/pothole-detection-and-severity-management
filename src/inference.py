"""
Production-ready inference pipeline.

Loads a persisted model artefact bundle (model, scaler, feature selector,
metadata) and exposes a ``predict`` function that accepts a raw CSV file
path and returns the predicted class, severity level, and confidence score.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from src.config import (
    CLASS_DISPLAY_NAMES,
    MODELS_DIR,
    SAMPLING_RATE,
    SEVERITY_MAP,
    SEVERITY_LEVEL_NAMES,
)
from src.data_loader import load_single_csv
from src.preprocessing import extract_all_features

logger = logging.getLogger(__name__)

ARTEFACT_FILENAME = "best_model_bundle.joblib"


@dataclass
class PredictionResult:
    """Container for a single inference result."""

    predicted_class: str
    display_name: str
    severity_level: int
    severity_label: str
    confidence: float
    class_probabilities: Dict[str, float]


def save_model_bundle(
    model: Any,
    scaler: Any,
    selector: Any,
    class_names: List[str],
    feature_names: List[str],
    selected_feature_names: List[str],
    model_name: str,
    output_dir: Path = MODELS_DIR,
) -> Path:
    """Persist the complete inference pipeline to a single file.

    Args:
        model: Trained classifier.
        scaler: Fitted ``StandardScaler``.
        selector: Fitted ``SelectKBest`` (or ``None``).
        class_names: Ordered class names matching label encoding.
        feature_names: All original feature names.
        selected_feature_names: Feature names after selection.
        model_name: Name of the model for metadata.
        output_dir: Directory to write the bundle.

    Returns:
        Path to the saved artefact file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "scaler": scaler,
        "selector": selector,
        "class_names": class_names,
        "feature_names": feature_names,
        "selected_feature_names": selected_feature_names,
        "model_name": model_name,
    }
    path = output_dir / ARTEFACT_FILENAME
    joblib.dump(bundle, path)
    logger.info("Model bundle saved to %s", path)
    return path


def load_model_bundle(
    model_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Load a previously saved model bundle.

    Args:
        model_dir: Directory containing the bundle file.

    Returns:
        Dictionary with keys ``model``, ``scaler``, ``selector``,
        ``class_names``, ``feature_names``, ``selected_feature_names``,
        and ``model_name``.

    Raises:
        FileNotFoundError: If the bundle file does not exist.
    """
    path = model_dir / ARTEFACT_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found at {path}")
    bundle = joblib.load(path)
    logger.info("Loaded model bundle: %s (%s)", bundle["model_name"], path)
    return bundle


def predict(
    csv_path: str | Path,
    bundle: Optional[Dict[str, Any]] = None,
    model_dir: Path = MODELS_DIR,
) -> PredictionResult:
    """Run inference on a single raw CSV accelerometer signal.

    Args:
        csv_path: Path to a CSV file with an ``acc_z`` column.
        bundle: Pre-loaded model bundle (avoids reloading from disk).
        model_dir: Directory containing the model bundle.

    Returns:
        ``PredictionResult`` with class, severity, and confidence.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If the signal is empty.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    if bundle is None:
        bundle = load_model_bundle(model_dir)

    model = bundle["model"]
    scaler = bundle["scaler"]
    selector = bundle["selector"]
    class_names: List[str] = bundle["class_names"]

    signal = load_single_csv(csv_path)
    if len(signal) == 0:
        raise ValueError(f"Empty signal in {csv_path}")

    features = extract_all_features(signal, SAMPLING_RATE)
    feature_names = bundle["feature_names"]
    X = np.array([[features[fn] for fn in feature_names]], dtype=np.float64)

    nan_mask = ~np.isfinite(X)
    if np.any(nan_mask):
        X[nan_mask] = 0.0

    X_scaled = scaler.transform(X)

    if selector is not None:
        X_selected = selector.transform(X_scaled)
    else:
        X_selected = X_scaled

    predicted_idx = int(model.predict(X_selected)[0])
    predicted_class = class_names[predicted_idx]
    display_name = CLASS_DISPLAY_NAMES.get(predicted_class, predicted_class)

    severity_info = SEVERITY_MAP.get(predicted_class, {"level": -1, "label": "Unknown"})
    severity_level = severity_info["level"]
    severity_label = severity_info["label"]

    confidence = 0.0
    class_probs: Dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_selected)[0]
        confidence = float(proba[predicted_idx])
        class_probs = {
            CLASS_DISPLAY_NAMES.get(cn, cn): round(float(p), 4)
            for cn, p in zip(class_names, proba)
        }
    elif hasattr(model, "decision_function"):
        confidence = 1.0

    return PredictionResult(
        predicted_class=predicted_class,
        display_name=display_name,
        severity_level=severity_level,
        severity_label=severity_label,
        confidence=round(confidence, 4),
        class_probabilities=class_probs,
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if len(sys.argv) < 2:
        print("Usage: python -m src.inference <path_to_csv>")
        sys.exit(1)

    result = predict(sys.argv[1])
    print(f"\n{'='*50}")
    print(f"  Predicted Class : {result.display_name}")
    print(f"  Severity Level  : {result.severity_level} – {result.severity_label}")
    print(f"  Confidence      : {result.confidence:.2%}")
    if result.class_probabilities:
        print("  Class Probabilities:")
        for cls, prob in sorted(result.class_probabilities.items(), key=lambda x: -x[1]):
            print(f"    {cls:20s}  {prob:.4f}")
    print(f"{'='*50}\n")
