"""
Central configuration for the Pothole Detection ML pipeline.

All hyperparameters, paths, and constants are defined here to ensure
reproducibility and eliminate magic numbers throughout the codebase.
"""

from pathlib import Path
from typing import Any, Dict, List

RANDOM_SEED: int = 42
SAMPLING_RATE: float = 50.0
CV_FOLDS: int = 10
TEST_SIZE: float = 0.2

# ---------------------------------------------------------------------------
# Paths (all relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUT_DIR / "figures"
MODELS_DIR: Path = OUTPUT_DIR / "models"
REPORTS_DIR: Path = OUTPUT_DIR / "reports"

# ---------------------------------------------------------------------------
# Class definitions
# ---------------------------------------------------------------------------
CLASS_NAMES: List[str] = [
    "asphalt_bumps",
    "metal_bumps",
    "potholes",
    "regular_road",
    "worn_out_road",
]

CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "asphalt_bumps": "Asphalt Bump",
    "metal_bumps": "Metal Bump",
    "potholes": "Pothole",
    "regular_road": "Regular Road",
    "worn_out_road": "Worn-Out Road",
}

# ---------------------------------------------------------------------------
# Severity mapping (5-class → 4-level severity scale)
# ---------------------------------------------------------------------------
SEVERITY_MAP: Dict[str, Dict[str, Any]] = {
    "regular_road":   {"level": 0, "label": "No Issue (Safe)"},
    "worn_out_road":  {"level": 1, "label": "Low Severity"},
    "asphalt_bumps":  {"level": 2, "label": "Medium Severity"},
    "metal_bumps":    {"level": 2, "label": "Medium Severity"},
    "potholes":       {"level": 3, "label": "High Severity (Critical)"},
}

SEVERITY_LEVEL_NAMES: Dict[int, str] = {
    0: "No Issue (Safe)",
    1: "Low Severity",
    2: "Medium Severity",
    3: "High Severity (Critical)",
}

# ---------------------------------------------------------------------------
# Feature engineering parameters
# ---------------------------------------------------------------------------
WAVELET_NAME: str = "db4"
WAVELET_LEVEL: int = 3
AUTOCORR_MAX_LAG: int = 5
FEATURE_SELECTION_K: int = 25

# ---------------------------------------------------------------------------
# Hyperparameter grids for GridSearchCV
# ---------------------------------------------------------------------------
MODEL_HYPERPARAMS: Dict[str, Dict[str, List]] = {
    "RandomForest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    },
    "XGBoost": {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1, 0.2],
        "subsample": [0.8, 1.0],
    },
    "SVM": {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.1],
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    },
    "MLP": {
        "hidden_layer_sizes": [(100,), (100, 50), (128, 64, 32)],
        "alpha": [0.0001, 0.001, 0.01],
        "learning_rate": ["adaptive"],
        "max_iter": [1000],
    },
}
