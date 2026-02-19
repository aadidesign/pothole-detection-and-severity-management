"""
Feature engineering and selection for accelerometer time-series data.

Extracts a comprehensive set of time-domain, frequency-domain, and
wavelet-based features from each raw vertical-acceleration signal,
then applies statistical feature selection.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pywt
from scipy import stats as sp_stats
from scipy.fft import rfft, rfftfreq
from scipy.signal import welch
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.config import (
    AUTOCORR_MAX_LAG,
    FEATURE_SELECTION_K,
    SAMPLING_RATE,
    WAVELET_LEVEL,
    WAVELET_NAME,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Time-domain features
# ------------------------------------------------------------------ #

def extract_time_domain_features(signal: np.ndarray) -> Dict[str, float]:
    """Extract statistical and time-domain features from a signal.

    Args:
        signal: 1-D acceleration array (raw, including gravity offset).

    Returns:
        Dictionary of feature name → value pairs.
    """
    n = len(signal)
    centered = signal - np.mean(signal)

    mean_val = float(np.mean(signal))
    std_val = float(np.std(signal, ddof=1)) if n > 1 else 0.0
    variance = float(np.var(signal, ddof=1)) if n > 1 else 0.0
    skewness = float(sp_stats.skew(signal, bias=False)) if n > 2 else 0.0
    kurtosis = float(sp_stats.kurtosis(signal, bias=False)) if n > 3 else 0.0

    rms = float(np.sqrt(np.mean(signal ** 2)))
    rms_vibration = float(np.sqrt(np.mean(centered ** 2)))

    peak = float(np.max(np.abs(signal)))
    peak_to_peak = float(np.max(signal) - np.min(signal))

    mean_abs = float(np.mean(np.abs(centered)))
    crest_factor = peak / rms if rms > 1e-12 else 0.0
    impulse_factor = float(np.max(np.abs(centered))) / mean_abs if mean_abs > 1e-12 else 0.0

    # Mean-crossing rate (zero-crossing rate of de-meaned signal)
    sign_changes = np.diff(np.sign(centered))
    zcr = float(np.sum(sign_changes != 0)) / (n - 1) if n > 1 else 0.0

    energy = float(np.sum(centered ** 2))
    p25, p50, p75 = np.percentile(signal, [25, 50, 75]).tolist()
    iqr = p75 - p25

    mad = float(np.mean(np.abs(signal - mean_val)))
    signal_length = float(n)

    return {
        "mean": mean_val,
        "std": std_val,
        "variance": variance,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "rms": rms,
        "rms_vibration": rms_vibration,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
        "impulse_factor": impulse_factor,
        "zero_crossing_rate": zcr,
        "energy": energy,
        "percentile_25": p25,
        "percentile_50": p50,
        "percentile_75": p75,
        "iqr": iqr,
        "mean_abs_deviation": mad,
        "signal_length": signal_length,
    }


# ------------------------------------------------------------------ #
#  Autocorrelation features
# ------------------------------------------------------------------ #

def extract_autocorrelation_features(
    signal: np.ndarray, max_lag: int = AUTOCORR_MAX_LAG
) -> Dict[str, float]:
    """Compute normalised autocorrelation coefficients at lags 1…max_lag.

    Args:
        signal: 1-D acceleration array.
        max_lag: Maximum lag to compute.

    Returns:
        Dictionary with keys ``autocorr_lag_1`` … ``autocorr_lag_{max_lag}``.
    """
    centered = signal - np.mean(signal)
    n = len(centered)
    var = float(np.var(centered))
    features: Dict[str, float] = {}

    for lag in range(1, max_lag + 1):
        if var < 1e-12 or lag >= n:
            features[f"autocorr_lag_{lag}"] = 0.0
        else:
            ac = float(np.sum(centered[: n - lag] * centered[lag:])) / ((n - lag) * var)
            features[f"autocorr_lag_{lag}"] = ac

    return features


# ------------------------------------------------------------------ #
#  Frequency-domain features (FFT / PSD)
# ------------------------------------------------------------------ #

def extract_frequency_features(
    signal: np.ndarray, sampling_rate: float = SAMPLING_RATE
) -> Dict[str, float]:
    """Extract spectral features via FFT and Welch PSD.

    Args:
        signal: 1-D acceleration array.
        sampling_rate: Sampling frequency in Hz.

    Returns:
        Dictionary of spectral feature name → value pairs.
    """
    centered = signal - np.mean(signal)
    n = len(centered)

    fft_vals = rfft(centered)
    fft_mag = np.abs(fft_vals) / n
    freqs = rfftfreq(n, d=1.0 / sampling_rate)

    power = fft_mag ** 2

    # Dominant frequency (exclude DC)
    if len(freqs) > 1:
        dominant_idx = int(np.argmax(power[1:])) + 1
        dominant_freq = float(freqs[dominant_idx])
    else:
        dominant_freq = 0.0

    spectral_energy = float(np.sum(power))

    # Spectral entropy
    p_norm = power / (np.sum(power) + 1e-12)
    spectral_entropy = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)))

    # Spectral centroid (mean frequency)
    total_power = np.sum(power) + 1e-12
    mean_freq = float(np.sum(freqs * power) / total_power)

    # Spectral bandwidth
    spectral_bw = float(
        np.sqrt(np.sum(((freqs - mean_freq) ** 2) * power) / total_power)
    )

    # PSD band energies (0-5, 5-10, 10-15, 15-25 Hz)
    band_edges = [(0, 5), (5, 10), (10, 15), (15, 25)]
    psd_bands: Dict[str, float] = {}
    for i, (lo, hi) in enumerate(band_edges, start=1):
        mask = (freqs >= lo) & (freqs < hi)
        psd_bands[f"psd_band_{i}"] = float(np.sum(power[mask]))

    # Welch PSD - total power
    nperseg = min(n, 64)
    f_welch, pxx = welch(centered, fs=sampling_rate, nperseg=nperseg)
    welch_total_power = float(np.trapz(pxx, f_welch))

    return {
        "dominant_frequency": dominant_freq,
        "spectral_energy": spectral_energy,
        "spectral_entropy": spectral_entropy,
        "mean_frequency": mean_freq,
        "spectral_bandwidth": spectral_bw,
        **psd_bands,
        "welch_total_power": welch_total_power,
    }


# ------------------------------------------------------------------ #
#  Wavelet features
# ------------------------------------------------------------------ #

def extract_wavelet_features(
    signal: np.ndarray,
    wavelet: str = WAVELET_NAME,
    level: int = WAVELET_LEVEL,
) -> Dict[str, float]:
    """Extract discrete wavelet transform (DWT) features.

    Args:
        signal: 1-D acceleration array.
        wavelet: Wavelet family name (e.g. ``'db4'``).
        level: Decomposition level.

    Returns:
        Dictionary of wavelet coefficient statistics per level.
    """
    max_lvl = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
    actual_level = min(level, max_lvl)

    coeffs = pywt.wavedec(signal, wavelet, level=actual_level)

    features: Dict[str, float] = {}
    for i, coeff in enumerate(coeffs):
        prefix = f"wavelet_L{i}"
        features[f"{prefix}_energy"] = float(np.sum(coeff ** 2))
        features[f"{prefix}_std"] = float(np.std(coeff))
        features[f"{prefix}_mean_abs"] = float(np.mean(np.abs(coeff)))

    # Pad with zeros if signal was too short for requested level
    for i in range(len(coeffs), level + 1):
        prefix = f"wavelet_L{i}"
        features[f"{prefix}_energy"] = 0.0
        features[f"{prefix}_std"] = 0.0
        features[f"{prefix}_mean_abs"] = 0.0

    return features


# ------------------------------------------------------------------ #
#  Combined feature extraction
# ------------------------------------------------------------------ #

def extract_all_features(
    signal: np.ndarray, sampling_rate: float = SAMPLING_RATE
) -> Dict[str, float]:
    """Extract the full feature vector from a single signal.

    Args:
        signal: 1-D acceleration array.
        sampling_rate: Sampling frequency in Hz.

    Returns:
        Dictionary containing all extracted features.
    """
    features: Dict[str, float] = {}
    features.update(extract_time_domain_features(signal))
    features.update(extract_autocorrelation_features(signal))
    features.update(extract_frequency_features(signal, sampling_rate))
    features.update(extract_wavelet_features(signal))
    return features


def build_feature_matrix(
    signals: List[np.ndarray],
    labels: List[str],
    sampling_rate: float = SAMPLING_RATE,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build the feature matrix from raw signals.

    Args:
        signals: List of 1-D acceleration arrays.
        labels: Corresponding string class labels.
        sampling_rate: Sampling frequency in Hz.

    Returns:
        Tuple of (feature matrix X, encoded labels y, feature names).
    """
    logger.info("Extracting features from %d signals …", len(signals))

    feature_dicts = [extract_all_features(sig, sampling_rate) for sig in signals]
    feature_names = list(feature_dicts[0].keys())

    X = np.array([[fd[fn] for fn in feature_names] for fd in feature_dicts], dtype=np.float64)

    le = LabelEncoder()
    y = le.fit_transform(labels)

    # Replace any remaining NaN / Inf with 0
    nan_mask = ~np.isfinite(X)
    if np.any(nan_mask):
        logger.warning("Replacing %d non-finite feature values with 0", int(np.sum(nan_mask)))
        X[nan_mask] = 0.0

    logger.info("Feature matrix shape: %s  |  Classes: %s", X.shape, list(le.classes_))
    return X, y, feature_names


# ------------------------------------------------------------------ #
#  Scaling and feature selection
# ------------------------------------------------------------------ #

def scale_features(
    X_train: np.ndarray,
    X_test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], StandardScaler]:
    """Fit a StandardScaler on training data and transform both splits.

    Args:
        X_train: Training feature matrix.
        X_test: Optional test feature matrix.

    Returns:
        Tuple of (scaled X_train, scaled X_test or None, fitted scaler).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test) if X_test is not None else None
    logger.info("Features scaled with StandardScaler (mean=0, std=1)")
    return X_train_scaled, X_test_scaled, scaler


def select_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    X_test: Optional[np.ndarray] = None,
    k: int = FEATURE_SELECTION_K,
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str], SelectKBest]:
    """Select top-k features using ANOVA F-test.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels (encoded).
        feature_names: List of original feature names.
        X_test: Optional test feature matrix.
        k: Number of features to retain.

    Returns:
        Tuple of (selected X_train, selected X_test, selected feature names,
        fitted selector).
    """
    k = min(k, X_train.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test) if X_test is not None else None

    mask = selector.get_support()
    selected_names = [fn for fn, m in zip(feature_names, mask) if m]
    scores = selector.scores_

    logger.info(
        "Feature selection: %d → %d features retained (ANOVA F-test)",
        X_train.shape[1],
        X_train_sel.shape[1],
    )

    # Log top features
    ranked = sorted(
        zip(feature_names, scores), key=lambda x: x[1], reverse=True
    )
    for name, score in ranked[:10]:
        logger.info("  %-25s  F=%.2f", name, score)

    return X_train_sel, X_test_sel, selected_names, selector
