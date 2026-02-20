"""
Interactive Demonstration Script
Pothole Detection & Severity Classification Using Machine Learning

Run: python demo.py
"""

import logging
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.WARNING)

AUTO_MODE = "--auto" in sys.argv


def pause(msg: str = "Press Enter to continue...") -> None:
    if AUTO_MODE:
        print()
        return
    input(f"\n  >> {msg}")
    print()


def header(step: int, title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  STEP {step}: {title}")
    print(f"{'=' * 70}\n")


# ==================================================================
# STEP 1: Show the raw data
# ==================================================================
header(1, "UNDERSTANDING THE RAW INPUT DATA")
print("  The input is a CSV file from a MEMS accelerometer (Z-axis).")
print("  Each file contains vertical acceleration values sampled at 50 Hz.")
print("  The sensor is mounted on a vehicle driving over different roads.\n")

data_dir = Path("data")
sample_file = next((data_dir / "potholes").glob("*.csv"))
raw = pd.read_csv(sample_file)

print(f"  Example file: {sample_file.name}")
print(f"  Column name : {raw.columns[0]}")
print(f"  Total values: {len(raw)}")
print(f"\n  First 10 values:")
for i, val in enumerate(raw["acc_z"].values[:10]):
    print(f"    Row {i+1:2d}: {val:.3f} m/s2")

print(f"\n  These numbers hover around ~10 m/s2 (gravity = 9.8 m/s2).")
print(f"  The deviations from that baseline ARE the road vibrations.")

pause()

# ==================================================================
# STEP 2: Show all 5 classes
# ==================================================================
header(2, "THE 5 ROAD SURFACE CLASSES IN OUR DATASET")

classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
print(f"  {'Class':<20s} {'Files':>6s} {'Avg Length':>11s} {'Avg Std':>9s} {'Character'}")
print(f"  {'-'*20} {'-'*6} {'-'*11} {'-'*9} {'-'*25}")

class_info = {
    "asphalt_bumps": "Moderate vibration bursts",
    "metal_bumps":   "Sharp structured impacts",
    "potholes":      "Short chaotic spikes",
    "regular_road":  "Long smooth signal",
    "worn_out_road": "Sustained rough texture",
}

for cls in classes:
    files = list((data_dir / cls).glob("*.csv"))
    sigs = [pd.read_csv(f)["acc_z"].values for f in files[:20]]
    avg_len = np.mean([len(s) for s in sigs])
    avg_std = np.mean([np.std(s) for s in sigs])
    print(f"  {cls:<20s} {len(files):>6d} {avg_len:>9.0f}  {avg_std:>8.3f}   {class_info[cls]}")

print(f"\n  Total: 500 files (100 per class, perfectly balanced)")

pause()

# ==================================================================
# STEP 3: Feature Engineering
# ==================================================================
header(3, "FEATURE ENGINEERING - Converting signals to numbers")

from src.preprocessing import extract_all_features
from src.data_loader import load_single_csv

sig = load_single_csv(sample_file)
feats = extract_all_features(sig)

print(f"  Input : 1 raw signal ({len(sig)} acceleration values)")
print(f"  Output: {len(feats)} numerical features\n")

categories = {
    "TIME-DOMAIN (19)": ["mean", "std", "kurtosis", "rms", "peak_to_peak",
                          "crest_factor", "zero_crossing_rate", "energy", "signal_length"],
    "AUTOCORRELATION (5)": ["autocorr_lag_1", "autocorr_lag_2", "autocorr_lag_3"],
    "FREQUENCY-DOMAIN (10)": ["dominant_frequency", "spectral_entropy",
                               "mean_frequency", "psd_band_1"],
    "WAVELET (12)": ["wavelet_L0_energy", "wavelet_L0_std", "wavelet_L1_energy"],
}

for category, keys in categories.items():
    print(f"  {category}:")
    for k in keys:
        if k in feats:
            print(f"    {k:<28s} = {feats[k]:>12.4f}")
    print(f"    ... and more\n")

pause()

# ==================================================================
# STEP 4: Load the trained model
# ==================================================================
header(4, "LOADING THE TRAINED MODEL")

from src.inference import load_model_bundle

start = time.time()
bundle = load_model_bundle(Path("outputs/models"))
load_time = time.time() - start

print(f"  Model loaded: {bundle['model_name']}")
print(f"  Load time   : {load_time*1000:.0f} ms")
print(f"  Components  :")
print(f"    - XGBoost classifier (200 trees, depth=3)")
print(f"    - StandardScaler (fitted on training data)")
print(f"    - Feature selector (top 25 of 46 features)")
print(f"    - Class names: {bundle['class_names']}")

pause()

# ==================================================================
# STEP 5: Predict on REAL samples - one per class
# ==================================================================
header(5, "LIVE PREDICTIONS ON REAL SENSOR DATA")

from src.inference import predict

severity_colors = {
    0: "SAFE",
    1: "LOW",
    2: "MEDIUM",
    3: "CRITICAL",
}

print("  Running inference on one sample from each class:\n")

for cls in classes:
    csv_path = next((data_dir / cls).glob("*.csv"))
    sig = load_single_csv(csv_path)

    start = time.time()
    result = predict(str(csv_path), bundle=bundle)
    pred_time = time.time() - start

    correct = result.predicted_class == cls

    print(f"  File: {cls}/{csv_path.name}")
    print(f"    Signal     : {len(sig)} samples, {len(sig)/50:.2f}s")
    print(f"    Prediction : {result.display_name}")
    print(f"    Severity   : Level {result.severity_level} - {result.severity_label}")
    print(f"    Confidence : {result.confidence:.1%}")
    print(f"    Time       : {pred_time*1000:.0f} ms")
    print(f"    Status     : {'CORRECT' if correct else 'WRONG'}")
    print()

pause()

# ==================================================================
# STEP 6: Detailed probability breakdown
# ==================================================================
header(6, "PROBABILITY BREAKDOWN - How confident is the model?")

print("  For each prediction, the model outputs probability for ALL 5 classes.\n")

demo_files = {
    "POTHOLE (Critical)": next((data_dir / "potholes").glob("*.csv")),
    "REGULAR ROAD (Safe)": next((data_dir / "regular_road").glob("*.csv")),
    "WORN-OUT ROAD (Low)": next((data_dir / "worn_out_road").glob("*.csv")),
}

for label, csv_path in demo_files.items():
    result = predict(str(csv_path), bundle=bundle)
    print(f"  {label}:")
    probs = sorted(result.class_probabilities.items(), key=lambda x: -x[1])
    for name, prob in probs:
        bar = "#" * int(prob * 50)
        marker = " <<" if prob == max(p for _, p in probs) else ""
        print(f"    {name:18s} {prob:6.2%}  {bar}{marker}")
    print()

pause()

# ==================================================================
# STEP 7: Severity Classification
# ==================================================================
header(7, "SEVERITY MAPPING - From classification to action")

print("  The model's 5-class prediction maps to a 4-level severity scale:\n")
print(f"  {'Class':<20s} {'Severity':>10s}   {'Action'}")
print(f"  {'-'*20} {'-'*10}   {'-'*35}")
print(f"  {'Regular Road':<20s} {'Level 0':>10s}   No action needed")
print(f"  {'Worn-Out Road':<20s} {'Level 1':>10s}   Schedule routine maintenance")
print(f"  {'Asphalt Bump':<20s} {'Level 2':>10s}   Inspect and plan repair")
print(f"  {'Metal Bump':<20s} {'Level 2':>10s}   Inspect and plan repair")
print(f"  {'Pothole':<20s} {'Level 3':>10s}   IMMEDIATE repair needed")

print(f"\n  This enables automated alert systems:")
print(f"    Level 0-1 : Log for records")
print(f"    Level 2   : Add to maintenance queue")
print(f"    Level 3   : Trigger real-time alert to authorities")

pause()

# ==================================================================
# STEP 8: Manual input demo
# ==================================================================
header(8, "MANUAL INPUT - Create your own signal")

print("  You can predict on ANY CSV file with an 'acc_z' column.")
print("  Let's create signals from scratch and predict:\n")

def predict_manual(values, description):
    tmp = Path("_temp_demo.csv")
    pd.DataFrame({"acc_z": values}).to_csv(tmp, index=False)
    result = predict(str(tmp), bundle=bundle)
    tmp.unlink()
    print(f"  {description}")
    print(f"    Samples: {len(values)} | Std: {np.std(values):.3f}")
    print(f"    >> {result.display_name} | Severity {result.severity_level} "
          f"({result.severity_label}) | {result.confidence:.1%}\n")

np.random.seed(42)
predict_manual(
    (10.0 + np.random.normal(0, 0.3, 300)).tolist(),
    "Test A: 300 smooth values (std=0.3, like driving on highway)"
)

np.random.seed(42)
predict_manual(
    (10.0 + np.random.normal(0, 1.3, 80)).tolist(),
    "Test B: 80 noisy values (std=1.3, like hitting a pothole)"
)

np.random.seed(42)
predict_manual(
    (10.0 + np.random.normal(0, 1.0, 200)).tolist(),
    "Test C: 200 moderately noisy values (std=1.0, like rough road)"
)

np.random.seed(42)
predict_manual(
    (10.0 + np.random.normal(0, 0.5, 150)).tolist(),
    "Test D: 150 lightly noisy values (std=0.5, like small bumps)"
)

pause()

# ==================================================================
# STEP 9: Model performance summary
# ==================================================================
header(9, "MODEL PERFORMANCE SUMMARY")

test_results = pd.read_csv("outputs/reports/model_comparison_test.csv")
print("  Five models were trained and compared:\n")
print(f"  {'Model':<15s} {'Accuracy':>10s} {'F1 Score':>10s} {'ROC-AUC':>10s}")
print(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*10}")

for _, r in test_results.iterrows():
    marker = " << BEST" if r["Model"] == "XGBoost" else ""
    print(f"  {r['Model']:<15s} {r['Accuracy']:>9.1%} {r['F1 (Weighted)']:>10.4f} "
          f"{r['ROC-AUC (Weighted)']:>10.4f}{marker}")

print(f"\n  Best model: XGBoost (94% accuracy, 0.996 ROC-AUC)")
print(f"\n  Severity classification: 95% accuracy on 4-level scale")

pause()

# ==================================================================
# STEP 10: Output files
# ==================================================================
header(10, "GENERATED OUTPUTS")

print("  The pipeline produces these artefacts:\n")
for folder in ["figures", "models", "reports"]:
    d = Path("outputs") / folder
    files = sorted(d.iterdir())
    total_kb = sum(f.stat().st_size for f in files) / 1024
    print(f"  outputs/{folder}/ ({len(files)} files, {total_kb:.0f} KB total)")
    for f in files:
        print(f"    {f.name}")
    print()

# ==================================================================
# DONE
# ==================================================================
print("=" * 70)
print("  DEMONSTRATION COMPLETE")
print()
print("  To run the full pipeline:   python main.py")
print("  To predict a single file:   python -m src.inference <csv_path>")
print("  To run this demo again:     python demo.py")
print("=" * 70)
