# Pothole Detection and Severity Classification Using Machine Learning

**ML Module for:** *"Survey on Smart Pothole Detection and Severity Classification Using Machine Learning and MEMS-Based Sensor Networks"*

A production-ready machine learning pipeline that detects and classifies road surface anomalies from MEMS accelerometer signals, then maps predictions to an actionable 4-level severity scale. The system processes raw vertical-acceleration time series sampled at 50 Hz and achieves **94% test accuracy** with the best-performing model (XGBoost), backed by rigorous 10-fold stratified cross-validation.

---

## Table of Contents

1. [Dataset Description](#dataset-description)
2. [Project Architecture](#project-architecture)
3. [Installation & Setup](#installation--setup)
4. [Usage Instructions](#usage-instructions)
5. [Methodology](#methodology)
6. [Results Summary](#results-summary)
7. [Severity Classification](#severity-classification)
8. [Key Findings & Observations](#key-findings--observations)
9. [Future Improvements](#future-improvements)
10. [Citation](#citation)
11. [License](#license)

---

## Dataset Description

**Source:** Gonzalez et al. (2017) — *"Learning Roadway Surface Disruption Patterns Using the Bag of Words Representation"*

| Property           | Value                             |
|--------------------|-----------------------------------|
| Total samples      | 500 time series                   |
| Sampling rate      | 50 Hz                             |
| Sensor             | MEMS accelerometer (Z-axis)       |
| Signal column      | `acc_z` (vertical acceleration)   |
| Classes            | 5 (100 samples each, balanced)    |
| Signal lengths     | 59 – 378 samples (variable)       |

### Class Breakdown

| Class            | Samples | Avg Length | Acc Mean (m/s²) | Acc Std (m/s²) |
|------------------|---------|------------|------------------|----------------|
| Asphalt Bump     | 100     | 167.2      | 10.212           | 1.630          |
| Metal Bump       | 100     | 133.0      | 10.157           | 1.175          |
| Pothole          | 100     | 97.6       | 10.300           | 1.458          |
| Regular Road     | 100     | 285.3      | 10.180           | 0.697          |
| Worn-Out Road    | 100     | 215.3      | 10.154           | 1.233          |

Each CSV file contains a single column (`acc_z`) of float values representing vertical acceleration readings from a vehicle-mounted MEMS sensor traversing different road surface conditions.

---

## Project Architecture

```
Major_Project/
├── data/                          # Gonzalez 2017 dataset
│   ├── asphalt_bumps/             # 100 CSV files
│   ├── metal_bumps/               # 100 CSV files
│   ├── potholes/                  # 100 CSV files
│   ├── regular_road/              # 100 CSV files
│   └── worn_out_road/             # 100 CSV files
├── outputs/
│   ├── figures/                   # All generated plots (19 images)
│   │   ├── class_distribution.png
│   │   ├── sample_waveforms.png
│   │   ├── signal_length_distribution.png
│   │   ├── feature_correlation_heatmap.png
│   │   ├── model_comparison.png
│   │   ├── confusion_matrix_*.png       (per model)
│   │   ├── roc_curves_*.png             (per model)
│   │   ├── feature_importance_*.png     (tree-based models)
│   │   └── severity_cm_*.png            (severity models)
│   ├── models/                    # Saved model artefacts
│   │   └── best_model_bundle.joblib
│   └── reports/                   # Metrics CSVs and text reports
│       ├── eda_summary_statistics.csv
│       ├── model_comparison_cv.csv
│       ├── model_comparison_test.csv
│       ├── severity_comparison.csv
│       └── classification_report_*.txt  (per model)
├── src/
│   ├── __init__.py
│   ├── config.py                  # All hyperparameters & constants
│   ├── data_loader.py             # Data ingestion & EDA
│   ├── preprocessing.py           # Feature engineering & selection
│   ├── model_training.py          # Training, CV, tuning, evaluation
│   ├── severity.py                # Severity mapping & classification
│   └── inference.py               # Production inference pipeline
├── main.py                        # CLI orchestrator (entry point)
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## Installation & Setup

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Step-by-Step

```bash
# 1. Clone or navigate to the project directory
cd Major_Project

# 2. (Recommended) Create a virtual environment
python -m venv venv

# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify the dataset is in place
#    Ensure data/ contains 5 sub-folders with 100 CSVs each
```

### Dependencies

| Package       | Purpose                              |
|---------------|--------------------------------------|
| numpy         | Numerical computation                |
| pandas        | Data manipulation                    |
| scikit-learn  | ML models, preprocessing, metrics    |
| xgboost       | Gradient boosting classifier         |
| matplotlib    | Plotting and visualisation           |
| seaborn       | Statistical visualisation            |
| scipy         | Signal processing (FFT, Welch PSD)   |
| PyWavelets    | Discrete wavelet transform           |
| joblib        | Model serialisation                  |

---

## Usage Instructions

### Run the Full Pipeline

```bash
python main.py --data-dir ./data --output-dir ./outputs
```

This executes all 12 pipeline steps: data loading → EDA → feature engineering → feature selection → cross-validation → hyperparameter tuning → test evaluation → plotting → model saving → severity classification → inference demo.

### CLI Options

| Flag              | Default         | Description                                |
|-------------------|-----------------|--------------------------------------------|
| `--data-dir`      | `./data`        | Path to dataset root directory             |
| `--output-dir`    | `./outputs`     | Root directory for all outputs             |
| `--skip-eda`      | `False`         | Skip EDA report generation                 |
| `--model-only`    | `False`         | Skip EDA and feature plots                 |
| `--cv-folds`      | `10`            | Number of stratified CV folds              |
| `--test-size`     | `0.2`           | Fraction of data held out for testing      |
| `--feature-k`     | `25`            | Number of features to select               |
| `--verbose / -v`  | `False`         | Enable debug-level logging                 |

### Run Inference on a New CSV

```bash
python -m src.inference path/to/your/signal.csv
```

Output:
```
==================================================
  Predicted Class : Pothole
  Severity Level  : 3 – High Severity (Critical)
  Confidence      : 95.23%
  Class Probabilities:
    Pothole               0.9523
    Asphalt Bump          0.0210
    Metal Bump            0.0143
    Worn-Out Road         0.0089
    Regular Road          0.0035
==================================================
```

### Use in Python Code

```python
from src.inference import predict

result = predict("path/to/signal.csv")
print(result.predicted_class)     # "potholes"
print(result.severity_level)      # 3
print(result.severity_label)      # "High Severity (Critical)"
print(result.confidence)          # 0.9523
print(result.class_probabilities) # {...}
```

---

## Methodology

### 1. Data Ingestion & EDA

- All 500 CSV files loaded programmatically; labels inferred from parent directory names
- Verified: 0 missing values, balanced class distribution (100 per class)
- Generated: class distribution chart, signal length box plots, sample waveforms per class
- Key observation: signal lengths vary substantially (59–378 samples), with potholes being the shortest and regular road the longest

### 2. Feature Engineering (46 Features)

Three families of features extracted from each raw signal:

**Time-Domain (19 features):**
Mean, standard deviation, variance, skewness, kurtosis, RMS, vibration RMS, peak, peak-to-peak, crest factor, impulse factor, zero-crossing rate (mean-crossing), energy, 25th/50th/75th percentiles, IQR, mean absolute deviation, signal length

**Frequency-Domain (10 features):**
Dominant frequency (FFT), spectral energy, spectral entropy, mean frequency (spectral centroid), spectral bandwidth, 4 PSD band energies (0–5 Hz, 5–10 Hz, 10–15 Hz, 15–25 Hz), Welch total power

**Autocorrelation (5 features):**
Normalised autocorrelation at lags 1–5

**Wavelet-Domain (12 features):**
DWT decomposition (Daubechies-4 wavelet, 3 levels) → energy, standard deviation, and mean absolute value per coefficient level (4 levels × 3 statistics)

### 3. Feature Selection

- StandardScaler applied to training set (fitted on train, transformed on both splits)
- ANOVA F-test (SelectKBest) reduced 46 → 25 features
- Top discriminative features: `signal_length` (F=346.9), `wavelet_L0_energy` (F=301.6), `spectral_entropy` (F=283.5), `autocorr_lag_3` (F=128.9), `kurtosis` (F=103.9)

### 4. Model Training & Evaluation

Five classifiers trained with **10-fold stratified cross-validation** and **GridSearchCV hyperparameter tuning**:

1. **Random Forest** – ensemble of decision trees
2. **XGBoost** – gradient-boosted trees
3. **SVM (RBF kernel)** – support vector machine
4. **K-Nearest Neighbors** – distance-based classifier
5. **MLP Neural Network** – multi-layer perceptron

Evaluation protocol: 80/20 stratified train/test split → 10-fold CV on training set for model selection → GridSearchCV for tuning → final evaluation on held-out test set.

### 5. Severity Mapping

After 5-class classification, predictions are mapped to a 4-level severity scale and a dedicated severity classifier (RF + XGBoost) is trained on the collapsed labels.

---

## Results Summary

### Cross-Validation Results (10-Fold Stratified, Training Set)

| Model         | Accuracy        | F1 (Weighted)   | Precision (Weighted) | Recall (Weighted) |
|---------------|-----------------|-----------------|----------------------|-------------------|
| Random Forest | 87.00% ± 3.67%  | 0.8689 ± 0.0371 | 0.8812 ± 0.0357      | 0.8700 ± 0.0367  |
| XGBoost       | 87.50% ± 4.47%  | 0.8727 ± 0.0462 | 0.8841 ± 0.0400      | 0.8750 ± 0.0447  |
| **SVM (RBF)** | **89.25% ± 5.37%** | **0.8926 ± 0.0534** | **0.8992 ± 0.0530** | **0.8925 ± 0.0537** |
| KNN           | 85.75% ± 6.71%  | 0.8555 ± 0.0679 | 0.8660 ± 0.0663      | 0.8575 ± 0.0671  |
| MLP           | 85.50% ± 6.60%  | 0.8481 ± 0.0713 | 0.8682 ± 0.0592      | 0.8550 ± 0.0660  |

### Test-Set Results (After Hyperparameter Tuning)

| Model             | Accuracy | F1 (Weighted) | F1 (Macro) | Precision | Recall | ROC-AUC |
|-------------------|----------|---------------|------------|-----------|--------|---------|
| Random Forest     | 90.00%   | 0.8991        | 0.8991     | 0.9012    | 0.9000 | 0.9922  |
| **XGBoost**       | **94.00%** | **0.9400**  | **0.9400** | **0.9414** | **0.9400** | **0.9958** |
| SVM (RBF)         | 94.00%   | 0.9397        | 0.9397     | 0.9408    | 0.9400 | 0.9964  |
| KNN               | 92.00%   | 0.9195        | 0.9195     | 0.9202    | 0.9200 | 0.9935  |
| MLP               | 90.00%   | 0.8998        | 0.8998     | 0.9109    | 0.9000 | 0.9900  |

**Best model: XGBoost** (94% accuracy, 0.94 F1, 0.9958 ROC-AUC)

Best hyperparameters: `learning_rate=0.2, max_depth=3, n_estimators=200, subsample=0.8`

### Severity Classification Results (4-Level, Test Set)

| Model          | Test Accuracy | Test F1 (Weighted) | CV Accuracy       |
|----------------|---------------|---------------------|-------------------|
| RF Severity    | 93.00%        | 0.9300              | 88.75% ± 4.22%   |
| **XGB Severity** | **95.00%**  | **0.9500**          | 89.25% ± 4.75%   |

---

## Severity Classification

Road anomaly classes are mapped to a practical severity scale for infrastructure maintenance prioritisation:

| Original Class   | Severity Level | Severity Label            | Rationale                                    |
|------------------|---------------|---------------------------|----------------------------------------------|
| Regular Road     | 0             | No Issue (Safe)           | Normal driving surface, no maintenance needed |
| Worn-Out Road    | 1             | Low Severity              | Degraded surface, scheduled maintenance       |
| Asphalt Bump     | 2             | Medium Severity           | Surface disruption, moderate impact on safety |
| Metal Bump       | 2             | Medium Severity           | Surface disruption, moderate impact on safety |
| **Pothole**      | **3**         | **High Severity (Critical)** | **Significant hazard, immediate attention**   |

This mapping enables deployment in smart city infrastructure monitoring: severity level 3 events trigger immediate maintenance alerts, while levels 1–2 feed into scheduled maintenance planning.

---

## Key Findings & Observations

1. **Signal length is the most discriminative feature** (F=346.9): potholes produce the shortest acceleration bursts (~98 samples avg), while regular road segments are the longest (~285 samples). This reflects the transient nature of pothole events versus sustained road surfaces.

2. **Wavelet energy and spectral entropy rank in the top 3 features**, confirming that frequency-decomposition approaches capture vibration patterns that simple statistics miss.

3. **XGBoost and SVM tie at 94% test accuracy** but XGBoost achieves marginally higher F1 and better generalisation with lower CV variance, making it the preferred production model.

4. **Autocorrelation features (lag 3–5) are highly discriminative** (F=108–129), suggesting that the temporal correlation structure of vibration signals differs meaningfully across road conditions.

5. **The severity task achieves 95% accuracy**, confirming that the 4-level collapse is well-supported by the feature space — bumps and potholes occupy distinct regions.

6. **Regular Road and Asphalt Bump are easiest to classify** (100% recall in XGBoost), while **Pothole vs. Worn-Out Road** presents the most confusion, consistent with their overlapping vibration characteristics.

7. **All models achieve ROC-AUC > 0.99**, indicating excellent class separability in the feature space even where per-class accuracy varies.

---

## Future Improvements

- **Deep Learning on raw signals**: 1D-CNN or LSTM architectures that learn features directly from the time series, eliminating manual feature engineering
- **Real-time edge deployment**: Optimise the inference pipeline (model quantisation, ONNX export) for Raspberry Pi or STM32 microcontrollers attached to MEMS sensors
- **Larger datasets**: Collect additional samples across diverse road conditions, vehicles, and weather to improve generalisation
- **Sliding-window segmentation**: For continuous streaming data, implement a sliding-window approach with stride for real-time detection
- **Sensor fusion**: Combine Z-axis acceleration with X/Y axes, GPS coordinates, and gyroscope data for richer feature representations
- **Ensemble stacking**: Combine XGBoost + SVM predictions via a meta-learner for marginal accuracy gains
- **Explainability**: Integrate SHAP values for per-prediction feature attribution, useful for validating model decisions in safety-critical deployments
- **Continuous learning**: Implement an online learning pipeline that retrains on newly collected data from deployed sensor networks

---

## Citation

If you use this project or the underlying dataset, please cite:

```bibtex
@article{gonzalez2017,
    author    = {L. C. Gonz{\'a}lez and R. Moreno and H. J. Escalante
                 and F. Mart{\'i}nez and M. R. Carlos},
    journal   = {IEEE Transactions on Intelligent Transportation Systems},
    title     = {Learning Roadway Surface Disruption Patterns Using the
                 Bag of Words Representation},
    year      = {2017},
    volume    = {18},
    number    = {11},
    pages     = {2916--2928},
    doi       = {10.1109/TITS.2017.2662483},
    ISSN      = {1524-9050},
    month     = {Nov},
}
```

---

## License

This project is developed for academic and research purposes. The dataset is provided by Gonzalez et al. (2017) under the terms described in the original publication. Please refer to the IEEE publication for dataset usage terms.
