# Predictive Maintenance with Machine Learning

Predicting whether an industrial machine is **close to failure** from sensor readings, using a Random Forest classifier tuned with grid search.

This notebook combines the theory of predictive maintenance (what it is, the role of sensors, data collection, feature engineering and FFT, ML approaches, industry use cases) with a hands-on modelling example.

## Problem

Unplanned downtime is expensive. Instead of fixing equipment after it breaks (reactive) or on a fixed schedule (preventive), predictive maintenance uses sensor data to estimate failure risk and schedule maintenance just in time.

## Data

A **synthetic dataset of 1,000 machine observations** generated with NumPy (fixed random seed, so results are reproducible). Features:

| Feature | Description |
|---|---|
| `vibration_rms` | RMS vibration level |
| `vibration_peak` | Peak vibration |
| `temperature` | Operating temperature |
| `current` | Motor current |
| `load` | Machine load |
| `failure` | Target: 0 = healthy, 1 = close to failure |

## Method

1. Exploratory analysis and correlation heatmap
2. Stratified train/test split (75% / 25%)
3. Feature scaling with `StandardScaler`
4. `RandomForestClassifier` tuned with `GridSearchCV` (5-fold CV) over `n_estimators ∈ {50, 100, 150}` and `max_depth ∈ {4, 6, 8, None}`
5. Evaluation with a classification report and confusion matrix

## Results

Best parameters: `max_depth=6`, `n_estimators=100` (CV accuracy ≈ 0.80)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Healthy (0) | 0.82 | 0.75 | 0.79 |
| Close to failure (1) | 0.77 | **0.84** | 0.80 |

**Test accuracy: 0.80** on 250 held-out samples. The high recall on the failure class matters most here: missing a machine that is about to fail is costlier than an extra inspection.

## Run it

Open `Predictive_Maintenance.ipynb` in Jupyter or Google Colab.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Tech stack

Python · NumPy · pandas · Matplotlib · Seaborn · scikit-learn
