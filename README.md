# 🏃 Human Activity Detection using Wearable Sensor Data

A multi-class classification model that predicts which physical activity a person is performing (out of 13 activities) from a single reading of wearable accelerometer and gyroscope sensors.

## Problem Statement

Given one row of sensor data (a single time-point reading from sensors placed on the **ankle** and **wrist**), predict which of **13 activities** the subject was performing — e.g. standing, walking, jogging, running, climbing stairs, cycling, etc.

This is a **multi-class classification** problem on the [MHEALTH (Mobile Health) Dataset](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) — accelerometer and gyroscope readings collected from 10 subjects across 12 physical activities plus a resting state.

## Approach

| Step | What was done |
|---|---|
| **1. Data Understanding** | Loaded ~1M+ sensor readings, checked for missing values/duplicates, mapped activity codes to readable labels |
| **2. Data Visualization** | Class distribution bar chart, raw signal line plots per activity, sensor axis correlation heatmap, boxplots comparing activity intensity |
| **3. Data Preparation** | Downsampled the dominant "resting" class to fix severe class imbalance, capped sensor outliers at the 1st/99th percentile, engineered **orientation-independent magnitude features** (`√(x² + y² + z²)`) for both accelerometer and gyroscope on each sensor, stratified train-test split, feature scaling for distance-based models |
| **4. Model Building** | Compared 4 classifiers representing different approaches: Logistic Regression (linear baseline), KNN (non-parametric), Decision Tree (non-linear splits), Random Forest (ensemble) |
| **5. Evaluation** | Precision/recall/F1 per class, confusion matrix, feature importance analysis |

## Key Results

**Best model: Random Forest — 95% overall accuracy** on a held-out, stratified test set (13,000 samples across 13 balanced classes).

| Metric | Score |
|---|---|
| Accuracy | **0.95** |
| Macro Avg F1 | **0.95** |
| Weighted Avg F1 | **0.95** |

Per-class performance ranged from **0.74 F1** (resting state — a harder class since it overlaps with other low-motion activities) up to **0.99 F1** (lying down, sitting — very distinct signal signatures).

### Why Random Forest won

The problem involves non-linear relationships and interactions between ankle and wrist sensor readings — an ensemble of trees handles this naturally, is robust to the noisy nature of sensor data, and doesn't require the strict feature scaling that linear/distance-based models need.

### Most confused activity pairs

**Jogging vs. Running** — the model's main source of error, which makes intuitive sense since both involve genuinely similar body movement patterns. This highlights a known limitation of using single time-point readings instead of a sliding window over the signal.

## Key Engineering Decision: Magnitude Features

Raw x/y/z sensor axes depend on how the device happens to be oriented on the body. Adding **magnitude features** (`ankle_acc_mag`, `wrist_acc_mag`, etc.) gives the model an orientation-independent signal — and these engineered features ranked among the most important in the final model, directly improving class separability for high-motion activities.

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn`

## Repository Structure

```
├── mhealth_raw_data.csv                # Dataset (MHEALTH)
├── Human_Activity_Detection.ipynb      # Full analysis notebook
└── README.md
```

## How to Run

```bash
git clone <repo-url>
cd human-activity-detection
pip install -r requirements.txt
jupyter notebook Human_Activity_Detection.ipynb
```

**Requirements:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`

---

*Part of my machine learning project portfolio — built to demonstrate the full classification workflow: handling class imbalance, domain-informed feature engineering, comparing multiple model families, and interpreting confusion patterns rather than just reporting a single accuracy number.*
