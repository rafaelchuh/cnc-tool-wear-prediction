# CNC Tool Wear Detection — Predictive Maintenance

## Background

In CNC milling operations, tool wear is an invisible but costly problem. A worn cutting tool degrades surface finish, increases dimensional error, and can cause sudden tool breakage — leading to scrapped workpieces, unplanned downtime, and expensive spindle repairs. Traditional maintenance relies on fixed time intervals or operator experience, both of which are reactive and imprecise.

This project builds a **machine learning classifier** that automatically detects worn vs. unworn tools from CNC spindle and axis sensor signals, enabling condition-based maintenance before quality issues or breakage occur.

---

## My Domain Advantage

As a former CNC machine operator with 2 years of hands-on experience in Singapore, I bring direct knowledge of spindle load patterns, tool wear progression, and sensor signal interpretation — this informed feature selection decisions, particularly the focus on S1 spindle power and current signals which showed strongest discrimination between worn and unworn tools.

---

## Dataset

- **Source**: [Kaggle — CNC Mill Tool Wear](https://www.kaggle.com/datasets/shasun/tool-wear-detection-in-cnc-mill)
- **18 machining experiments** on a CNC milling machine
- **48 sensor channels** per experiment: X/Y/Z/S1 axes recording position, velocity, acceleration, current feedback, DC bus voltage, output current/voltage/power, and system inertia
- **Binary classification task**: `tool_condition` = `worn` (10 experiments) vs. `unworn` (8 experiments)
- **Label file**: `train.csv` — maps each experiment to its tool condition, material, feedrate, and clamp pressure

---

## Methodology

### 1. Exploratory Data Analysis (`notebooks/01_EDA.ipynb`)
- Loaded and merged all 18 experiment time-series into a single DataFrame
- Visualised signal differences between worn and unworn groups:
  - X1_ActualPosition over machining progress
  - S1_ActualVelocity box plots
  - Key sensor mean comparisons
  - Full Pearson correlation heatmap with target label
- **Finding**: Output power (`S1_OutputPower`) and current signals (`X1/Y1/Z1_OutputCurrent`) showed the highest correlation with tool condition

### 2. Feature Engineering (`notebooks/02_feature_engineering.ipynb`)
Converted each experiment's time-series into a single feature vector by computing **8 statistical descriptors** per sensor:

| Statistic | Description |
|-----------|-------------|
| `mean` | Signal average |
| `std` | Standard deviation |
| `max` / `min` | Extreme values |
| `rms` | Root Mean Square = √(mean(x²)) |
| `ptp` | Peak-to-peak = max − min |
| `kurtosis` | Distribution tail sharpness |
| `skewness` | Distribution asymmetry |

**9 sensors × 8 statistics = 72 features** per experiment → output: `data/processed/features.csv`

### 3. Baseline Models with Leave-One-Experiment-Out CV (`notebooks/03_baseline_model.ipynb`)
- **Validation strategy**: Leave-One-Experiment-Out (LOEO) — with only 18 samples, random splits would leak information; LOEO trains on 17 experiments and tests on 1, cycling through all 18
- **Three models trained and compared**
- **SHAP analysis** on the best model (Logistic Regression) to identify which sensor features drive predictions

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Logistic Regression** | **0.667** | **0.667** | **0.800** | **0.727** |
| XGBoost | 0.667 | 0.700 | 0.700 | 0.700 |
| Random Forest | 0.444 | 0.500 | 0.700 | 0.583 |

**Best model confusion matrix (Logistic Regression, LOEO 18-fold):**

```
               Pred unworn  Pred worn
True unworn        4            4      (FP = 4)
True worn          2            8      (FN = 2)
```

TP=8 · FN=2 · TN=4 · FP=4

---

## Key Findings

- **S1 spindle power and current features are most discriminative** — worn tools require more spindle energy due to increased cutting resistance, making `S1_OutputPower` and axis current signals the clearest signal of wear
- **Logistic Regression outperforms Random Forest on small samples** — with only 18 experiments and 72 features, LR + StandardScaler generalises better than ensemble methods prone to overfitting
- **Persistent hard cases**: experiments 11 (unworn) and 16 (worn) were misclassified by all three models, suggesting atypical signal behaviour worth investigating
- **Small dataset is the main bottleneck** — FFT frequency-domain features and additional experiments are the most impactful next step

---

## Project Structure

```
cnc-tool-wear-prediction/
├── data/
│   ├── raw/                    # 18 × experiment_XX.csv + train.csv
│   └── processed/
│       └── features.csv        # 18 × 72 statistical feature matrix
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb  # Statistical feature extraction
│   ├── 03_baseline_model.ipynb # LOEO CV + 3 models + SHAP
│   ├── feature_importance.png  # Random Forest Gini importance chart
│   └── shap_summary.png        # SHAP beeswarm plot (Logistic Regression)
├── models/
│   └── best_model.pkl          # Serialised best model + metadata
├── src/                        # (reserved for reusable utilities)
└── requirements.txt
```

---

## Installation & Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` includes: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `shap`, `jupyter`

### 2. Run notebooks in order

```bash
cd cnc-tool-wear-prediction
jupyter notebook
```

Open and run in sequence:
1. `notebooks/01_EDA.ipynb` — data exploration
2. `notebooks/02_feature_engineering.ipynb` — generates `data/processed/features.csv`
3. `notebooks/03_baseline_model.ipynb` — model training, evaluation, SHAP analysis

### 3. Use the saved model

```python
import pickle, pandas as pd

with open('models/best_model.pkl', 'rb') as f:
    payload = pickle.load(f)

model        = payload['model']           # sklearn Pipeline (Scaler + LR)
feature_cols = payload['feature_cols']    # list of 72 feature names

# features: a DataFrame row with the 72 statistical features
prediction = model.predict(features[feature_cols])
# 1 = worn, 0 = unworn
```
