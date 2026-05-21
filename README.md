# S&P 500 Intraday Direction Prediction

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A machine learning system that predicts whether an S&P 500 stock will close **above or below its opening price** on a given trading day — using only information available at market open.

---

## Problem Statement

Given a stock's historical market data and today's opening price (available before trading begins), can we predict whether the stock will end the day **above its open**? This binary classification problem has a strict real-world constraint: **no future data can be used** to make a prediction.

The target variable is:

```
Movement = 1  if Close > Open  ("Up")
Movement = 0  if Close ≤ Open  ("Down")
```

---

## Dataset

**S&P 500 Stocks — 5-Year Historical OHLCV Data**  
Source: [Kaggle — camnugent/sandp500](https://www.kaggle.com/datasets/camnugent/sandp500)

| Column | Description          |
|--------|----------------------|
| Date   | Trading date         |
| Open   | Opening price        |
| High   | Intraday high        |
| Low    | Intraday low         |
| Close  | Closing price        |
| Volume | Shares traded        |
| Name   | Stock ticker symbol  |

- **~600,000** daily trading records
- **~500** S&P 500 constituent stocks
- **5-year** window (2013–2018)

---

## Technical Highlights

### Leak-Free Feature Engineering

All features are derived from data **available at market open** on the prediction day. Using today's `Close`, `High`, or `Low` as features would constitute data leakage and produce artificially inflated accuracy.

| Feature | Description |
|---------|-------------|
| `open_gap` | Overnight gap: `(Open − prev_Close) / prev_Close` |
| `prev_return` | Previous day's return |
| `prev_close / high / low / volume` | Previous-day OHLCV |
| `ma_5 / ma_10 / ma_20` | Moving averages (lagged 1 day) |
| `close_ma5_ratio` | `prev_Close / MA5` — short-term momentum |
| `close_ma20_ratio` | `prev_Close / MA20` — trend position |
| `rsi_14` | 14-day Relative Strength Index (lagged) |
| `volatility_5` | 5-day historical volatility |
| `bb_position` | Bollinger Band %B position |
| `Name` | Stock ticker (one-hot encoded) |

### Models Compared

| Model | Notes |
|-------|-------|
| Logistic Regression | Regularized baseline, fast and interpretable |
| Random Forest | Ensemble of decision trees, handles non-linearity |
| **XGBoost** | **Gradient boosting — typically best performer** |
| SVM (Linear) | Strong baseline for high-dimensional tabular data |

Model selection is automated: 3-fold `TimeSeriesSplit` cross-validation on F1 score selects the best model, which is then evaluated on a held-out test set (the most recent 20% of data by date).

### Model Explainability

Three complementary explanation methods are implemented:

| Method | Type | What it shows |
|--------|------|---------------|
| **SHAP** (TreeExplainer / KernelExplainer) | Global + Local | Which features push a prediction up or down |
| **LIME** | Local | Instance-level explanation in the feature space |
| **Permutation Importance** | Global | Model-agnostic importance via random feature shuffling |

---

## Project Structure

```
S-P_500_stock_Prediction_ML/
├── data/
│   └── all_stocks_5yr.csv        # Dataset (download separately)
├── outputs/                       # Auto-generated plots and saved model
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── shap_summary.png
│   ├── shap_force_plot.png
│   ├── permutation_importance.png
│   ├── explainability_report.md
│   └── best_model.joblib
├── utils.py                       # Shared data loading & feature engineering
├── eda_stock_data.py              # Exploratory data analysis
├── train_stock_model.py           # Model training, comparison, and evaluation
├── explain_stock_model.py         # SHAP / LIME / Permutation importance
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/ELBAHTaha/S-P_500_stock_Prediction_ML.git
cd S-P_500_stock_Prediction_ML

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset from Kaggle
#    https://www.kaggle.com/datasets/camnugent/sandp500
#    Place the file at:  data/all_stocks_5yr.csv
```

---

## Usage

Run the three scripts in order:

```bash
# Step 1 — Explore the raw data and engineered features
python eda_stock_data.py

# Step 2 — Train and compare models, evaluate the best on the test set
python train_stock_model.py

# Step 3 — Explain the best model's predictions (requires Step 2 output)
python explain_stock_model.py
```

All plots are saved to `outputs/`. No interactive windows are opened.

---

## Results

> Run `train_stock_model.py` to reproduce exact numbers.

| Model | CV F1 (mean ± std) |
|-------|--------------------|
| Logistic Regression | ~0.57 ± 0.01 |
| Random Forest | ~0.62 ± 0.01 |
| **XGBoost** | **~0.63 ± 0.01** |
| SVM (Linear) | ~0.57 ± 0.01 |

> Stock market prediction is inherently noisy. An F1 of ~0.63 with no data leakage reflects the genuine difficulty of the problem — not a model limitation.

---

## Key Findings

1. **Overnight gap** (`open_gap`) is the single strongest predictor — stocks that gap up pre-market tend to continue upward intraday.
2. **RSI and MA ratios** are consistently in the top 5 features across SHAP and permutation importance, confirming momentum-driven short-term price behavior.
3. **Class balance is near 50/50** (~54% Up, ~46% Down), making F1 a reliable evaluation metric and ruling out a trivial majority-class baseline.
4. **Tree-based models** (Random Forest, XGBoost) outperform linear models, suggesting non-linear interactions between technical indicators matter.

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Data | pandas, NumPy |
| ML | scikit-learn, XGBoost |
| Explainability | SHAP, LIME |
| Visualization | Matplotlib, Seaborn |
| Persistence | joblib |

---

## License

MIT
