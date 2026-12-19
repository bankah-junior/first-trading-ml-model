# First Trading ML Model

A beginner-to-intermediate machine learning project that trains classifiers to predict short-term price direction on XAUUSD (Gold) M5 data exported from MetaTrader 5. The goal is to build a clean, well-understood baseline before introducing more complex architectures.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Feature Engineering](#feature-engineering)
- [Target Variable](#target-variable)
- [Models](#models)
- [Results](#results)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Preparing the Data](#preparing-the-data)
  - [Running the Scripts](#running-the-scripts)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Project Overview

Predicting financial price movements is one of the hardest problems in machine learning — the signal-to-noise ratio is extremely low, and any apparent edge must be validated carefully to avoid overfitting or look-ahead bias.

This project does not claim to produce a profitable trading system. Instead, it focuses on the **engineering discipline** required to approach the problem correctly:

- Sourcing and cleaning real market data from MetaTrader 5
- Engineering meaningful technical features from raw OHLC bars
- Defining a clear, forward-looking prediction target with no data leakage
- Training and comparing multiple classification algorithms in a time-aware split
- Evaluating models with metrics suited to imbalanced, multi-class problems

The instrument is **XAUUSD (Gold/USD)** at a **5-minute (M5)** timeframe — a liquid, widely-traded market with enough intraday structure to make short-horizon features meaningful.

---

## Repository Structure

```
first-ml-model/
│
├── convert_mt5_export_to_csv.py   # Utility: converts raw MT5 tab-separated export to a clean CSV
├── xauusd_m5_ml.py                # Feature engineering and dataset preparation on real XAUUSD data
├── main.py                        # Model training, comparison, and evaluation (synthetic + real pipeline)
│
├── .gitignore
└── README.md
```

> **Note:** Data files (`*.csv`) are excluded from version control via `.gitignore`. See [Preparing the Data](#preparing-the-data) to generate them from your own MT5 export.

---

## Dataset

Data is exported directly from **MetaTrader 5** as a tab-separated history file. The raw export contains angle-bracket column headers (`<DATE>`, `<TIME>`, `<OPEN>`, etc.) and is converted to a standard comma-separated CSV using the included utility script.

| Column        | Description                              |
|---------------|------------------------------------------|
| `datetime`    | Bar open time (UTC), combined date + time |
| `open`        | Open price                               |
| `high`        | High price                               |
| `low`         | Low price                                |
| `close`       | Close price                              |
| `tick_volume` | Tick volume (proxy for activity)         |
| `real_volume` | Real traded volume (0 for most brokers)  |
| `spread`      | Spread in points at bar open             |

The cleaned dataset covers M5 bars for XAUUSD. Each row represents one 5-minute candle. After cleaning, the data is validated for:

- Missing values
- Duplicate timestamps
- OHLC consistency (`high >= open`, `high >= close`, `low <= open`, `low <= close`, `high >= low`)

---

## Feature Engineering

Features are computed in `xauusd_m5_ml.py` inside the `create_features()` function. All features are derived from OHLC data with no external data sources, keeping the pipeline fully self-contained.

### Candle Anatomy

| Feature           | Formula                                        | What it captures                        |
|-------------------|------------------------------------------------|-----------------------------------------|
| `body`            | `abs(close - open)`                            | Candle body size (conviction)           |
| `upper_wick`      | `high - max(open, close)`                      | Upward rejection                        |
| `lower_wick`      | `min(open, close) - low`                       | Downward rejection / buying interest    |
| `candle_direction`| `sign(close - open)`                           | Bullish (+1), Bearish (−1), Doji (0)    |

### Returns

| Feature      | Formula                      | What it captures                  |
|--------------|------------------------------|-----------------------------------|
| `return_1`   | `pct_change(1) × 100`        | Most recent bar's return          |
| `return_3`   | `pct_change(3) × 100`        | 3-bar momentum                    |
| `return_5`   | `pct_change(5) × 100`        | 5-bar momentum                    |

### Momentum — RSI (14)

Relative Strength Index computed with an **exponential moving average** (Wilder's smoothing, `alpha = 1/14`) rather than a simple rolling average. This matches the standard MT4/MT5 RSI calculation. Edge cases are handled explicitly:

- All gains, no losses → RSI = 100
- No movement → RSI = 50

### Volatility — ATR (14)

Average True Range using EWM smoothing (`alpha = 1/14`). True Range is `max(H−L, |H−prev_C|, |L−prev_C|)`. ATR normalises the scale of price moves across different market regimes.

### Trend — EMAs and Distance

| Feature            | Description                                             |
|--------------------|---------------------------------------------------------|
| `ema_20`           | 20-period EMA of close                                  |
| `ema_50`           | 50-period EMA of close                                  |
| `ema_20_distance`  | `(close − ema_20) / ema_20 × 100` — normalised distance |
| `ema_relationship` | 1 if `ema_20 > ema_50` (uptrend), 0 otherwise           |

### Rolling Volatility

| Feature        | Description                                         |
|----------------|-----------------------------------------------------|
| `volatility_10`| Rolling 10-bar standard deviation of `return_1`    |

---

## Target Variable

The prediction target is **3-class directional movement** over the next `horizon = 5` bars (25 minutes):

| Class | Label      | Condition                                |
|-------|------------|------------------------------------------|
| `2`   | Bullish    | `future_return > +0.05%`                 |
| `1`   | Sideways   | `-0.05% ≤ future_return ≤ +0.05%`        |
| `0`   | Bearish    | `future_return < -0.05%`                 |

`future_return` is computed as `(close[t+5] − close[t]) / close[t] × 100`.

**No look-ahead bias:** the target uses only future prices relative to the current bar. Features are computed strictly from past and current data. The train/test split is chronological — no shuffling — which respects the temporal ordering of financial data.

> The `±0.05%` thresholds are intentionally tight for initial experimentation. At XAUUSD M5 price levels (≈ $2,000+), this represents roughly a $1 move. Expect heavy class imbalance toward Sideways; use `balanced_accuracy_score` alongside raw accuracy.

---

## Models

Three classifiers are trained and compared in `main.py`:

### 1. Logistic Regression
- Wrapped in a `StandardScaler → LogisticRegression` pipeline
- Max iterations: 1,000 (ensures convergence)
- Serves as the **linear baseline** — if a linear model can find signal, the problem has clear structure

### 2. Decision Tree
- `max_depth=5` — shallow enough to avoid gross overfitting
- `min_samples_leaf=20` — prevents splits on tiny leaf populations
- Fully interpretable: you can visualise exactly which feature thresholds drive each prediction

### 3. Random Forest
- 200 trees, `max_depth=8`, `min_samples_leaf=10`
- Bagging + feature subsampling reduces variance vs a single tree
- `random_state=42` for reproducibility

All models use a **chronological 70/30 train-test split** (no shuffling). Evaluation metrics:

| Metric                  | Why it matters here                                              |
|-------------------------|------------------------------------------------------------------|
| Accuracy                | Overall correctness — inflated if one class dominates           |
| Balanced Accuracy       | Mean recall per class — fairer under class imbalance            |
| Classification Report   | Per-class precision, recall, F1 — shows where the model fails   |
| Confusion Matrix        | Exact breakdown of predicted vs actual across all three classes  |

---

## Results

> Results here are from the **synthetic dataset** in `main.py`, used to validate the pipeline before connecting real XAUUSD data.

The synthetic data is generated with a deterministic linear score function, so Logistic Regression recovers it almost perfectly. Random Forest and Decision Tree follow closely. On real market data, expect all three models to perform significantly closer to the random baseline — which is the expected and informative result at this stage.

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- MetaTrader 5 (to export your own XAUUSD M5 data)
- pip

### Installation

```bash
git clone https://github.com/bankah-junior/first-trading-ml-model.git
cd first-trading-ml-model
pip install pandas numpy scikit-learn
```

No `requirements.txt` is included yet — see the [Roadmap](#roadmap). The three dependencies above cover everything.

### Preparing the Data

1. In MetaTrader 5, open the **History Center** (Tools → History Center), select XAUUSD M5, and export as a `.csv` file.
2. Run the converter:

```bash
python convert_mt5_export_to_csv.py XAUUSD_M5.csv -o XAUUSD_M5_clean.csv
```

This produces `XAUUSD_M5_clean.csv` with a unified `datetime` column and standard comma separation.

### Running the Scripts

**Feature engineering and dataset prep (real data):**

```bash
python xauusd_m5_ml.py
```

Prints data validation output, feature samples, and class distribution.

**Model training and evaluation (synthetic baseline):**

```bash
python main.py
```

Trains all three models and prints accuracy, balanced accuracy, classification report, and confusion matrix for each.

---

## Roadmap

- [ ] Connect `xauusd_m5_ml.py` features directly into the model training loop
- [ ] Add `requirements.txt`
- [ ] Tune target thresholds based on actual class distribution in real data
- [ ] Walk-forward validation (expanding or rolling window) to simulate live deployment
- [ ] Add Gradient Boosting (XGBoost / LightGBM) as a stronger tree-based baseline
- [ ] Feature importance analysis and selection
- [ ] Probability calibration and threshold tuning (predict_proba instead of hard labels)
- [ ] Backtesting harness: translate predictions into simulated trades with slippage and spread

---

## Contributing

This is a personal learning project. Suggestions, corrections, and ideas are welcome — open an issue or submit a pull request.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
