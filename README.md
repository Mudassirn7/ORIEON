# Gold Price Prediction Using a Hybrid GRN-MLP Ensemble with Multi-Dimensional Sentiment Analysis

## Project Overview

Financial markets—especially Gold—exhibit both stable macroeconomic trends and
sudden volatility driven by geopolitical news and market sentiment. Traditional
static models assign fixed weights to input features, failing to adapt during
sudden market shocks.

This repository implements a **Hybrid Gated Residual Network and Multi-Layer
Perceptron (GRN-MLP) Ensemble** for gold price forecasting using **25 features**
(6 gold price/trend/volatility + 9 macro & macro-trend + 10 sentiment &
smoothed-sentiment features), alongside a comprehensive **ablation study** and
benchmark comparisons against standard machine learning and deep learning
models.

> **Status:** no numbers in this repository are pre-computed. Every table and
> figure is produced by running `python run_all.py`.

## Dataset & Feature Description (25 Features)

### 1. Base & External Macroeconomic Features (7)

| # | Feature | Description |
|---|---------|-------------|
| 1 | `Gold_Close` | Daily Gold closing price (USD) |
| 2 | `DXY` | US Dollar Index |
| 3 | `Silver` | Daily Silver closing price |
| 4 | `CrudeOil` | Crude Oil price |
| 5 | `UST10Y` | US 10-Year Treasury Yield |
| 6 | `VIX` | CBOE Volatility Index (market fear gauge) |
| 7 | `SP500` | S&P 500 stock market index |

### 2. Engineered Trend & Volatility Features (8)

Computed on raw values, then lagged like everything else (`shift()` — no
leakage):

| # | Feature | Description |
|---|---------|-------------|
| 8 | `Gold_MA5` | 5-day moving average of Gold_Close |
| 9 | `Gold_MA10` | 10-day moving average of Gold_Close |
| 10 | `Gold_MA20` | 20-day moving average of Gold_Close |
| 11 | `Gold_Vol10` | 10-day rolling std of daily gold price change |
| 12 | `Gold_Vol20` | 20-day rolling std of daily gold price change |
| 13 | `DXY_MA5` | 5-day trend mean of the Dollar Index |
| 14 | `Silver_MA5` | 5-day trend mean of Silver |
| 15 | `CrudeOil_MA5` | 5-day trend mean of Crude Oil |

### 3. Multi-Dimensional Sentiment Features (10)

| # | Feature | Description |
|---|---------|-------------|
| 16 | `Sentiment_Mean` | Daily average sentiment score of gold-related news |
| 17 | `Sentiment_Std` | Std of sentiment scores (headline disagreement) |
| 18 | `Sentiment_Min` | Most negative headline sentiment score of the day |
| 19 | `Sentiment_Max` | Most positive headline sentiment score of the day |
| 20 | `Positive_Ratio` | Proportion of positive news headlines |
| 21 | `Negative_Ratio` | Proportion of negative news headlines |
| 22 | `News_Available` | 1 if gold-related news is available, else 0 |
| 23 | `News_Count_Log` | Log-transformed daily news volume: log(1 + count) |
| 24 | `Sentiment_Mean_MA3` | 3-day smoothed sentiment (rolling mean) |
| 25 | `Sentiment_Mean_MA7` | 7-day smoothed sentiment (rolling mean) |

Sentiment scores come from FinBERT-scored headlines, filtered by a fixed
gold/macro relevance vocabulary and aggregated per trading day (see
`src/prepare_data.py`).

## Proposed Architecture: GRN-MLP Ensemble

- **Branch 1 — Gated Residual Network (GRN):** the dynamic neural component.
  Gated Linear Units (GLU) with skip connections filter input features
  conditioned on the market state — suppressing noisy sentiment signals during
  calm periods and amplifying them during high-volatility news shocks.
- **Branch 2 — Multi-Layer Perceptron (MLP):** captures deep, non-linear
  static relationships across macroeconomic indicators and historical
  Gold_Close context.
- **Ensemble Fusion (Dynamic Gated Blending):** a final per-sample gating
  layer weighs the GRN and MLP branch outputs for each time step, producing an
  adaptive final forecast.

Implementation: `src/models.py` (`GLU`, `GRNBlock`, `HybridGRNMLP`,
`HybridGRNLSTM`).

## Models (protocol order)

**File 1 — baselines** (`py1_base_models.py`):
1. ARIMA (`auto_arima`, rolling one-step-ahead, order by AIC on fit rows)
2. Random Forest (RF)
3. LightGBM (LGBM)
4. MLP
5. LSTM
6. GRN

**File 2 — hybrids** (`py2_hybrid_models.py`):
1. Hybrid-GRN-MLP (proposed; learned gate)
2. Hybrid-GRN-LSTM

**Ensemble** (built automatically from saved predictions):
- Ensemble-Avg — simple average of the five neural forecasts (MLP, LSTM,
  GRN, Hybrid-GRN-MLP, Hybrid-GRN-LSTM), evaluated like every other model

## Feature Engineering (lags)

- Inputs are **raw values** (no log, no returns, no standardization):
  Gold_Close, DXY, Silver, CrudeOil, UST10Y, VIX, SP500, the 8 sentiment
  features, and the engineered trend/volatility features (gold moving
  averages 5/10/20, gold volatility 10/20, macro 5-day trend means,
  sentiment 3/7-day smoothing), all used as-is.
- Every variable gets lags 1, 2, 3, 5, 10 and 20 days, built with `shift()`
  (past data only — no leakage); rows with missing lag values are dropped.
- Target: the **next-day closing price** in USD. All models read the same
  lagged feature table and the same train/validation/test rows.

## Ablation Study Design (4 Experiments)

| Experiment | Variables | Lag columns |
|---|---|---|
| **E1 — Price Only** | gold price/trend/volatility block | 36 |
| **E2 — Macro** | E1 + 6 macro + 3 macro trend means | 90 |
| **E3 — Sentiment** | E1 + 10 sentiment variables | 96 |
| **E4 — All** | all 25 variables | 150 |

The error reduction (RMSE, MAE, MAPE) between **E2 (Macro)** and
**E4 (All)** directly quantifies the contribution of multi-dimensional
sentiment dynamics.

## Evaluation Metrics

MAE, MSE, RMSE, R² and MAPE — always computed on the **price scale** from
saved prediction arrays — plus a **Diebold–Mariano test** of every model
against the proposed hybrid (p < 0.05 = significant).

## Methodological notes (leakage control)

- Models are trained on the **next-day price change** in USD
  (`delta = tomorrow's close − today's close` — a plain difference, no log,
  no returns); the final forecast is `today's close + predicted delta`, so
  predictions stay anchored to the current price level. All metrics are
  computed on the **price scale**.
- Neural models (MLP, LSTM, GRN, hybrids) use a StandardScaler fit on
  **training rows only**; tree models need no scaling. The split is
  chronological 80/20, never shuffled; the last 15% of training rows form
  a validation set.
- Neural models use **validation-based early stopping** (patience 10, max 100
  epochs); test data is never used for any selection.
- **A1/A2 hybrid warm start:** each hybrid's GRN branch is initialized from
  the pretrained standalone GRN, frozen for 10 epochs, then fine-tuned at
  lr=1e-4 (heads keep lr=1e-3).
- **A5 seed averaging:** every neural model is trained with 3 seeds
  (42, 7, 123) and its predictions are averaged.
- ARIMA order (p,d,q) is chosen by `auto_arima` (AIC, stepwise) on the fit
  rows only; since ARIMA uses only the price series, it is run once and its
  predictions are shared across experiments.
- Tree models predict the price change too, so they no longer need to
  extrapolate beyond the training price range (674 of 1,007 test targets
  lie above the training maximum).

## Repository layout

```
ORIEON/
├── README.md
├── requirements.txt        # pinned versions, Python 3.10–3.12
├── run_all.py              # one command: File 1 + File 2 + figures
├── py1_base_models.py      # File 1: ARIMA, RandomForest, LightGBM, MLP, LSTM, GRN
├── py2_hybrid_models.py    # File 2: Hybrid-GRN-MLP, Hybrid-GRN-LSTM + DM test + wide table
├── py3_walkforward.py      # File 3: 10-fold expanding-window walk-forward validation
├── src/
│   ├── prepare_data.py     # relevance filter + daily sentiment aggregation + lag table
│   ├── models.py           # MLP, LSTM, GRN (benchmarks), Hybrid-GRN-MLP/LSTM (proposed)
│   ├── train.py            # shared training loop, scaling, auto-ARIMA, tree/neural helpers
│   ├── walkforward.py      # 10-fold expanding-window engine (fold loop, reporting)
│   ├── evaluate.py         # metrics + prediction saving + results tables
│   └── make_figures.py     # loss curves, RMSE/R2 comparisons, prediction line graphs
├── data/                   # gold_clean.csv and news_with_scores.csv
├── results/                # results_all_experiments.csv + per-experiment details
└── figures/                # generated plots
```

## Exact run instructions

```bash
# Python 3.10–3.12
pip install -r requirements.txt

# data/gold_clean.csv and data/news_with_scores.csv must be present, then:
python run_all.py
```

On Colab (torch/CUDA preinstalled) only these are needed:

```python
!pip install -q lightgbm pmdarima
!python run_all.py
```

## Outputs

- `results/results_all_experiments.csv` — **single wide table**: rows = 9
  models (fixed order: ARIMA, RandomForest, LightGBM, MLP, LSTM, GRN,
  Hybrid-GRN-MLP, Hybrid-GRN-LSTM, Ensemble-Avg), column blocks =
  MAE/MSE/RMSE/R²/MAPE per experiment
- `results/<Exp>/test_results.csv` — per-experiment table (same model order)
- `results/<Exp>/*_test_predictions.csv` — saved test predictions per model
- `figures/training_loss_curves.png` — per-experiment training curves
- `figures/comparison_rmse.png`, `figures/comparison_r2.png` — model ×
  experiment comparison bars
- `figures/predictions/<Exp>/<Model>.png` — actual vs predicted, per model
  (separate)

## Walk-forward validation (File 3)

`python py3_walkforward.py` runs the 10-fold expanding-window protocol:
fold k uses the first k×10% of rows with a chronological 80/20 split
inside (fold 10 = the original split). Fresh model + fresh scalers per
fold; auto_arima re-run per fold; same folds for all 8 base/hybrid models;
the five neural forecasts are additionally averaged into Ensemble-Avg each
fold.

- `results/walkforward/<Exp>/fold_summary.csv` — model × fold metrics
- `results/walkforward/<Exp>/fold_rmse_pivot.csv` — fold-wise RMSE
  (mean ± std) per model
- `results/walkforward/walkforward_summary.csv` — mean ± std per model ×
  experiment
- `results/walkforward/walkforward_dm.csv` — DM p-value vs Hybrid-GRN-MLP
  per fold
- `figures/predictions/<Exp>_combined.png` — all models vs actual, per
  experiment (combined)
