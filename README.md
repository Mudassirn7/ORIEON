# Gold Price Prediction Using a Hybrid GRN-MLP Ensemble with Multi-Dimensional Sentiment Analysis

## Project Overview

Financial markets—especially Gold—exhibit both stable macroeconomic trends and
sudden volatility driven by geopolitical news and market sentiment. Traditional
static models assign fixed weights to input features, failing to adapt during
sudden market shocks.

This repository implements a **Hybrid Gated Residual Network and Multi-Layer
Perceptron (GRN-MLP) Ensemble** for gold price forecasting using **15 features**
(1 base price + 6 external macroeconomic features + 8 sentiment features),
alongside a comprehensive **ablation study** and benchmark comparisons against
standard machine learning and deep learning models.

> **Status:** no numbers in this repository are pre-computed. Every table and
> figure is produced by running `python run_all.py`.

## Dataset & Feature Description (15 Features)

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

### 2. Multi-Dimensional Sentiment Features (8)

| # | Feature | Description |
|---|---------|-------------|
| 8 | `Sentiment_Mean` | Daily average sentiment score of gold-related news |
| 9 | `Sentiment_Std` | Std of sentiment scores (headline disagreement) |
| 10 | `Sentiment_Min` | Most negative headline sentiment score of the day |
| 11 | `Sentiment_Max` | Most positive headline sentiment score of the day |
| 12 | `Positive_Ratio` | Proportion of positive news headlines |
| 13 | `Negative_Ratio` | Proportion of negative news headlines |
| 14 | `News_Available` | 1 if gold-related news is available, else 0 |
| 15 | `News_Count_Log` | Log-transformed daily news volume: log(1 + count) |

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

Implementation: `src/models.py` (`GLU`, `GRNBlock`, `GRNMLPEnsemble`).

## Benchmark Models

1. Long Short-Term Memory (LSTM)
2. LightGBM (LGBM)
3. Random Forest (RF)
4. ARIMA (rolling one-step-ahead, order by AIC on training rows only)
5. Multi-Layer Perceptron (MLP)
6. Gated Residual Network (GRN) — standalone

Proposed hybrids: **Hybrid-GRN-MLP** (GRN + MLP, learned gate) and
**Hybrid-GRN-LSTM** (GRN + LSTM, learned gate).

## Feature Engineering (lags)

- Stationary inputs: log-returns for gold, DXY, silver, crude oil and S&P 500;
  daily changes for UST10Y and VIX; the 8 sentiment features are used as-is.
- Every variable gets lags 1, 2, 3, 5, 10 and 20 days, built with `shift()`
  (past data only — no leakage); rows with missing lag values are dropped.
- Target: the **next-day gold log-return** (stationary, like the inputs).
  Each predicted return is converted back to a price with today's close
  (`price = Close_t · exp(r)`); **all metrics are computed on the price
  scale**. All models read the same lagged feature table, the same
  train/validation/test rows and the same scalers.

## Ablation Study Design (4 Experiments)

| Experiment | Variables | Lag columns |
|---|---|---|
| **E1 — Price Only** | gold | 6 |
| **E2 — Macro** | gold + 6 macro | 42 |
| **E3 — Sentiment** | gold + 8 sentiment | 54 |
| **E4 — All** | all 15 variables | 90 |

The error reduction (RMSE, MAE, MAPE) between **E2 (Macro)** and
**E4 (All)** directly quantifies the contribution of multi-dimensional
sentiment dynamics.

## Evaluation Metrics

RMSE, MAE, MAPE, R² and directional accuracy — always computed on the
**price scale** from saved prediction arrays — plus a **Diebold–Mariano test**
of every model against the proposed hybrid (p < 0.05 = significant).

## Methodological notes (leakage control)

- Models predict the **next-day log-return** from stationary, lagged
  inputs (log-returns / daily changes / sentiment scores, lags 1–20 days);
  predictions are converted back to prices for evaluation.
- Scalers are fit on **training rows only**; the split is chronological 80/20,
  never shuffled; the last 15% of training rows form a validation set.
- Neural models use **validation-based early stopping** (patience 10, max 100
  epochs); test data is never used for any selection.

## Repository layout

```
ORIEON/
├── README.md
├── requirements.txt        # pinned versions, Python 3.10–3.12
├── run_all.py              # one command: data -> 4 experiments x 5 models -> table + figures
├── src/
│   ├── prepare_data.py     # relevance filter + daily sentiment aggregation + 4 feature modes
│   ├── models.py           # MLP, LSTM (benchmarks), GRN-MLP Ensemble (proposed)
│   ├── train.py            # shared training loop (early stopping, fixed protocol)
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

On Colab (torch/CUDA preinstalled) only LightGBM is needed:

```python
!pip install -q lightgbm
!python run_all.py
```

## Outputs

- `results/results_all_experiments.csv` — **single wide table**: rows = 6
  models (fixed order: LSTM, LightGBM, RandomForest, MLP, GRN,
  Ensemble-GRN-MLP), column blocks = MAE/MSE/RMSE/R²/MAPE per experiment
- `results/<Exp>/test_results.csv` — per-experiment table (same model order)
- `results/<Exp>/*_test_predictions.csv` — saved test predictions per model
- `figures/training_loss_curves.png` — per-experiment training curves
- `figures/comparison_rmse.png`, `figures/comparison_r2.png` — model ×
  experiment comparison bars
- `figures/predictions/<Exp>/<Model>.png` — actual vs predicted, per model
  (separate)
- `figures/predictions/<Exp>_combined.png` — all models vs actual, per
  experiment (combined)
