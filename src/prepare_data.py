"""ORIEON data preparation — Gold Price Forecasting (Hybrid GRN-MLP project).

Reads data/gold_clean.csv and data/news_with_scores.csv, builds the 15-variable
daily dataset with news-sentiment aggregation, converts inputs to STATIONARY
series, and builds the LAGGED feature table used by all models.

Stationary inputs (paper: Feature engineering):
  - log-returns for gold, DXY, silver, crude oil, S&P 500
  - daily changes for UST10Y and VIX
  - the 8 sentiment features are already bounded scores (used as-is)

Lags (made with shift(), so only past data is used — no leakage):
  - every variable gets lags 1, 2, 3, 5, 10, 20 days
  - rows with missing lag values are dropped

Target: next-day gold LOG-RETURN (y_ret_t1) — stationary, like the inputs.
Each predicted return is converted back to a price with today's close,
y_hat = Close_t * exp(r_hat), and ALL evaluation is on the price scale.

Ablation experiments (variable groups; each expands to its 6 lag columns):
  E1_Price     — gold only                    (1 variable  -> 6 lag columns)
  E2_Macro     — gold + 6 macro indicators    (7 variables -> 42 columns)
  E3_Sentiment — gold + 8 sentiment variables (9 variables -> 54 columns)
  E4_All       — all 15 variables             (15 variables -> 90 columns)

Runnable standalone:  python -m src.prepare_data
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Protocol constants (do not change)
# --------------------------------------------------------------------------
SEED = 42

# Raw columns pulled from gold_clean.csv
BASE_RAW = ["Gold_Close", "DXY", "Silver", "CrudeOil", "UST10Y", "VIX", "SP500"]

SENTIMENT_FEATURES = [
    "Sentiment_Mean", "Sentiment_Std", "Sentiment_Min", "Sentiment_Max",
    "Positive_Ratio", "Negative_Ratio", "News_Available", "News_Count_Log",
]

# Stationary transforms: stationary_name -> (raw column, kind)
STATIONARY_MAP = {
    "gold_ret": ("Gold_Close", "logret"),
    "dxy_ret": ("DXY", "logret"),
    "silver_ret": ("Silver", "logret"),
    "oil_ret": ("CrudeOil", "logret"),
    "sp500_ret": ("SP500", "logret"),
    "ust10y_chg": ("UST10Y", "diff"),
    "vix_chg": ("VIX", "diff"),
}

PRICE_VARS = ["gold_ret"]                       # 1
MACRO_VARS = list(STATIONARY_MAP)               # 7 (gold + 6 macro)
SENT_VARS = SENTIMENT_FEATURES                  # 8
ALL_VARS = MACRO_VARS + SENT_VARS               # 15

LAGS = (1, 2, 3, 5, 10, 20)
N_LAGS = len(LAGS)

PRICE_TARGET = "y_close_t1"   # next-day close — the EVALUATION target (USD)
RET_TARGET = "y_ret_t1"       # next-day log-return — the TRAINING target

# Ablation study: 4 incremental variable modes (paper protocol).
EXPERIMENTS = {
    "E1_Price": PRICE_VARS,
    "E2_Macro": MACRO_VARS,
    "E3_Sentiment": PRICE_VARS + SENT_VARS,
    "E4_All": ALL_VARS,
}


def lag_columns(variables: list[str]) -> list[str]:
    """Variable-major ordering: [v1_lag1, v1_lag2, ..., v1_lag20, v2_lag1, ...]"""
    return [f"{v}_lag{lag}" for v in variables for lag in LAGS]


# Exact relevance terms from the protocol — literal substring matches.
# NOTE: "fed " intentionally has a trailing space.
RELEVANCE_TERMS = [
    "gold", "xau", "bullion", "precious metal", "federal reserve", "fed ",
    "interest rate", "inflation", "consumer price", "cpi", "central bank",
    "us dollar", "u.s. dollar", "dollar index", "treasury yield", "bond yield",
]

TRAIN_FRACTION = 0.8

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def load_raw(data_dir: Path = DATA_DIR):
    """1. Read both CSVs, parse Date, sort by Date, reset index."""
    gold = pd.read_csv(data_dir / "gold_clean.csv", parse_dates=["Date"])
    news = pd.read_csv(data_dir / "news_with_scores.csv", parse_dates=["Date"])
    gold = gold.sort_values("Date").reset_index(drop=True)
    news = news.sort_values("Date").reset_index(drop=True)
    return gold, news


def filter_relevant(news: pd.DataFrame) -> pd.DataFrame:
    """2. Keep only headlines whose lowercased Clean text contains >= 1 term."""
    clean = news["Clean"].fillna("").astype(str).str.lower()
    mask = clean.apply(lambda t: any(term in t for term in RELEVANCE_TERMS))
    return news.loc[mask].copy()


def aggregate_daily(news_rel: pd.DataFrame) -> pd.DataFrame:
    """3-4. Helper columns + per-calendar-day aggregation."""
    news_rel["positive"] = (news_rel["Score"] > 0).astype(int)
    news_rel["negative"] = (news_rel["Score"] < 0).astype(int)

    daily = (
        news_rel.groupby("Date")
        .agg(
            Sentiment_Mean=("Score", "mean"),
            Sentiment_Std=("Score", "std"),
            Sentiment_Min=("Score", "min"),
            Sentiment_Max=("Score", "max"),
            Positive_Ratio=("positive", "mean"),
            Negative_Ratio=("negative", "mean"),
            News_Count=("Score", "size"),
        )
        .reset_index()
    )
    return daily


def build_dataset(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict]:
    """Full pipeline. Returns (lagged_df, protocol_info)."""
    gold, news = load_raw(data_dir)
    news_rel = filter_relevant(news)
    daily = aggregate_daily(news_rel)

    # 5. Left-join daily aggregation onto the gold trading days.
    df = gold.merge(daily, on="Date", how="left")

    # 6. News_Available flag.
    df["News_Available"] = df["News_Count"].notna().astype(int)

    # 7. Fill missing values with 0.0.
    fill_zero = [
        "Sentiment_Mean", "Sentiment_Std", "Sentiment_Min", "Sentiment_Max",
        "Positive_Ratio", "Negative_Ratio", "News_Count",
    ]
    df[fill_zero] = df[fill_zero].fillna(0.0)

    # 8. News_Count_Log = log1p(News_Count).
    df["News_Count_Log"] = np.log1p(df["News_Count"])

    # 9. Stationary transforms of market variables.
    for new_col, (raw_col, kind) in STATIONARY_MAP.items():
        if kind == "logret":
            df[new_col] = np.log(df[raw_col]).diff()
        else:
            df[new_col] = df[raw_col].diff()

    # 9b. Targets: next-day log-return (training) and next-day close (eval).
    df[RET_TARGET] = df["gold_ret"].shift(-1)
    if PRICE_TARGET not in df.columns:
        df[PRICE_TARGET] = df["Gold_Close"].shift(-1)

    # 10. Lagged feature table (shift => past data only, no leakage).
    for var in ALL_VARS:
        for lag in LAGS:
            df[f"{var}_lag{lag}"] = df[var].shift(lag)

    all_lag_cols = lag_columns(ALL_VARS)
    out = df[["Date", "Gold_Close", PRICE_TARGET, RET_TARGET] + all_lag_cols].copy()

    # 11. Drop rows with missing lag/transform values (first ~21 rows).
    before = len(out)
    out = out.dropna().reset_index(drop=True)

    # 12. Sanity checks.
    assert len(all_lag_cols) == len(set(all_lag_cols)), "duplicate lag columns"
    nan_counts = out[all_lag_cols + [PRICE_TARGET, RET_TARGET]].isna().sum()
    assert int(nan_counts.sum()) == 0, f"NaN found:\n{nan_counts[nan_counts > 0]}"

    info = {
        "seed": SEED,
        "variables": ALL_VARS,
        "lags": list(LAGS),
        "n_lag_columns_total": len(all_lag_cols),
        "experiments": {k: {"variables": v, "n_lag_columns": len(lag_columns(v))}
                        for k, v in EXPERIMENTS.items()},
        "target": RET_TARGET,
        "evaluation_target": PRICE_TARGET,
        "n_rows_total": int(len(out)),
        "n_rows_dropped_for_lags": int(before - len(out)),
        "date_range": [str(out["Date"].min().date()), str(out["Date"].max().date())],
        "n_headlines_total": int(len(news)),
        "n_headlines_relevant": int(len(news_rel)),
        "n_gold_days_with_news": int((df["News_Available"] == 1).sum()),
        "train_fraction": TRAIN_FRACTION,
        "split": {},  # filled by add_split_info
    }
    return out, info


def split_indices(df: pd.DataFrame) -> tuple[int, int]:
    """Chronological 80/20 split, never shuffled."""
    n = len(df)
    n_train = int(n * TRAIN_FRACTION)
    return n_train, n - n_train


def add_split_info(df: pd.DataFrame, info: dict) -> dict:
    n_train, n_test = split_indices(df)
    info["split"] = {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "train_date_range": [str(df["Date"].iloc[0].date()),
                             str(df["Date"].iloc[n_train - 1].date())],
        "test_date_range": [str(df["Date"].iloc[n_train].date()),
                            str(df["Date"].iloc[-1].date())],
        "train_target_max": float(df[PRICE_TARGET].iloc[:n_train].max()),
        "test_target_max": float(df[PRICE_TARGET].iloc[n_train:].max()),
        "n_test_targets_above_train_max": int(
            (df[PRICE_TARGET].iloc[n_train:] > df[PRICE_TARGET].iloc[:n_train].max()).sum()
        ),
    }
    return info


def prepare(data_dir: Path = DATA_DIR, results_dir: Path = RESULTS_DIR) -> tuple[pd.DataFrame, dict]:
    results_dir.mkdir(parents=True, exist_ok=True)
    df, info = build_dataset(data_dir)
    info = add_split_info(df, info)

    out_csv = results_dir / "processed_lagged_feature_data.csv"
    df.to_csv(out_csv, index=False)

    with open(results_dir / "data_protocol.json", "w") as f:
        json.dump(info, f, indent=2)

    print("[prepare_data] wrote", out_csv)
    print(json.dumps(info, indent=2))
    return df, info


if __name__ == "__main__":
    prepare()
