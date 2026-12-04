"""ORIEON training — Hybrid GRN-MLP project (same environment for all models).

Models per experiment:
  Benchmarks : LSTM, LightGBM, RandomForest, ARIMA, MLP, GRN
  Hybrids    : Hybrid-GRN-LSTM, Hybrid-GRN-MLP (proposed; learned gate)

Same environment for all models:
  - every model gets the SAME lagged feature table (ARIMA uses the price
    series only, as its design requires)
  - same train / validation / test rows (chronological 80/20; the last 15%
    of the training rows form the validation set)
  - no scaling anywhere (raw USD values, no log, no standardization) and
    the same target: the next-day closing price in USD
  - no extra tuning for any single model

Neural protocol (do not change):
  seed = 42, batch size = 64, max 100 epochs
  early stopping on validation MSE (patience 10); best-validation-epoch
  weights are restored and saved
  optimizer AdamW (weight_decay = 1e-5), MSE loss, grad-norm clip 1.0

Device: uses CUDA when available, otherwise CPU.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader, TensorDataset

from . import evaluate
from .models import (LSTMModel, MLP, GRNModel, HybridGRNMLP, HybridGRNLSTM,
                     count_parameters, N_LAGS)
from .prepare_data import PRICE_TARGET, lag_columns, split_indices

SEED = 42
EPOCHS = 100        # max epochs (early stopping decides the real stop)
PATIENCE = 10       # early-stopping patience on validation MSE
VAL_FRACTION = 0.15  # last 15% of train rows = validation (time order)
BATCH_SIZE = 64
WEIGHT_DECAY = 1e-5
CLIP_NORM = 1.0
LR = 1e-3           # shared by all neural models

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Feature/target matrices (raw values — no scaling anywhere)
# ---------------------------------------------------------------------------
def scale_data(df: pd.DataFrame, features: list[str]):
    """Return raw feature and target matrices (no log, no standardization).
    Name kept for pipeline compatibility."""
    n_train, _ = split_indices(df)
    X = df[features].values.astype(np.float32)
    y = df[PRICE_TARGET].values.astype(np.float32)
    return X, y, None, None, n_train


def fit_split(n_train: int) -> int:
    """End index of the fit part: first 85% of the training rows."""
    return int(n_train * (1 - VAL_FRACTION))


# ---------------------------------------------------------------------------
# Shared neural training loop (validation-based early stopping)
# ---------------------------------------------------------------------------
def train_torch(name: str, model: torch.nn.Module, Xfit, yfit, Xval, yval,
                lr: float, results_dir: Path = RESULTS_DIR,
                epochs: int = EPOCHS, wd: float = WEIGHT_DECAY):
    """AdamW, MSE on the scaled price target, clip 1.0, up to `epochs` epochs
    with early stopping on validation MSE (patience 10). The
    best-validation-epoch weights are restored, used, and saved.
    Test data is never touched."""
    set_seed()
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = torch.nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(Xfit), torch.from_numpy(yfit))
    gen = torch.Generator().manual_seed(SEED)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen)

    history, val_history = [], []
    best_val, best_epoch, best_state, wait = np.inf, 0, None, 0
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total, nb = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            opt.step()
            total += loss.item()
            nb += 1
        history.append(total / nb)
        val = float(np.mean((predict_torch(model, Xval) - yval) ** 2))
        val_history.append(val)
        print(f"  [{name}] epoch {epoch + 1:02d}/{epochs}  train MSE {history[-1]:.6f}  val MSE {val:.6f}")
        if val < best_val - 1e-6:
            best_val, best_epoch, wait = val, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  [{name}] early stop at epoch {epoch + 1} "
                      f"(best epoch {best_epoch}, val MSE {best_val:.6f})")
                break
    seconds = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)  # restore best-validation weights

    results_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), results_dir / f"{name}.pt")
    with open(results_dir / f"{name}_history.json", "w") as f:
        json.dump({"model": name, "lr": lr, "max_epochs": epochs,
                   "best_epoch": best_epoch, "best_val_mse": best_val,
                   "weight_decay": wd,
                   "batch_size": BATCH_SIZE, "seed": SEED,
                   "device": str(DEVICE), "train_loss": history,
                   "val_loss": val_history}, f, indent=2)
    return model, history, seconds


@torch.no_grad()
def predict_torch(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), BATCH_SIZE):
        xb = torch.from_numpy(X[i: i + BATCH_SIZE]).to(DEVICE)
        preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds)


def to_price(pred, y_scaler=None, close_today=None):
    """Models predict the price directly (raw USD) — identity passthrough."""
    return np.asarray(pred, dtype=float).ravel()


def _finish_neural(name, model, seconds, Xte, dates_te, actual_te,
                   y_scaler, close_te, results_dir=RESULTS_DIR):
    pred = to_price(predict_torch(model, Xte))
    evaluate.save_predictions(name, dates_te, actual_te, pred, results_dir)
    return {"name": name, "n_params": count_parameters(model),
            "train_seconds": seconds}


# ---------------------------------------------------------------------------
# Model registry — 6 benchmarks + 2 hybrids
# ---------------------------------------------------------------------------
def tree_registry():
    """Tree benchmarks with the protocol hyperparameters."""
    from lightgbm import LGBMRegressor

    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=500, max_features=0.7, min_samples_leaf=1,
            random_state=SEED, n_jobs=-1),
        "LightGBM": LGBMRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=3, num_leaves=15,
            subsample=0.85, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=SEED),
    }


def neural_registry(n_vars: int):
    """Neural models: LSTM, MLP, GRN benchmarks + the two hybrids."""
    n_inputs = n_vars * N_LAGS
    return [
        ("LSTM", lambda: LSTMModel(n_vars=n_vars)),
        ("MLP", lambda: MLP(n_inputs=n_inputs)),
        ("GRN", lambda: GRNModel(n_inputs=n_inputs)),
        ("Hybrid-GRN-LSTM", lambda: HybridGRNLSTM(n_vars=n_vars)),
        ("Hybrid-GRN-MLP", lambda: HybridGRNMLP(n_inputs=n_inputs)),
    ]


# ---------------------------------------------------------------------------
# ARIMA benchmark (univariate; rolling one-step-ahead, leakage-free)
# ---------------------------------------------------------------------------
def run_arima(df, n_train, n_fit, results_dir=RESULTS_DIR):
    """ARIMA on raw prices (no log). Order (p,1,q) picked by AIC on the FIT
    rows only. Rolling one-step-ahead forecasts over the test period:
    today's close is appended (refit=False) only AFTER forecasting the
    next day."""
    from statsmodels.tsa.arima.model import ARIMA

    dates_te = df["Date"].iloc[n_train:]
    actual = df[PRICE_TARGET].iloc[n_train:].values
    close = df["Gold_Close"].values.astype(float)

    best_order, best_aic = None, np.inf
    for p in (0, 1, 2):
        for q in (0, 1, 2):
            try:
                r = ARIMA(close[:n_fit], order=(p, 1, q)).fit()
                if r.aic < best_aic:
                    best_aic, best_order = r.aic, (p, 1, q)
            except Exception:
                continue
    print(f"[ARIMA] order={best_order}  fit AIC={best_aic:.1f}")

    t0 = time.perf_counter()
    res = ARIMA(close[:n_fit], order=best_order).fit()
    # absorb validation rows, then roll through the test period
    res = res.append(close[n_fit:n_train], refit=False)
    preds = []
    for i in range(n_train, len(df)):
        res = res.append([close[i]], refit=False)  # reveal today's close
        fc = res.forecast(steps=1)                   # predict tomorrow
        preds.append(float(np.asarray(fc).ravel()[0]))
    seconds = time.perf_counter() - t0

    evaluate.save_predictions("ARIMA", dates_te, actual, np.array(preds),
                              results_dir)
    return {"name": "ARIMA", "n_params": None, "train_seconds": seconds}


# ---------------------------------------------------------------------------
# One experiment = one variable group (expanded to lag columns), all models
# ---------------------------------------------------------------------------
def run_experiment(df: pd.DataFrame, variables: list[str],
                   results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Train all models on the given variable group's lag columns and write
    the metrics table. Every model sees the same rows and scalers."""
    set_seed()
    features = lag_columns(variables)
    n_vars = len(variables)
    print(f"[train] torch {torch.__version__}  device={DEVICE}  "
          f"variables={n_vars}  lag columns={len(features)}")
    X, y, _, _, n_train = scale_data(df, features)
    n_fit = fit_split(n_train)

    dates_te = df["Date"].iloc[n_train:]
    actual = df[PRICE_TARGET].iloc[n_train:].values
    close_te = None  # no return->price conversion anymore

    Xfit, yfit = X[:n_fit], y[:n_fit]
    Xval, yval = X[n_fit:n_train], y[n_fit:n_train]
    Xte = X[n_train:]

    records = []

    # --- ARIMA (univariate price series) -----------------------------------
    records.append(run_arima(df, n_train, n_fit, results_dir))

    # --- Tree benchmarks (same lag rows, fit part only) ---------------------
    for name, est in tree_registry().items():
        print(f"[trees] training {name} ...")
        t0 = time.perf_counter()
        est.fit(Xfit, yfit)
        seconds = time.perf_counter() - t0
        pred = to_price(est.predict(Xte))
        evaluate.save_predictions(name, dates_te, actual, pred, results_dir)
        records.append({"name": name, "n_params": None,
                        "train_seconds": seconds})

    # --- Neural models (same lag rows; LSTM-family reads lags as sequence) --
    for name, build in neural_registry(n_vars):
        print(f"[neural] training {name} (lr={LR}, max epochs={EPOCHS}) ...")
        model, _, seconds = train_torch(name, build(), Xfit, yfit, Xval, yval,
                                        LR, results_dir)
        records.append(_finish_neural(name, model, seconds, Xte, dates_te,
                                      actual, None, None, results_dir))

    table = evaluate.summarize(records, results_dir)
    return table


if __name__ == "__main__":
    from .prepare_data import ALL_VARS, prepare
    df, _ = prepare()
    run_experiment(df, ALL_VARS)
