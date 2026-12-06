"""ORIEON training utilities — shared by py1_base_models.py and py2_hybrid_models.py.

Same environment for all models:
  - every model gets the SAME lagged feature table (ARIMA uses the price
    series only, as its design requires)
  - same train / validation / test rows (chronological 80/20; the last 15%
    of the training rows form the validation set)
  - same target: the next-day price CHANGE in USD (delta = tomorrow's
    close − today's close; a plain difference, not a log-return). Final
    forecast = today's close + predicted delta; all metrics on the price
    scale
  - StandardScaler fit on TRAINING rows only, applied to neural models
    (MLP, LSTM, GRN, hybrids). Tree models do not need scaling.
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
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from . import evaluate
from .models import (LSTMModel, MLP, GRNModel, HybridGRNMLP, HybridGRNLSTM,
                     count_parameters, N_LAGS)
from .prepare_data import PRICE_TARGET, DELTA_TARGET, lag_columns, split_indices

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


def fit_split(n_train: int) -> int:
    """End index of the fit part: first 85% of the training rows."""
    return int(n_train * (1 - VAL_FRACTION))


# ---------------------------------------------------------------------------
# Scaling (fit on TRAINING rows only) — neural models only; trees stay raw
# ---------------------------------------------------------------------------
def scale_data(df: pd.DataFrame, features: list[str]):
    """StandardScaler for inputs and for the DELTA target (price change in
    USD), fit on TRAINING rows only. Returns raw + scaled matrices and the
    fitted scalers."""
    n_train, _ = split_indices(df)
    x_scaler = StandardScaler().fit(df[features].iloc[:n_train])
    y_scaler = StandardScaler().fit(df[[DELTA_TARGET]].iloc[:n_train])

    X_raw = df[features].values.astype(np.float32)
    y_raw = df[DELTA_TARGET].values.astype(np.float32)
    X_scaled = x_scaler.transform(df[features]).astype(np.float32)
    y_scaled = y_scaler.transform(df[[DELTA_TARGET]]).astype(np.float32).ravel()
    return {"X_raw": X_raw, "y_raw": y_raw,
            "X_scaled": X_scaled, "y_scaled": y_scaled,
            "x_scaler": x_scaler, "y_scaler": y_scaler, "n_train": n_train}


def save_scalers(data: dict, results_dir: Path) -> Path:
    """joblib.dump the fitted scalers so File 2 (hybrids) reuses the SAME
    scaling as File 1 (baselines)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "scalers.joblib"
    joblib.dump({"x_scaler": data["x_scaler"], "y_scaler": data["y_scaler"]},
                out)
    return out


def load_scalers(results_dir: Path) -> dict:
    return joblib.load(results_dir / "scalers.joblib")


def to_price(scaled_delta, y_scaler, close_today):
    """scaled delta prediction -> USD price: Close_today + unscaled delta."""
    delta = y_scaler.inverse_transform(
        np.asarray(scaled_delta).reshape(-1, 1)).ravel()
    return np.asarray(close_today, dtype=float) + delta


# ---------------------------------------------------------------------------
# Shared neural training loop (validation-based early stopping)
# ---------------------------------------------------------------------------
def train_torch(name: str, model: torch.nn.Module, Xfit, yfit, Xval, yval,
                lr: float, results_dir: Path | None = RESULTS_DIR,
                epochs: int = EPOCHS, wd: float = WEIGHT_DECAY,
                freeze_modules: tuple = (), freeze_epochs: int = 0,
                group_lr: tuple = (), seed: int = SEED):
    """AdamW, MSE on the scaled delta target, clip 1.0, up to `epochs` epochs
    with early stopping on validation MSE (patience 10). The
    best-validation-epoch weights are restored, used, and saved.
    Test data is never touched. results_dir=None skips saving.

    Hybrid improvements (A1/A2):
      freeze_modules + freeze_epochs: keep those sub-modules frozen for the
      first `freeze_epochs` epochs (pretrained GRN warm start), then unfreeze.
      group_lr: tuple of (module, lr) — discriminative learning rates after
      unfreezing (e.g. GRN branch 1e-4, head 1e-3)."""
    set_seed()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = model.to(DEVICE)
    for m in freeze_modules:
        for p in m.parameters():
            p.requires_grad = False
    unfrozen = not freeze_modules
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=lr, weight_decay=wd)
    loss_fn = torch.nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(Xfit), torch.from_numpy(yfit))
    gen = torch.Generator().manual_seed(SEED)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen)

    history, val_history = [], []
    best_val, best_epoch, best_state, wait = np.inf, 0, None, 0
    t0 = time.perf_counter()
    for epoch in range(epochs):
        # A1/A2: unfreeze pretrained GRN after freeze_epochs, switch to
        # discriminative learning rates (GRN branch slow, heads fast).
        if not unfrozen and epoch >= freeze_epochs:
            for m in freeze_modules:
                for p in m.parameters():
                    p.requires_grad = True
            if group_lr:
                grouped = [p for m, _ in group_lr for p in m.parameters()]
                grouped_ids = {id(p) for p in grouped}
                rest = [p for p in model.parameters()
                        if id(p) not in grouped_ids]
                params = [{"params": [p for p in m.parameters()], "lr": g}
                          for m, g in group_lr]
                if rest:
                    params.append({"params": rest, "lr": lr})
                opt = torch.optim.AdamW(params, weight_decay=wd)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=lr,
                                        weight_decay=wd)
            unfrozen = True
            print(f"  [{name}] unfroze pretrained branch at epoch {epoch + 1}")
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

    if results_dir is not None:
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


def _finish_neural(name, model, seconds, Xte_scaled, dates_te, actual_te,
                   y_scaler, close_te, results_dir=RESULTS_DIR):
    """Predict scaled delta on test inputs, convert to USD price
    (today's close + delta), save."""
    pred = to_price(predict_torch(model, Xte_scaled), y_scaler, close_te)
    evaluate.save_predictions(name, dates_te, actual_te, pred, results_dir)
    return {"name": name, "n_params": count_parameters(model),
            "train_seconds": seconds}


# ---------------------------------------------------------------------------
# Model registries
# ---------------------------------------------------------------------------
def tree_registry():
    """Tree benchmarks (no scaling needed)."""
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


def base_neural_registry(n_vars: int):
    """File 1 neural baselines: MLP, LSTM, GRN (in protocol order)."""
    n_inputs = n_vars * N_LAGS
    return [
        ("MLP", lambda: MLP(n_inputs=n_inputs)),
        ("LSTM", lambda: LSTMModel(n_vars=n_vars)),
        ("GRN", lambda: GRNModel(n_inputs=n_inputs)),
    ]


def hybrid_registry(n_vars: int):
    """File 2 proposed hybrids: Hybrid-GRN-MLP first (stable one), then
    Hybrid-GRN-LSTM (the unstable one)."""
    n_inputs = n_vars * N_LAGS
    return [
        ("Hybrid-GRN-MLP", lambda: HybridGRNMLP(n_inputs=n_inputs)),
        ("Hybrid-GRN-LSTM", lambda: HybridGRNLSTM(n_vars=n_vars)),
    ]


# ---------------------------------------------------------------------------
# Auto-ARIMA benchmark (univariate; rolling one-step-ahead, leakage-free)
# ---------------------------------------------------------------------------
def run_auto_arima(df, n_train, n_fit, results_dir=RESULTS_DIR):
    """auto_arima picks (p,d,q) by AIC on the FIT rows only (raw prices).
    Rolling one-step-ahead over the test period: today's close is revealed
    (model.update) only AFTER forecasting the next day.

    Returns the record dict (with the chosen order) and the predictions."""
    from pmdarima import auto_arima

    dates_te = df["Date"].iloc[n_train:]
    actual = df[PRICE_TARGET].iloc[n_train:].values
    close = df["Gold_Close"].values.astype(float)

    t0 = time.perf_counter()
    model = auto_arima(close[:n_fit], start_p=0, start_q=0, max_p=5, max_q=5,
                       d=None, seasonal=False, information_criterion="aic",
                       stepwise=True, suppress_warnings=True)
    order = tuple(int(v) for v in model.order)
    print(f"[ARIMA] auto_arima order={order}")

    # absorb validation rows, then roll through the test period
    model.update(close[n_fit:n_train])
    preds = []
    for i in range(n_train, len(df)):
        fc = np.asarray(model.predict(n_periods=1)).ravel()[0]  # tomorrow
        preds.append(float(fc))
        model.update([close[i]])  # reveal today's close AFTER forecasting
    seconds = time.perf_counter() - t0

    evaluate.save_predictions("ARIMA", dates_te, actual, np.array(preds),
                              results_dir)
    record = {"name": "ARIMA", "n_params": None, "train_seconds": seconds,
              "arima_order": str(order)}
    return record, np.array(preds)


def copy_arima_predictions(src_dir: Path, dst_dir: Path) -> None:
    """ARIMA uses only the price series, so its result is identical across
    experiments — run once, copy the predictions file."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    src = src_dir / "ARIMA_test_predictions.csv"
    dst = dst_dir / "ARIMA_test_predictions.csv"
    dst.write_bytes(src.read_bytes())


# ---------------------------------------------------------------------------
# Shared experiment context (rows, dates, actuals — identical everywhere)
# ---------------------------------------------------------------------------
def experiment_context(df: pd.DataFrame, variables: list[str]):
    features = lag_columns(variables)
    data = scale_data(df, features)
    n_train = data["n_train"]
    n_fit = fit_split(n_train)
    ctx = {
        "features": features, "n_vars": len(variables),
        "n_train": n_train, "n_fit": n_fit,
        "dates_te": df["Date"].iloc[n_train:],
        "actual": df[PRICE_TARGET].iloc[n_train:].values,
        "close_te": df["Gold_Close"].iloc[n_train:].values.astype(float),
        "data": data,
    }
    return ctx


def train_trees(ctx, results_dir: Path):
    """RandomForest + LightGBM on RAW values (scaling zaroori nahi).
    They predict the price CHANGE; final price = today's close + delta,
    so trees no longer need to extrapolate beyond the training range."""
    data, n_fit, n_train = ctx["data"], ctx["n_fit"], ctx["n_train"]
    Xfit, yfit = data["X_raw"][:n_fit], data["y_raw"][:n_fit]
    Xte = data["X_raw"][n_train:]
    records = []
    for name, est in tree_registry().items():
        print(f"[trees] training {name} ...")
        t0 = time.perf_counter()
        est.fit(Xfit, yfit)
        seconds = time.perf_counter() - t0
        pred = ctx["close_te"] + est.predict(Xte)  # delta -> USD price
        evaluate.save_predictions(name, ctx["dates_te"], ctx["actual"], pred,
                                  results_dir)
        records.append({"name": name, "n_params": None,
                        "train_seconds": seconds})
    return records


def train_neural(ctx, registry, results_dir: Path):
    """Neural models on SCALED values; predicted deltas are converted back
    to USD prices (today's close + delta)."""
    data, n_fit, n_train = ctx["data"], ctx["n_fit"], ctx["n_train"]
    Xfit = data["X_scaled"][:n_fit]
    yfit = data["y_scaled"][:n_fit]
    Xval = data["X_scaled"][n_fit:n_train]
    yval = data["y_scaled"][n_fit:n_train]
    Xte = data["X_scaled"][n_train:]
    records = []
    for name, build in registry(ctx["n_vars"]):
        print(f"[neural] training {name} (lr={LR}, max epochs={EPOCHS}) ...")
        model, _, seconds = train_torch(name, build(), Xfit, yfit, Xval, yval,
                                        LR, results_dir)
        records.append(_finish_neural(name, model, seconds, Xte,
                                      ctx["dates_te"], ctx["actual"],
                                      data["y_scaler"], ctx["close_te"],
                                      results_dir))
    return records


def load_grn_pretrain(model: torch.nn.Module, results_dir: Path) -> bool:
    """A1: load the standalone GRN's pretrained stack weights into the
    hybrid's GRN branch (results/<exp>/GRN.pt written by File 1)."""
    pt = Path(results_dir) / "GRN.pt"
    if not pt.exists():
        return False
    state = torch.load(pt, map_location="cpu", weights_only=True)
    stack_state = {k.replace("stack.", "", 1): v
                   for k, v in state.items() if k.startswith("stack.")}
    if not stack_state:
        return False
    model.grn_stack.load_state_dict(stack_state)
    return True


def train_hybrids(ctx, results_dir: Path, freeze_epochs: int = 10):
    """File 2 hybrids with improvement A1+A2: GRN branch is initialized from
    the pretrained standalone GRN, frozen for `freeze_epochs` epochs, then
    fine-tuned with a smaller lr (1e-4) while heads keep lr=1e-3."""
    data, n_fit, n_train = ctx["data"], ctx["n_fit"], ctx["n_train"]
    Xfit = data["X_scaled"][:n_fit]
    yfit = data["y_scaled"][:n_fit]
    Xval = data["X_scaled"][n_fit:n_train]
    yval = data["y_scaled"][n_fit:n_train]
    Xte = data["X_scaled"][n_train:]
    records = []
    for name, build in hybrid_registry(ctx["n_vars"]):
        print(f"[neural] training {name} (pretrained GRN, freeze "
              f"{freeze_epochs} ep, GRN lr=1e-4) ...")
        model = build()
        if load_grn_pretrain(model, results_dir):
            print(f"  [{name}] loaded pretrained GRN stack from GRN.pt")
        else:
            print(f"  [{name}] WARNING: GRN.pt not found, cold start")
        model, _, seconds = train_torch(
            name, model, Xfit, yfit, Xval, yval, LR, results_dir,
            freeze_modules=(model.grn_stack,), freeze_epochs=freeze_epochs,
            group_lr=((model.grn_stack, 1e-4),))
        records.append(_finish_neural(name, model, seconds, Xte,
                                      ctx["dates_te"], ctx["actual"],
                                      data["y_scaler"], ctx["close_te"],
                                      results_dir))
    return records


if __name__ == "__main__":
    from .prepare_data import ALL_VARS, prepare
    df, _ = prepare()
    ctx = experiment_context(df, ALL_VARS)
    train_trees(ctx, RESULTS_DIR)
    train_neural(ctx, base_neural_registry, RESULTS_DIR)
