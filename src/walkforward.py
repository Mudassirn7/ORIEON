"""ORIEON walk-forward validation — 10-fold expanding window (sir's protocol).

Fold k uses the FIRST k*10% of the rows; inside that slice a chronological
80/20 split gives train/test. Fold 10 is exactly the original 80/20 split,
so the old single-split results correspond to the last fold.

Rules (strictly followed):
  - every fold trains a FRESH model (no weights carried over)
  - scalers are refit per fold on that fold's TRAIN rows only
  - validation (early stopping) comes from inside the fold's train part
    (last 15%); the test part is never touched for any selection
  - no shuffling — time order is always preserved
  - auto_arima is re-run inside every fold (price-only; shared across
    experiments, like the single-split pipeline)
  - all 8 base/hybrid models see the SAME folds — fair comparison
  - A5: every neural model is trained with 3 seeds per fold and its
    predictions are averaged (seed noise removed from the comparison)
  - A1+A2: each hybrid's GRN branch is warm-started from the fold's
    pretrained standalone GRN, frozen for 10 epochs, then fine-tuned at
    lr=1e-4 (heads keep lr=1e-3)
  - D: per fold the five neural forecasts are averaged into Ensemble-Avg,
    evaluated like every other model

Outputs (results/walkforward/):
    <exp>/<model>_predictions.csv   fold, Date, actual, predicted
    <exp>/fold_summary.csv          model x fold metrics (MAE/MSE/RMSE/R2/MAPE)
    <exp>/fold_rmse_pivot.csv       fold-wise RMSE table (rows=models, cols=folds)
    walkforward_summary.csv         model x experiment mean +/- std
    walkforward_dm.csv              DM p-value vs Hybrid-GRN-MLP per fold

Runnable standalone:  python py3_walkforward.py  (root wrapper)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from . import evaluate, train
from .prepare_data import (ALL_VARS, DELTA_TARGET, EXPERIMENTS, PRICE_TARGET,
                           lag_columns)

N_FOLDS = 10
TRAIN_WITHIN_FOLD = 0.8          # 80/20 inside each fold's data slice
SEEDS = (42, 7, 123)             # A5: 3 seeds per fold, predictions averaged
HYBRID_FREEZE_EPOCHS = 10        # A1: pretrained GRN frozen this many epochs
ROOT = Path(__file__).resolve().parents[1]
WF_DIR = ROOT / "results" / "walkforward"

METRICS = ["MAE", "MSE", "RMSE", "R2", "MAPE"]


def fold_bounds(n: int, k: int) -> tuple[int, int, int]:
    """Fold k (1-based): data = first k*10% rows; inside it, 80% train /
    20% test. Returns (end, n_train, n_fit)."""
    end = int(n * k / N_FOLDS)
    n_train = int(end * TRAIN_WITHIN_FOLD)
    n_fit = train.fit_split(n_train)   # last 15% of train = validation
    return end, n_train, n_fit


def scale_fold(df: pd.DataFrame, features: list[str], n_train: int):
    """StandardScaler fit on THIS FOLD's train rows only."""
    x_scaler = StandardScaler().fit(df[features].iloc[:n_train])
    y_scaler = StandardScaler().fit(df[[DELTA_TARGET]].iloc[:n_train])
    return {
        "X_raw": df[features].values.astype(np.float32),
        "y_raw": df[DELTA_TARGET].values.astype(np.float32),
        "X_scaled": x_scaler.transform(df[features]).astype(np.float32),
        "y_scaled": y_scaler.transform(df[[DELTA_TARGET]]).astype(np.float32).ravel(),
        "x_scaler": x_scaler, "y_scaler": y_scaler,
    }


def run_fold_arima(df: pd.DataFrame, end: int, n_train: int, n_fit: int):
    """Fresh auto_arima per fold on raw prices; rolling one-step-ahead
    forecasts over the fold's test part. Returns (record, preds, dates,
    actual)."""
    from pmdarima import auto_arima

    close = df["Gold_Close"].values.astype(float)[:end]
    dates_te = df["Date"].iloc[n_train:end]
    actual = df[PRICE_TARGET].iloc[n_train:end].values

    t0 = time.perf_counter()
    model = auto_arima(close[:n_fit], start_p=0, start_q=0, max_p=5, max_q=5,
                       d=None, seasonal=False, information_criterion="aic",
                       stepwise=True, suppress_warnings=True)
    order = tuple(int(v) for v in model.order)
    model.update(close[n_fit:n_train])
    preds = []
    for i in range(n_train, end):
        preds.append(float(np.asarray(model.predict(n_periods=1)).ravel()[0]))
        model.update([close[i]])
    seconds = time.perf_counter() - t0
    rec = {"name": "ARIMA", "n_params": None, "train_seconds": seconds,
           "arima_order": str(order)}
    return rec, np.array(preds), dates_te, actual


def run_fold_trees(df, features, data, end, n_train, n_fit,
                   dates_te, actual):
    """Fresh RandomForest + LightGBM per fold on RAW values (delta target;
    forecast = today's close + delta)."""
    close_te = df["Gold_Close"].iloc[n_train:end].values.astype(float)
    Xfit, yfit = data["X_raw"][:n_fit], data["y_raw"][:n_fit]
    Xte = data["X_raw"][n_train:end]
    out = []
    for name, est in train.tree_registry().items():
        train.set_seed()
        t0 = time.perf_counter()
        est.fit(Xfit, yfit)
        seconds = time.perf_counter() - t0
        pred = close_te + est.predict(Xte)
        out.append(({"name": name, "n_params": None,
                     "train_seconds": seconds}, pred))
    return out


def run_fold_neural(df, data, end, n_train, n_fit, dates_te, actual,
                    n_vars, tag, seeds=SEEDS):
    """A5: every neural model is trained FRESH per seed; predictions are
    averaged across seeds. A1+A2 for hybrids: each hybrid's GRN branch is
    initialized from THIS fold+seed's pretrained standalone GRN, frozen for
    HYBRID_FREEZE_EPOCHS epochs, then fine-tuned at lr=1e-4."""
    close_te = df["Gold_Close"].iloc[n_train:end].values.astype(float)
    Xfit = data["X_scaled"][:n_fit]
    yfit = data["y_scaled"][:n_fit]
    Xval = data["X_scaled"][n_fit:n_train]
    yval = data["y_scaled"][n_fit:n_train]
    Xte = data["X_scaled"][n_train:end]

    base = dict(train.base_neural_registry(n_vars))
    hyb = dict(train.hybrid_registry(n_vars))
    seed_preds = {name: [] for name in list(base) + list(hyb)}
    recs = {}

    for seed in seeds:
        grn_state = None
        for name in base:                       # MLP, LSTM, GRN
            model, _, seconds = train.train_torch(
                f"{name}_f{tag}_s{seed}", base[name](), Xfit, yfit, Xval,
                yval, train.LR, results_dir=None, seed=seed)
            p = train.to_price(train.predict_torch(model, Xte),
                               data["y_scaler"], close_te)
            seed_preds[name].append(p)
            recs[name] = {"name": name, "n_params": train.count_parameters(model),
                          "train_seconds": seconds}
            if name == "GRN":
                grn_state = {k: v.detach().clone()
                             for k, v in model.stack.state_dict().items()}
        for name in hyb:                        # Hybrid-GRN-MLP, Hybrid-GRN-LSTM
            model = hyb[name]()
            if grn_state is not None:
                model.grn_stack.load_state_dict(grn_state)  # A1 warm start
            model, _, seconds = train.train_torch(
                f"{name}_f{tag}_s{seed}", model, Xfit, yfit, Xval, yval,
                train.LR, results_dir=None, seed=seed,
                freeze_modules=(model.grn_stack,),
                freeze_epochs=HYBRID_FREEZE_EPOCHS,
                group_lr=((model.grn_stack, 1e-4),))
            p = train.to_price(train.predict_torch(model, Xte),
                               data["y_scaler"], close_te)
            seed_preds[name].append(p)
            recs[name] = {"name": name, "n_params": train.count_parameters(model),
                          "train_seconds": seconds}

    return [(recs[name], np.mean(seed_preds[name], axis=0))
            for name in list(base) + list(hyb)]


# ---------------------------------------------------------------------------
# Main loop: 10 folds x 4 experiments x 8 models
# ---------------------------------------------------------------------------
def run_walkforward(df: pd.DataFrame, results_dir: Path = WF_DIR,
                    n_folds: int = N_FOLDS):
    """Expanding-window walk-forward over all experiments and models."""
    results_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    all_metrics = []   # long table: exp, fold, model, metrics...
    dm_rows = []       # exp, fold, model, DM p vs Hybrid-GRN-MLP

    for k in range(1, n_folds + 1):
        end, n_train, n_fit = fold_bounds(n, k)
        print("\n" + "=" * 72)
        print(f"FOLD {k}/{n_folds}: rows [0:{end}]  train={n_train}  "
              f"test={end - n_train}")
        print("=" * 72)

        # ARIMA once per fold (price-only) — shared across experiments.
        arima_rec, arima_pred, arima_dates, arima_actual = run_fold_arima(
            df, end, n_train, n_fit)
        fold_preds = {}  # (exp, model) -> (dates, actual, pred)

        for exp_name, variables in EXPERIMENTS.items():
            print(f"\n--- fold {k} | {exp_name} ({len(variables)} vars) ---")
            features = lag_columns(variables)
            data = scale_fold(df, features, n_train)
            dates_te = df["Date"].iloc[n_train:end]
            actual = df[PRICE_TARGET].iloc[n_train:end].values

            # ARIMA (shared), trees, then ALL neural (base + hybrids) with
            # 3-seed averaging and hybrid GRN pretraining — same fold rows.
            preds = [("ARIMA", arima_pred)]
            for rec, p in run_fold_trees(df, features, data, end, n_train,
                                         n_fit, dates_te, actual):
                preds.append((rec["name"], p))
            for rec, p in run_fold_neural(df, data, end, n_train, n_fit,
                                          dates_te, actual,
                                          len(variables), k):
                preds.append((rec["name"], p))

            # Improvement D: per-fold simple average of the five neural
            # forecasts -> Ensemble-Avg (evaluated like every other model).
            member_preds = [p for name, p in preds
                            if name in evaluate.ENSEMBLE_MEMBERS]
            if len(member_preds) >= 2:
                preds.append((evaluate.ENSEMBLE_NAME,
                              np.mean(member_preds, axis=0)))

            # Per-model metrics for this fold + save predictions.
            exp_dir = results_dir / exp_name
            exp_dir.mkdir(parents=True, exist_ok=True)
            for model_name, p in preds:
                m = evaluate.compute_metrics(actual, p)
                m.update({"Experiment": exp_name, "fold": k,
                          "Model": model_name,
                          "n_train": n_train, "n_test": end - n_train})
                all_metrics.append(m)
                fold_preds[(exp_name, model_name)] = (dates_te, actual, p)
                pred_file = exp_dir / f"{model_name}_predictions.csv"
                pdf = pd.DataFrame({"fold": k, "Date": pd.to_datetime(
                    list(dates_te)).strftime("%Y-%m-%d"),
                    "actual": actual, "predicted": p})
                pdf.to_csv(pred_file, mode="a",
                           header=not pred_file.exists(), index=False)

            # DM test vs Hybrid-GRN-MLP for this fold.
            ref = dict(preds).get(evaluate.PROPOSED)
            if ref is not None:
                for model_name, p in preds:
                    if model_name == evaluate.PROPOSED:
                        continue
                    dm_rows.append({"Experiment": exp_name, "fold": k,
                                    "Model": model_name,
                                    "DM_p_vs_hybrid": evaluate.dm_pvalue(
                                        actual, p, ref)})

        print(f"[fold {k}] done. ARIMA order this fold: "
              f"{arima_rec['arima_order']}")

    # --- Per-experiment fold summary + RMSE pivot -------------------------
    metrics_df = pd.DataFrame(all_metrics)
    order = {m: i for i, m in enumerate(evaluate.MODEL_ORDER)}
    for exp_name in EXPERIMENTS:
        sub = metrics_df[metrics_df["Experiment"] == exp_name]
        exp_dir = results_dir / exp_name
        sub = sub.sort_values(["Model", "fold"],
                              key=lambda s: s.map(order) if s.name == "Model"
                              else s)
        sub.to_csv(exp_dir / "fold_summary.csv", index=False)
        pivot = sub.pivot(index="Model", columns="fold", values="RMSE")
        pivot = pivot.loc[[m for m in evaluate.MODEL_ORDER if m in pivot.index]]
        pivot["mean"] = pivot.mean(axis=1)
        pivot["std"] = pivot.std(axis=1)
        pivot.round(4).to_csv(exp_dir / "fold_rmse_pivot.csv")
        print(f"[wf] wrote {exp_dir / 'fold_summary.csv'} and fold_rmse_pivot.csv")

    # --- Global summary: mean +/- std per model x experiment --------------
    summary = (metrics_df
               .groupby(["Experiment", "Model"])[METRICS]
               .agg(["mean", "std"]))
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary["_o"] = summary["Model"].map(order)
    summary = summary.sort_values(["Experiment", "_o"]).drop(columns="_o")
    out = results_dir / "walkforward_summary.csv"
    summary.round(4).to_csv(out, index=False)
    print(f"[wf] wrote {out}")

    # --- DM test table -----------------------------------------------------
    if dm_rows:
        dm = pd.DataFrame(dm_rows)
        dm_out = results_dir / "walkforward_dm.csv"
        dm.round(4).to_csv(dm_out, index=False)
        print(f"[wf] wrote {dm_out}")

    return metrics_df, summary


if __name__ == "__main__":
    from .prepare_data import prepare
    df, _ = prepare()
    run_walkforward(df)

