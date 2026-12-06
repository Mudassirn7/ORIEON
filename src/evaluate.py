"""ORIEON evaluation — Hybrid GRN-MLP project.

Metrics are always computed from the saved prediction arrays
(results/<exp>/<ModelName>_test_predictions.csv), on the original price scale.

Metrics: MAE, MSE, RMSE, R^2, MAPE, plus a Diebold–Mariano test of every
model against the proposed hybrid (p < 0.05 = the difference is
statistically significant).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

# Fixed protocol order for all results tables (comparison asaan ho).
# File 1 (baselines) first, then File 2 (hybrids), then the ensemble.
MODEL_ORDER = ["ARIMA", "RandomForest", "LightGBM", "MLP", "LSTM", "GRN",
               "Hybrid-GRN-MLP", "Hybrid-GRN-LSTM", "Ensemble-Avg"]

PROPOSED = "Hybrid-GRN-MLP"

# Improvement D: simple average of the five neural models' forecasts.
# Ensembles usually beat every single member; only members whose saved
# prediction file exists are included.
ENSEMBLE_MEMBERS = ["MLP", "LSTM", "GRN", "Hybrid-GRN-MLP", "Hybrid-GRN-LSTM"]
ENSEMBLE_NAME = "Ensemble-Avg"


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """MAE, MSE, RMSE, R^2, MAPE (division-by-zero guarded), n."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = predicted - actual
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    nz = np.abs(actual) > 1e-12
    mape = float(np.mean(np.abs(err[nz] / actual[nz])) * 100) if nz.any() else float("nan")
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MAPE": mape,
            "n": int(len(actual))}


def dm_pvalue(actual: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Diebold–Mariano test on squared errors (two-sided, normal approx).
    Returns the p-value; NaN when predictions are identical."""
    d = (actual - pred_a) ** 2 - (actual - pred_b) ** 2
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return float("nan")
    sd = float(d.std(ddof=1))
    if sd == 0:
        return float("nan")
    dm = float(d.mean() / (sd / math.sqrt(n)))
    return 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(dm) / math.sqrt(2.0))))


def save_predictions(name: str, dates, actual, predicted,
                     results_dir: Path = RESULTS_DIR) -> Path:
    """Save results/<ModelName>_test_predictions.csv (Date, actual, predicted)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{name}_test_predictions.csv"
    dates = pd.Series(pd.to_datetime(list(dates))).dt.strftime("%Y-%m-%d")
    pd.DataFrame({
        "Date": dates,
        "actual": np.asarray(actual, dtype=float),
        "predicted": np.asarray(predicted, dtype=float),
    }).to_csv(out, index=False)
    return out


def build_ensemble(results_dir: Path = RESULTS_DIR) -> bool:
    """Average the saved predictions of ENSEMBLE_MEMBERS (those present)
    into Ensemble-Avg_test_predictions.csv. Returns True if written."""
    frames = []
    for name in ENSEMBLE_MEMBERS:
        csv = results_dir / f"{name}_test_predictions.csv"
        if csv.exists():
            df = pd.read_csv(csv)[["Date", "predicted"]].rename(
                columns={"predicted": name})
            frames.append(df)
    if len(frames) < 2:
        return False
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on="Date", how="inner")
    member_cols = [c for c in merged.columns if c != "Date"]
    merged["predicted"] = merged[member_cols].mean(axis=1)
    # actual values are identical across member files — take them from the
    # first member so metrics stay on the same footing.
    ref = pd.read_csv(
        results_dir / f"{member_cols[0]}_test_predictions.csv")[["Date", "actual"]]
    merged = merged.merge(ref, on="Date", how="left")
    merged[["Date", "actual", "predicted"]].to_csv(
        results_dir / f"{ENSEMBLE_NAME}_test_predictions.csv", index=False)
    print(f"[evaluate] ensemble of {member_cols} -> "
          f"{ENSEMBLE_NAME}_test_predictions.csv")
    return True


def load_saved_metrics(results_dir: Path = RESULTS_DIR) -> dict:
    """Recompute metrics from the saved CSVs (metrics always come from the
    saved arrays, per protocol)."""
    metrics = {}
    for csv in sorted(results_dir.glob("*_test_predictions.csv")):
        name = csv.name.replace("_test_predictions.csv", "")
        df = pd.read_csv(csv)
        metrics[name] = compute_metrics(df["actual"].values,
                                        df["predicted"].values)
    return metrics


def _dm_vs_proposed(results_dir: Path) -> dict:
    """DM p-value of every model vs the proposed hybrid (saved arrays)."""
    ref = results_dir / f"{PROPOSED}_test_predictions.csv"
    if not ref.exists():
        return {}
    rp = pd.read_csv(ref)
    out = {}
    for csv in sorted(results_dir.glob("*_test_predictions.csv")):
        name = csv.name.replace("_test_predictions.csv", "")
        if name == PROPOSED:
            continue
        df = pd.read_csv(csv)
        out[name] = dm_pvalue(df["actual"].values, df["predicted"].values,
                              rp["predicted"].values)
    return out


def summarize(records: list[dict], results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Combined results table in the fixed protocol MODEL_ORDER, with
    parameter counts, training seconds and the DM p-value vs the proposed
    hybrid. `records` carry name/n_params/train_seconds; metrics are
    recomputed from the saved prediction files. Improvement D: the
    Ensemble-Avg prediction file is (re)built here from the members' saved
    files, so it always appears as the last row."""
    build_ensemble(results_dir)
    metrics = load_saved_metrics(results_dir)
    dm = _dm_vs_proposed(results_dir)
    names = {rec["name"] for rec in records}
    records = list(records)
    if ENSEMBLE_NAME in metrics and ENSEMBLE_NAME not in names:
        records.append({"name": ENSEMBLE_NAME, "n_params": None,
                        "train_seconds": None})
    rows = []
    for rec in records:
        ts = rec.get("train_seconds")
        ts = float("nan") if ts is None else round(float(ts), 2)
        row = {"Model": rec["name"],
               "n_params": rec.get("n_params"),
               "train_seconds": ts,
               "ARIMA_order": rec.get("arima_order")}
        row.update(metrics[rec["name"]])
        p = dm.get(rec["name"])
        row["DM_p_vs_hybrid"] = round(p, 4) if p is not None and math.isfinite(p) else None
        rows.append(row)
    table = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    table["_o"] = table["Model"].map(lambda m: order.get(m, len(order)))
    table = table.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    out = results_dir / "test_results.csv"
    table.to_csv(out, index=False)
    print("[evaluate] wrote", out)
    print(table.to_string(index=False))
    return table


def resummarize(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Rebuild results/test_results.csv from the saved prediction files alone
    (re-uses n_params / train_seconds from an existing summary if present)."""
    metrics = load_saved_metrics(results_dir)
    old = {}
    old_path = results_dir / "test_results.csv"
    if old_path.exists():
        prev = pd.read_csv(old_path)
        cols = [c for c in ("n_params", "train_seconds", "ARIMA_order")
                if c in prev.columns]
        old = prev.set_index("Model")[cols].to_dict("index")
    records = [{"name": n,
                "n_params": old.get(n, {}).get("n_params"),
                "train_seconds": old.get(n, {}).get("train_seconds"),
                "arima_order": old.get(n, {}).get("ARIMA_order")}
               for n in metrics]
    return summarize(records, results_dir)


if __name__ == "__main__":
    resummarize()
