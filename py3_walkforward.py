"""ORIEON File 3 — 10-fold expanding-window (walk-forward) validation.

Sir's protocol: fold k uses the first k*10% of the data; inside it a
chronological 80/20 train/test split. Fold 10 == the original split.
Rules: fresh model per fold, scalers refit per fold (train rows only),
validation from inside the train part, no shuffling, auto_arima re-run per
fold, same folds for all 8 models.

NOTE: slow (10 folds x 4 experiments x 8 base/hybrid models + Ensemble-Avg;
auto_arima is the slow part). On Colab run it in its own cell, GPU on.

Usage:
    python py3_walkforward.py

Outputs in results/walkforward/:
    <exp>/<model>_predictions.csv, <exp>/fold_summary.csv,
    <exp>/fold_rmse_pivot.csv, walkforward_summary.csv, walkforward_dm.csv
"""

from __future__ import annotations

import time

from src import prepare_data
from src.walkforward import run_walkforward


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("ORIEON File 3 — 10-fold expanding-window walk-forward validation")
    print("=" * 72)
    df, _ = prepare_data.prepare()
    run_walkforward(df)
    print(f"\nWalk-forward done in {(time.perf_counter() - t0) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
