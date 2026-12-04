"""ORIEON — one command runs the full Hybrid GRN-MLP study:

    data preparation -> 4 ablation experiments x 8 models -> metrics -> figures

Experiments (Ablation Study Design; each variable expands to 6 lag columns):
    E1_Price     — gold only                  (1 variable  -> 6 lag columns)
    E2_Macro     — gold + 6 macro             (7 variables -> 42 columns)
    E3_Sentiment — gold + 8 sentiment         (9 variables -> 54 columns)
    E4_All       — all 15 variables           (15 variables -> 90 columns)

Models: LSTM, LightGBM, RandomForest, ARIMA, MLP, GRN (benchmarks)
        + Hybrid-GRN-LSTM, Hybrid-GRN-MLP (proposed hybrids, learned gate).

Usage:
    python run_all.py

Data files must be placed in data/ first:
    data/gold_clean.csv
    data/news_with_scores.csv

Outputs:
    results/results_all_experiments.csv   <- single experiment-wise wide table
    results/<exp>/test_results.csv        <- per-experiment table (with DM test)
    results/<exp>/*_test_predictions.csv  <- saved predictions
    figures/                              <- all plots (see src/make_figures.py)
"""

from __future__ import annotations

import shutil
import time

import pandas as pd

from src import evaluate, make_figures, prepare_data, train


def _clean_outputs() -> None:
    """Puraney runs ki sab files hatao — results/ aur figures/ hamesha sirf
    is run ke outputs rakhte hain (koi stale model file nahi rehti)."""
    for folder in (train.RESULTS_DIR, make_figures.FIGURES_DIR):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
    print("[run_all] cleaned results/ and figures/")


def main() -> None:
    t0 = time.perf_counter()

    print("=" * 72)
    print("ORIEON — Gold Price Prediction (GRN-MLP Ensemble, 4-experiment ablation)")
    print("=" * 72)

    print("\n[0/3] Cleaning previous outputs")
    _clean_outputs()

    print("\n[1/3] Data preparation")
    df, _ = prepare_data.prepare()

    print("\n[2/3] Experiments (4 feature modes x 5 models)")
    tables = []
    for exp_name, feats in prepare_data.EXPERIMENTS.items():
        print("\n" + "-" * 72)
        print(f"EXPERIMENT {exp_name}: {len(feats)} features -> {feats}")
        print("-" * 72)
        exp_dir = train.RESULTS_DIR / exp_name
        table = train.run_experiment(df, feats, results_dir=exp_dir)
        table.insert(0, "Experiment", exp_name)
        table.insert(1, "n_features", len(feats))
        tables.append(table)

    # --- Single wide summary CSV: rows = models (fixed protocol order),
    #     column blocks = one metrics group per experiment. Comparison easy.
    METRICS = ["MAE", "MSE", "RMSE", "R2", "MAPE", "DirAcc", "DM_p_vs_hybrid"]
    wide = pd.DataFrame({"Model": evaluate.MODEL_ORDER})
    for exp_name, table in zip(prepare_data.EXPERIMENTS, tables):
        t = table.set_index("Model")
        for m in METRICS:
            wide[f"{exp_name}_{m}"] = wide["Model"].map(t[m]).round(4)
    out = train.RESULTS_DIR / "results_all_experiments.csv"
    wide.to_csv(out, index=False)
    print(f"\n[summary] wrote {out}")
    print(wide.to_string(index=False))

    print("\n[3/3] Figures")
    make_figures.make_all()

    print(f"\nDone in {(time.perf_counter() - t0) / 60:.1f} minutes.")
    print("See results/results_all_experiments.csv and figures/.")

    # Honesty note: no model is selected as 'final' from the test table (no
    # test-based selection); all models in all experiments are reported
    # transparently.
    print("\nNOTE: no model is selected as 'final' from the test table; all "
          "models and all experiments are reported transparently.")


if __name__ == "__main__":
    main()
