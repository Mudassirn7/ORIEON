"""ORIEON — one command runs the full Hybrid GRN-MLP study:

    data preparation -> File 1 (baselines) -> File 2 (hybrids + DM test)
    -> figures

Experiments (Ablation Study Design; each variable expands to 6 lag columns):
    E1_Price     — gold only                  (1 variable  -> 6 lag columns)
    E2_Macro     — gold + 6 macro             (7 variables -> 42 columns)
    E3_Sentiment — gold + 8 sentiment         (9 variables -> 54 columns)
    E4_All       — all 15 variables           (15 variables -> 90 columns)

Models (protocol order):
    File 1 baselines: ARIMA (auto_arima), RandomForest, LightGBM, MLP, LSTM, GRN
    File 2 hybrids  : Hybrid-GRN-MLP, Hybrid-GRN-LSTM (proposed, learned gate)

Usage:
    python run_all.py            # poora pipeline
    python py1_base_models.py    # sirf baselines
    python py2_hybrid_models.py  # sirf hybrids + final summary (py1 ke baad)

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

import py1_base_models
import py2_hybrid_models
from src import make_figures, prepare_data, train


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
    print("ORIEON — Gold Price Prediction (Hybrid GRN-MLP, 4-experiment ablation)")
    print("=" * 72)

    print("\n[0/3] Cleaning previous outputs")
    _clean_outputs()

    print("\n[1/3] File 1 — baseline models")
    py1_base_models.main()

    print("\n[2/3] File 2 — hybrid models + final summary")
    py2_hybrid_models.main()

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
