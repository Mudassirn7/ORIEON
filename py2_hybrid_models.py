"""ORIEON File 2 — HYBRID models (run AFTER py1_base_models.py).

Order per experiment (protocol):
    1. Hybrid-GRN-MLP  (first — it was the stable one)
    2. Hybrid-GRN-LSTM (second — it was the unstable one)

Uses the SAME scalers saved by File 1 (scalers.joblib), so baselines and
hybrids share identical scaling, rows and target.

At the end:
  - merges File 1 + File 2 predictions into results/<exp>/test_results.csv
  - runs the Diebold–Mariano test (every model vs Hybrid-GRN-MLP)
  - writes the single wide summary results/results_all_experiments.csv

Usage:
    python py2_hybrid_models.py
"""

from __future__ import annotations

import json
import time

import pandas as pd

from src import evaluate, prepare_data, train

METRICS = ["MAE", "MSE", "RMSE", "R2", "MAPE", "DM_p_vs_hybrid"]


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("ORIEON File 2 — hybrid models (Hybrid-GRN-MLP, Hybrid-GRN-LSTM)")
    print("=" * 72)

    df, _ = prepare_data.prepare()

    tables = []
    for exp_name, variables in prepare_data.EXPERIMENTS.items():
        print("\n" + "-" * 72)
        print(f"EXPERIMENT {exp_name}: {len(variables)} variables")
        print("-" * 72)
        exp_dir = train.RESULTS_DIR / exp_name

        # Same scaling as File 1 (fit on training rows only).
        scalers = train.load_scalers(exp_dir)
        ctx = train.experiment_context(df, variables)
        ctx["data"]["x_scaler"] = scalers["x_scaler"]
        ctx["data"]["y_scaler"] = scalers["y_scaler"]
        # Rebuild scaled matrices with File 1's scalers (identical result).
        ctx["data"]["X_scaled"] = scalers["x_scaler"].transform(
            df[ctx["features"]]).astype("float32")
        ctx["data"]["y_scaled"] = scalers["y_scaler"].transform(
            df[[prepare_data.DELTA_TARGET]]).astype("float32").ravel()

        # 1-2. Hybrids: Hybrid-GRN-MLP first, then Hybrid-GRN-LSTM.
        # Improvement A1+A2: GRN branch pretrained from File 1's GRN.pt,
        # frozen for 10 epochs, then fine-tuned at lr=1e-4.
        hybrid_records = train.train_hybrids(ctx, exp_dir)

        # Merge File 1 base records + hybrid records -> per-experiment table
        # with the DM test vs Hybrid-GRN-MLP.
        with open(exp_dir / "base_records.json") as f:
            base_records = json.load(f)
        table = evaluate.summarize(base_records + hybrid_records, exp_dir)
        table.insert(0, "Experiment", exp_name)
        tables.append(table)

    # --- Single wide summary CSV: rows = models (fixed protocol order),
    #     column blocks = one metrics group per experiment.
    wide = pd.DataFrame({"Model": evaluate.MODEL_ORDER})
    for exp_name, table in zip(prepare_data.EXPERIMENTS, tables):
        t = table.set_index("Model")
        for m in METRICS:
            wide[f"{exp_name}_{m}"] = wide["Model"].map(t[m]).round(4)
    out = train.RESULTS_DIR / "results_all_experiments.csv"
    wide.to_csv(out, index=False)
    print(f"\n[summary] wrote {out}")
    print(wide.to_string(index=False))

    print(f"\nFile 2 done in {(time.perf_counter() - t0) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
