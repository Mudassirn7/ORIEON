"""ORIEON File 1 — BASELINE models (run this first).

Order per experiment (protocol):
    1. Auto ARIMA   (run ONCE in E1, copied to E2/E3/E4 — price-only model)
    2. RandomForest (raw values; scaling not needed)
    3. LightGBM     (raw values; scaling not needed)
    4. MLP          (scaled)
    5. LSTM         (scaled)
    6. GRN          (scaled; last because the hybrids build on it)

Saves per experiment (results/<exp>/):
    <model>_test_predictions.csv, <model>_history.json, <model>.pt
    scalers.joblib          <- x_scaler/y_scaler for File 2 (same scaling)
    base_records.json       <- n_params / train_seconds for File 2's summary

Usage:
    python py1_base_models.py
"""

from __future__ import annotations

import json
import time

from src import evaluate, prepare_data, train


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("ORIEON File 1 — baseline models (ARIMA, RF, LightGBM, MLP, LSTM, GRN)")
    print("=" * 72)

    df, _ = prepare_data.prepare()

    arima_record = None
    first_exp_dir = None

    for exp_name, variables in prepare_data.EXPERIMENTS.items():
        print("\n" + "-" * 72)
        print(f"EXPERIMENT {exp_name}: {len(variables)} variables")
        print("-" * 72)
        exp_dir = train.RESULTS_DIR / exp_name
        ctx = train.experiment_context(df, variables)

        # 1. Auto ARIMA — price-only, so run once and copy to the rest.
        if arima_record is None:
            arima_record, _ = train.run_auto_arima(
                df, ctx["n_train"], ctx["n_fit"], exp_dir)
            first_exp_dir = exp_dir
        else:
            train.copy_arima_predictions(first_exp_dir, exp_dir)
            print(f"[ARIMA] copied from {first_exp_dir.name} "
                  f"(order={arima_record['arima_order']})")

        # 2-3. Tree benchmarks (raw values).
        tree_records = train.train_trees(ctx, exp_dir)

        # 4-6. Neural baselines (scaled values) — MLP, LSTM, GRN.
        neural_records = train.train_neural(ctx, train.base_neural_registry,
                                            exp_dir)

        # Save fitted scalers so File 2 uses the SAME scaling.
        train.save_scalers(ctx["data"], exp_dir)

        # Save base records so File 2 can build the combined summary.
        records = [arima_record] + tree_records + neural_records
        with open(exp_dir / "base_records.json", "w") as f:
            json.dump(records, f, indent=2)
        print(f"[py1] {exp_name}: saved {len(records)} baseline records")

    print(f"\nFile 1 done in {(time.perf_counter() - t0) / 60:.1f} minutes.")
    print("Ab File 2 chalao:  python py2_hybrid_models.py")


if __name__ == "__main__":
    main()
