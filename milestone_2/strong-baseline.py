#!/usr/bin/env python3
"""strong-baseline.py -- RL's Razor predictor for the "predict forgetting" task.

Predict each run's forgetting from the KL divergence between the fine-tuned model
and the base model on new-task prompts (probe set P1), as proposed in RL's Razor
(Shenfeld, Pari & Agrawal, 2025). The fit is the one used in this repo's analysis
(src/kl_forgetting/analysis/stats_tests.py, evaluate_predictor_cv):

    forgetting  ~  intercept  +  slope * log(KL)  +  one offset per model size

Predictions are leave-one-run-out: the line is fit on all other runs, then applied
to the held-out run.

Example:
    python milestone_2/strong-baseline.py --metrics metrics.parquet --out strong_baseline_pred.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

MAIN_STUDY_TIERS = ["A", "A-rep", "B"]  # the tiers (groups of runs) in the main study

# Which KL measurement to use, as (probe, metric_name) in metrics.parquet:
# per-token KL(pi || pi0) on P1 prompts, with responses sampled from the fine-tuned model pi.
KL_PROBE = "P1"
KL_METRIC_NAME = "kl_forward_per_token"

LOG_FLOOR = 1e-12  # KL values are clipped to at least this before taking the log (same as the repo)


def select_final_metric(all_metric_rows: pd.DataFrame, probe: str, metric_name: str, new_column_name: str) -> pd.DataFrame:
    """Pull one metric at each run's final checkpoint out of the tidy metrics table."""
    is_wanted_row = (
        (all_metric_rows["probe"] == probe)
        & (all_metric_rows["metric_name"] == metric_name)
        & (all_metric_rows["is_final"] == True)  # noqa: E712
        & (all_metric_rows["tier"].isin(MAIN_STUDY_TIERS))
    )
    selected = all_metric_rows.loc[is_wanted_row, ["run_id", "size", "value"]]
    return selected.rename(columns={"value": new_column_name})


def build_design_matrix(log_kl: np.ndarray, model_sizes: pd.Series) -> np.ndarray:
    """Build the regression inputs: one row per run, columns [1, log KL, size indicators...].

    The column of ones is the intercept. Each size indicator is 1.0 if the run used that
    model size and 0.0 otherwise; the first size (alphabetically) is the reference and gets no column.
    """
    columns = [np.ones(len(log_kl)), log_kl]
    distinct_sizes = sorted(model_sizes.unique().tolist())  # e.g. ["S1", "S2", "S3"]
    for size_code in distinct_sizes[1:]:  # skip the reference size
        columns.append((model_sizes == size_code).to_numpy(dtype=np.float64))
    return np.column_stack(columns)  # glue the columns side by side into an (n_runs, n_features) matrix


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Leave-one-run-out log-KL regression baseline.")
    argument_parser.add_argument("--metrics", default="metrics.parquet", help="path to the repo's metrics.parquet")
    argument_parser.add_argument("--out", default="strong_baseline_pred.csv", help="where to write predictions")
    arguments = argument_parser.parse_args()

    all_metric_rows = pd.read_parquet(arguments.metrics)

    # forgetting_table: run_id, size, forgetting  (the regression target, y)
    forgetting_table = select_final_metric(all_metric_rows, "eval", "forgetting_mean_abs", "forgetting")
    # kl_table: run_id, kl  (the predictor, x)
    kl_table = select_final_metric(all_metric_rows, KL_PROBE, KL_METRIC_NAME, "kl")[["run_id", "kl"]]

    # Join target and predictor on run_id; drop any run missing either value.
    run_table = forgetting_table.merge(kl_table, on="run_id").dropna().reset_index(drop=True)

    # log_kl[i] = log(max(KL_i, floor)).  The log spreads out KL values that span several orders of magnitude.
    log_kl = np.log(np.maximum(run_table["kl"].to_numpy(dtype=np.float64), LOG_FLOOR))
    design_matrix = build_design_matrix(log_kl, run_table["size"])  # X
    gold_forgetting = run_table["forgetting"].to_numpy(dtype=np.float64)  # y

    number_of_runs = len(run_table)
    predicted_forgetting = np.empty(number_of_runs)  # will hold one held-out prediction per run

    for held_out_index in range(number_of_runs):
        # training_mask is True for every run except the held-out one.
        training_mask = np.arange(number_of_runs) != held_out_index

        # Ordinary least squares: find coefficients minimising squared error on the training runs.
        # np.linalg.lstsq returns several things; the first is the coefficient vector.
        coefficients, *_unused = np.linalg.lstsq(
            design_matrix[training_mask], gold_forgetting[training_mask], rcond=None
        )

        # Apply the fitted line to the held-out run ("@" is matrix/vector multiplication).
        predicted_forgetting[held_out_index] = design_matrix[held_out_index] @ coefficients

    run_table["predicted_forgetting"] = predicted_forgetting
    run_table[["run_id", "predicted_forgetting"]].to_csv(arguments.out, index=False)
    print(f"Wrote {number_of_runs} predictions to {arguments.out}")


if __name__ == "__main__":
    main()
