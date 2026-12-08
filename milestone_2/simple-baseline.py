#!/usr/bin/env python3
"""simple-baseline.py -- mean-forgetting baseline for the "predict forgetting" task.

For each training run, predict its forgetting as the average forgetting of all the
OTHER runs (leave-one-run-out). The baseline looks at no property of the run itself.

Example:
    python milestone_2/simple-baseline.py --metrics metrics.parquet --out simple_baseline_pred.csv
"""

from __future__ import annotations

import argparse

import pandas as pd

# The tiers (groups of runs) that make up the main study in the repo.
MAIN_STUDY_TIERS = ["A", "A-rep", "B"]


def load_final_forgetting(metrics_path: str) -> pd.DataFrame:
    """Return one row per run: run_id and forgetting (mean benchmark drop at the final checkpoint)."""
    all_metric_rows = pd.read_parquet(metrics_path)  # tidy table: one row per (checkpoint, probe, metric)
    is_forgetting_row = (
        (all_metric_rows["probe"] == "eval")  # benchmark-evaluation metrics
        & (all_metric_rows["metric_name"] == "forgetting_mean_abs")  # the mean forgetting number
        & (all_metric_rows["is_final"] == True)  # noqa: E712  final checkpoint of each run
        & (all_metric_rows["tier"].isin(MAIN_STUDY_TIERS))  # main-study runs only
    )
    forgetting_table = all_metric_rows.loc[is_forgetting_row, ["run_id", "value"]]
    return forgetting_table.rename(columns={"value": "forgetting"}).reset_index(drop=True)


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Leave-one-run-out mean-forgetting baseline.")
    argument_parser.add_argument("--metrics", default="metrics.parquet", help="path to the repo's metrics.parquet")
    argument_parser.add_argument("--out", default="simple_baseline_pred.csv", help="where to write predictions")
    arguments = argument_parser.parse_args()

    forgetting_table = load_final_forgetting(arguments.metrics)

    number_of_runs = len(forgetting_table)  # n
    total_forgetting = forgetting_table["forgetting"].sum()  # sum of forgetting over all n runs

    # Leave-one-run-out mean: for run i, average the forgetting of the other n-1 runs.
    # (total - own value) / (n - 1) computes that for every row at once.
    forgetting_table["predicted_forgetting"] = (total_forgetting - forgetting_table["forgetting"]) / (
        number_of_runs - 1
    )

    # Write only the two columns score.py expects. index=False omits pandas' row numbers.
    forgetting_table[["run_id", "predicted_forgetting"]].to_csv(arguments.out, index=False)
    print(f"Wrote {number_of_runs} predictions to {arguments.out}")


if __name__ == "__main__":
    main()
