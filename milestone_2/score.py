#!/usr/bin/env python3
"""score.py -- evaluation script for the "predict forgetting" task.

Input 1 (--pred): a system's output. A CSV with one row per training run:
    run_id,predicted_forgetting
Input 2 (--gold): the gold standard. Either
    * a CSV with columns  run_id,forgetting , or
    * the repo's metrics.parquet (the gold forgetting values are read out of it).

Output: the primary score, held-out R^2 (coefficient of determination), followed by
two secondary numbers (RMSE and Spearman rank correlation).

Example:
    python milestone_2/score.py --pred simple_baseline_pred.csv --gold metrics.parquet
"""

from __future__ import annotations  # lets us write type hints like "str | None" on Python 3.8/3.9

import argparse  # standard library: parses command-line flags such as --pred

import numpy as np  # numerical arrays
import pandas as pd  # tables (DataFrames)
from scipy import stats as scipy_stats  # provides the Spearman rank correlation

# The tiers (groups of runs) that make up the main study in the repo.
# Tier C (the math task) is analysed separately in REPORT.md, so it is not scored here.
MAIN_STUDY_TIERS = ["A", "A-rep", "B"]

# Name of the gold quantity inside metrics.parquet: the mean absolute benchmark drop.
GOLD_METRIC_NAME = "forgetting_mean_abs"


def load_gold_table(gold_path: str) -> pd.DataFrame:
    """Return a table with exactly two columns: run_id and forgetting (the gold value)."""
    if gold_path.endswith(".parquet"):
        # metrics.parquet is "tidy": one row per (checkpoint, probe, metric_name, value).
        all_metric_rows = pd.read_parquet(gold_path)

        # Build a True/False mask that keeps only the rows holding the gold value:
        #   - probe == "eval"            -> the row is a benchmark-evaluation metric
        #   - metric_name == GOLD_...    -> it is the mean forgetting number
        #   - is_final == True           -> it belongs to a run's final checkpoint
        #   - tier in MAIN_STUDY_TIERS   -> it belongs to the main study
        is_gold_row = (
            (all_metric_rows["probe"] == "eval")
            & (all_metric_rows["metric_name"] == GOLD_METRIC_NAME)
            & (all_metric_rows["is_final"] == True)  # noqa: E712  (explicit comparison handles missing values)
            & (all_metric_rows["tier"].isin(MAIN_STUDY_TIERS))
        )
        gold_table = all_metric_rows.loc[is_gold_row, ["run_id", "value"]]
        # .rename gives the column the same name the CSV format uses.
        return gold_table.rename(columns={"value": "forgetting"}).reset_index(drop=True)

    # Otherwise the gold file is already a CSV with run_id,forgetting.
    return pd.read_csv(gold_path)[["run_id", "forgetting"]]


def compute_scores(gold_forgetting: np.ndarray, predicted_forgetting: np.ndarray) -> dict[str, float]:
    """Compute R^2, RMSE and Spearman rho between gold and predicted forgetting.

    gold_forgetting:      array of measured forgetting, one entry per run (y_i)
    predicted_forgetting: array of the system's predictions, same order (y-hat_i)
    """
    # prediction_errors[i] = y_i - y-hat_i
    prediction_errors = gold_forgetting - predicted_forgetting

    # Sum of squared errors of the system: sum_i (y_i - y-hat_i)^2
    sum_squared_errors = float(np.sum(prediction_errors**2))

    # Total sum of squares: the squared error of always answering the gold mean.
    sum_squared_total = float(np.sum((gold_forgetting - gold_forgetting.mean()) ** 2))

    # R^2 = 1 - SSE / SST.  1 is perfect; 0 equals "always guess the gold mean"; below 0 is worse than that.
    r_squared = 1.0 - sum_squared_errors / sum_squared_total

    # RMSE = square root of the mean squared error, in the same units as forgetting (accuracy points / 100).
    root_mean_squared_error = float(np.sqrt(np.mean(prediction_errors**2)))

    # Spearman rho = correlation between the rank orderings of gold and predicted values.
    # spearmanr returns (rho, p_value); we keep only rho. It is "nan" if the predictions are all identical.
    spearman_rho, _unused_p_value = scipy_stats.spearmanr(predicted_forgetting, gold_forgetting)

    return {
        "r2": r_squared,
        "rmse": root_mean_squared_error,
        "spearman_rho": float(spearman_rho),
    }


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="Score forgetting predictions against gold forgetting.")
    argument_parser.add_argument("--pred", required=True, help="CSV with columns run_id,predicted_forgetting")
    argument_parser.add_argument("--gold", required=True, help="metrics.parquet, or CSV with columns run_id,forgetting")
    arguments = argument_parser.parse_args()

    prediction_table = pd.read_csv(arguments.pred)  # the system output
    gold_table = load_gold_table(arguments.gold)  # the gold standard

    # Join the two tables on run_id so that row i of gold and row i of predictions describe the same run.
    # how="left" keeps every gold run; a run the system skipped shows up with a missing prediction.
    merged_table = gold_table.merge(prediction_table, on="run_id", how="left")

    runs_without_prediction = merged_table.loc[merged_table["predicted_forgetting"].isna(), "run_id"].tolist()
    if runs_without_prediction:
        # Refuse to score an incomplete submission instead of silently dropping runs.
        raise SystemExit(f"Missing predictions for gold runs: {runs_without_prediction}")

    scores = compute_scores(
        gold_forgetting=merged_table["forgetting"].to_numpy(dtype=np.float64),
        predicted_forgetting=merged_table["predicted_forgetting"].to_numpy(dtype=np.float64),
    )

    print(f"n_runs: {len(merged_table)}")
    print(f"r2: {scores['r2']:.4f}")  # primary metric
    print(f"rmse: {scores['rmse']:.4f}")
    print(f"spearman_rho: {scores['spearman_rho']:.4f}")


if __name__ == "__main__":  # run main() only when this file is executed as a script
    main()
