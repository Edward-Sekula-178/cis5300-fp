#!/usr/bin/env python3
"""Step 6: Rebuild every table, all 6 figures, and REPORT.md solely from metrics.parquet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from kl_forgetting.analysis.figures import generate_all_figures
from kl_forgetting.analysis.report import build_report_markdown
from kl_forgetting.analysis.stats_tests import run_all_analyses


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full analysis pipeline from metrics.parquet.")
    parser.add_argument("--metrics", default="metrics.parquet")
    parser.add_argument("--figures-dir", default="analysis/figures")
    parser.add_argument("--tables-dir", default="analysis/tables")
    parser.add_argument("--report-out", default="REPORT.md")
    parser.add_argument("--budget-estimate", default=None, help="Optional budget_estimate.json to log deviations")
    args = parser.parse_args()

    deviations: list[str] = []
    if args.budget_estimate and Path(args.budget_estimate).exists():
        bmeta = json.loads(Path(args.budget_estimate).read_text(encoding="utf-8"))
        cut = int(bmeta.get("budget_cut_level", 0))
        if cut > 0:
            deviations.append(
                f"Applied reduced-GPU budget cut level {cut} ({bmeta.get('num_runs')} total runs, "
                f"{bmeta.get('total_gpu_hours')} est. GPU-hours; Tier A-rep retained)."
            )

    metrics_df = pd.read_parquet(args.metrics)
    analyses = run_all_analyses(metrics_df)

    tables_dir = Path(args.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    for key in (
        "primary_ab",
        "primary_c",
        "matched_kl_checkpoints",
        "matched_kl_summary",
        "pinsker_endogeneity",
        "predictor_ranking",
    ):
        df = analyses[key]
        if isinstance(df, pd.DataFrame) and not df.empty:
            df.to_csv(tables_dir / f"{key}.csv", index=False)

    if isinstance(analyses["scale_h4"], pd.DataFrame) and not analyses["scale_h4"].empty:
        analyses["scale_h4"].drop(columns=["slopes_by_size"], errors="ignore").to_csv(
            tables_dir / "scale_h4.csv", index=False
        )

    summary_json = {
        "trajectories": analyses["trajectories"],
        "low_rank_tier_d": analyses["low_rank_tier_d"],
    }
    (tables_dir / "summary_models.json").write_text(
        json.dumps(summary_json, indent=2) + "\n", encoding="utf-8"
    )

    fig_paths = generate_all_figures(metrics_df, out_dir=args.figures_dir, analyses=analyses)
    report_path = build_report_markdown(
        analyses, fig_paths, deviations=deviations or None, out_path=args.report_out
    )

    print(f"Saved tables to {tables_dir}")
    print(f"Saved {len(fig_paths)} figures to {args.figures_dir}")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
