"""End-to-end test: synthetic metrics.parquet -> H1-H6 tests, all 6 figures, and REPORT.md."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from kl_forgetting.analysis.figures import generate_all_figures
from kl_forgetting.analysis.report import build_report_markdown
from kl_forgetting.analysis.stats_tests import run_all_analyses
from kl_forgetting.config import build_run_grid
from kl_forgetting.measurement.runner import make_metric_row


def _make_synthetic_metrics_parquet(path: Path) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    size_entropy = {"S1": 2.4, "S2": 2.0, "S3": 1.6, "S4": 1.3, "S5": 1.1}
    method_kl_mult = {"M1": 3.5, "M2": 1.2, "M3": 1.8, "M4": 0.6}
    lr_mult = {"low": 0.5, "mid": 1.0, "high": 2.2}

    for run in build_run_grid():
        if not run.include_in_analysis:
            continue
        ent0 = size_entropy[run.size]
        grad_align = float(rng.uniform(-0.2, 0.3))
        for step in run.checkpoint_steps:
            frac = step / float(run.total_steps)
            if step == 0:
                rows.append(make_metric_row(run, 0, "P3", "grad_alignment_global", grad_align))
                continue

            p1_kl = max(
                1e-4,
                0.04 * frac * method_kl_mult[run.method] * lr_mult[run.lr_code] * ent0 * float(rng.uniform(0.85, 1.15)),
            )
            p2_kl = p1_kl * float(rng.uniform(0.7, 1.1))
            p3_kl = p1_kl * float(rng.uniform(0.9, 1.3))
            p4_kl = p1_kl * float(rng.uniform(0.8, 1.2))
            p1_ans_kl = p1_kl * 2.1 * float(rng.uniform(0.85, 1.15))
            p3_ans_kl = p3_kl * 1.9 * float(rng.uniform(0.85, 1.15))
            p3_tv = float(min(0.95, 0.7 * np.sqrt(0.5 * p3_ans_kl)))
            fisher_p3 = p3_kl * float(rng.uniform(0.85, 1.15))
            fisher_p2 = p2_kl * float(rng.uniform(0.85, 1.15))

            # True forgetting depends strongly on KL / H(pi0) -> tests H1 & H4
            forgetting = max(
                0.005,
                0.28 + 0.045 * np.log(p1_kl / ent0 + 0.01) + float(rng.normal(0.0, 0.008)),
            )
            mmlu_drop = max(0.0, min(p3_tv * 0.6, forgetting * 1.05))
            arc_drop = max(0.0, min(p3_tv * 0.55, forgetting * 0.95))

            metrics = [
                ("P1", "kl_forward_per_token", p1_kl),
                ("P1", "kl_forward_sum", p1_kl * 120.0),
                ("P1", "kl_reverse_per_token", p1_kl * 0.95),
                ("P1", "answer_kl_forward", p1_ans_kl),
                ("P1", "answer_tv", float(min(0.95, 0.7 * np.sqrt(0.5 * p1_ans_kl)))),
                ("P1", "entropy_pi0", ent0),
                ("P2", "kl_teacher_forced_per_token", p2_kl),
                ("P2", "fisher_distance", fisher_p2),
                ("P2", "cka_mean", float(max(0.2, 1.0 - 0.8 * p2_kl))),
                ("P3", "kl_forward_per_token", p3_kl),
                ("P3", "kl_reverse_per_token", p3_kl * 0.92),
                ("P3", "answer_kl_forward", p3_ans_kl),
                ("P3", "answer_tv", p3_tv),
                ("P3", "fisher_distance", fisher_p3),
                ("P4", "kl_forward_per_token", p4_kl),
                ("P4", "kl_reverse_per_token", p4_kl * 0.93),
                ("weights", "weight_rel_frobenius_global", 0.01 * np.sqrt(p1_kl)),
                ("weights", "weight_stable_rank_mean", 12.0 + 4.0 * p1_kl),
                ("eval", "forgetting_mean_abs", forgetting),
                ("eval", "forgetting_abs_mmlu_0shot", mmlu_drop),
                ("eval", "forgetting_abs_arc_challenge", arc_drop),
            ]
            for probe, mname, val in metrics:
                rows.append(make_metric_row(run, step, probe, mname, val))

    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return df


def test_end_to_end_analysis_figures_and_report(tmp_path: Path) -> None:
    parquet_path = tmp_path / "metrics.parquet"
    _make_synthetic_metrics_parquet(parquet_path)

    loaded = pd.read_parquet(parquet_path)
    analyses = run_all_analyses(loaded)

    # H1: P1 forward KL should show strong positive correlation & LORO R^2
    p_ab = analyses["primary_ab"]
    h1_row = p_ab[
        (p_ab["predictor"] == "P1__kl_forward_per_token")
        & (p_ab["target"] == "eval__forgetting_mean_abs")
    ].iloc[0]
    assert h1_row["spearman_rho"] > 0.75
    assert h1_row["loro_r2"] > 0.60

    # H2: Pinsker bound utilization should be strictly <= 1.0
    pinsker = analyses["pinsker_endogeneity"]
    assert not pinsker.empty
    assert (pinsker["mean_pinsker_utilization"] <= 1.0).all()

    # H3: Matched KL cells should be populated
    assert not analyses["matched_kl_summary"].empty

    # H4: Scale normalization test returns all 3 normalizations
    assert set(analyses["scale_h4"]["normalization"]) == {
        "per_token_kl",
        "summed_kl",
        "kl_over_entropy_pi0",
    }

    # H5 & H6: Predictor ranking table populated
    assert len(analyses["predictor_ranking"]) >= 10

    # Tier D: Low-rank LoRA shift test runs cleanly
    assert analyses["low_rank_tier_d"]["n_lora"] == 8

    # All 6 required figures + H4 scale collapse figure created & non-empty
    figs = generate_all_figures(loaded, out_dir=tmp_path / "figures", analyses=analyses)
    assert len(figs) == 7
    for fpath in figs.values():
        assert fpath.exists() and fpath.stat().st_size > 1000

    # REPORT.md generated with all hypothesis sections
    report_path = build_report_markdown(analyses, figs, out_path=tmp_path / "REPORT.md")
    text = report_path.read_text(encoding="utf-8")
    for heading in ("## H1", "## H2", "## H3", "## H4", "## H5", "## H6", "## Tier D"):
        assert heading in text
