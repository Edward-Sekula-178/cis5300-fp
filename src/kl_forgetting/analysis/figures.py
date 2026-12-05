"""Generate all 6 required figures solely from metrics.parquet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kl_forgetting.analysis.stats_tests import run_all_analyses

SIZE_COLORS: dict[str, str] = {
    "S1": "#1f77b4",
    "S2": "#ff7f0e",
    "S3": "#2ca02c",
    "S4": "#d62728",
    "S5": "#9467bd",
}

METHOD_MARKERS: dict[str, str] = {
    "M1": "o",
    "M2": "s",
    "M3": "^",
    "M4": "D",
}

METHOD_COLORS: dict[str, str] = {
    "M1": "#d62728",
    "M2": "#ff7f0e",
    "M3": "#1f77b4",
    "M4": "#2ca02c",
}


def generate_all_figures(
    metrics_df: pd.DataFrame,
    out_dir: str | Path = "analysis/figures",
    analyses: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Build all 6 required figures from metrics.parquet and return saved file paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = analyses if analyses is not None else run_all_analyses(metrics_df)
    wide = res["wide_df"]
    finals = wide[(wide["is_final"] == True) & wide["tier"].isin(["A", "A-rep", "B"])].copy()

    saved: dict[str, Path] = {}

    # Figure 1: Forgetting vs P1 KL (all final checkpoints, marker by method, colour by size)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    if "P1__kl_forward_per_token" in finals.columns and "eval__forgetting_mean_abs" in finals.columns:
        for (size, method), g in finals.groupby(["size", "method"]):
            ax.scatter(
                g["P1__kl_forward_per_token"],
                g["eval__forgetting_mean_abs"],
                c=SIZE_COLORS.get(size, "gray"),
                marker=METHOD_MARKERS.get(method, "o"),
                s=65,
                alpha=0.85,
                label=f"{size}-{method}",
            )
    ax.set_xscale("log")
    ax.set_xlabel("P1 Forward KL (nats / token)")
    ax.set_ylabel("Mean Forgetting (abs. accuracy drop)")
    ax.set_title("Forgetting vs. P1 KL Across Scale and Method (Final Checkpoints)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=4, loc="best")
    p1 = out / "fig1_rl_razor_p1.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved["fig1_rl_razor_p1"] = p1

    # Figure 2: Same, one panel per probe set (P1-P4)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharey=True)
    probe_cols = [
        ("P1", "P1__kl_forward_per_token"),
        ("P2", "P2__kl_teacher_forced_per_token"),
        ("P3", "P3__kl_forward_per_token"),
        ("P4", "P4__kl_forward_per_token"),
    ]
    for ax, (pname, col) in zip(axes.ravel(), probe_cols):
        if col in finals.columns and "eval__forgetting_mean_abs" in finals.columns:
            for (size, method), g in finals.groupby(["size", "method"]):
                ax.scatter(
                    g[col],
                    g["eval__forgetting_mean_abs"],
                    c=SIZE_COLORS.get(size, "gray"),
                    marker=METHOD_MARKERS.get(method, "o"),
                    s=50,
                    alpha=0.85,
                )
        ax.set_xscale("log")
        ax.set_title(f"Probe {pname}")
        ax.set_xlabel(f"{pname} KL (nats / token)")
        ax.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Mean Forgetting (abs. drop)")
    axes[1, 0].set_ylabel("Mean Forgetting (abs. drop)")
    fig.suptitle("Forgetting vs. KL Across Probe Distributions (P1–P4)")
    p2 = out / "fig2_probes_p1_p4.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    saved["fig2_probes_p1_p4"] = p2

    # Figure 3: Forgetting by method at each matched-KL target, one panel per size
    msum = res["matched_kl_summary"]
    sizes = sorted(msum["size"].unique().tolist()) if not msum.empty else ["S1"]
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 4.5), sharey=True)
    if len(sizes) == 1:
        axes = [axes]
    for ax, size in zip(axes, sizes):
        if not msum.empty:
            sdf = msum[msum["size"] == size]
            for method, mdf in sdf.groupby("method"):
                mdf = mdf.sort_values("target_percentile")
                yerr_lo = np.maximum(0.0, mdf["forgetting_mean"] - mdf["ci_low"])
                yerr_hi = np.maximum(0.0, mdf["ci_high"] - mdf["forgetting_mean"])
                ax.errorbar(
                    mdf["target_percentile"],
                    mdf["forgetting_mean"],
                    yerr=[yerr_lo, yerr_hi],
                    marker=METHOD_MARKERS.get(method, "o"),
                    color=METHOD_COLORS.get(method, "black"),
                    capsize=3,
                    label=method,
                )
        ax.set_title(f"Size {size}")
        ax.set_xlabel("Matched P1 KL Percentile")
        ax.set_xticks([20, 40, 60, 80])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean Forgetting (abs. drop)")
    fig.suptitle("Forgetting by Method at Matched P1 KL Targets (H3)")
    p3 = out / "fig3_matched_kl.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    saved["fig3_matched_kl"] = p3

    # Figure 4: Token-level vs answer-level KL, coloured by method
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    if "P1__kl_forward_per_token" in finals.columns and "P1__answer_kl_forward" in finals.columns:
        for method, g in finals.groupby("method"):
            ax.scatter(
                g["P1__kl_forward_per_token"],
                g["P1__answer_kl_forward"],
                c=METHOD_COLORS.get(method, "gray"),
                marker=METHOD_MARKERS.get(method, "o"),
                s=65,
                alpha=0.85,
                label=method,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Token-Level Forward KL on P1 (nats / token)")
    ax.set_ylabel("Answer-Level KL on P1 (nats)")
    ax.set_title("Token-Level vs. Answer-Level KL by Method (H5)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p4 = out / "fig4_token_vs_answer_kl.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    saved["fig4_token_vs_answer_kl"] = p4

    # Figure 5: Fisher-weighted distance vs measured KL on P3, with identity line
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    if "P3__fisher_distance" in finals.columns and "P3__kl_forward_per_token" in finals.columns:
        xs = finals["P3__kl_forward_per_token"].dropna()
        ys = finals["P3__fisher_distance"].dropna()
        for method, g in finals.groupby("method"):
            ax.scatter(
                g["P3__kl_forward_per_token"],
                g["P3__fisher_distance"],
                c=METHOD_COLORS.get(method, "gray"),
                marker=METHOD_MARKERS.get(method, "o"),
                s=65,
                alpha=0.85,
                label=method,
            )
        if not xs.empty and not ys.empty:
            lo = max(min(xs.min(), ys.min()), 1e-6)
            hi = max(xs.max(), ys.max())
            grid = np.geomspace(lo, hi, 100)
            ax.plot(grid, grid, linestyle="--", color="black", linewidth=1.2, label="y = x (identity)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Measured Forward KL on P3")
    ax.set_ylabel(r"Fisher-Weighted Distance $\frac{1}{2}\Delta\theta^\top F_{P3}\Delta\theta$")
    ax.set_title("Fisher-Weighted Parameter Distance vs. Measured KL on P3 (H6)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p5 = out / "fig5_fisher_vs_kl_p3.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    saved["fig5_fisher_vs_kl_p3"] = p5

    # Figure 6: Predictor comparison — LORO R^2 with bootstrap intervals
    ranking = res["predictor_ranking"]
    fig, ax = plt.subplots(figsize=(9.0, max(4.5, 0.38 * max(len(ranking), 3))))
    if not ranking.empty:
        r_plot = ranking.iloc[::-1].reset_index(drop=True)
        y_pos = np.arange(len(r_plot))
        x_vals = r_plot["loro_r2"].to_numpy(dtype=np.float64)
        err_lo = np.maximum(0.0, x_vals - r_plot["loro_r2_ci_low"].to_numpy(dtype=np.float64))
        err_hi = np.maximum(0.0, r_plot["loro_r2_ci_high"].to_numpy(dtype=np.float64) - x_vals)
        ax.barh(y_pos, x_vals, xerr=[err_lo, err_hi], color="#2b6cb0", alpha=0.85, capsize=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(r_plot["predictor_label"], fontsize=8.5)
    ax.set_xlabel("Leave-One-Run-Out $R^2$ (95% Bootstrap CI)")
    ax.set_title("Predictor Comparison for Mean Forgetting (H5, H6)")
    ax.grid(True, axis="x", alpha=0.3)
    p6 = out / "fig6_predictor_comparison.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=200)
    plt.close(fig)
    saved["fig6_predictor_comparison"] = p6

    # Figure 7 (Analysis 5 / H4): Scale collapse — per-token KL, summed KL, and KL / H(pi0)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
    if "P1__kl_forward_per_token" in finals.columns and "P1__entropy_pi0" in finals.columns:
        finals["P1__kl_norm_entropy"] = finals["P1__kl_forward_per_token"] / np.maximum(
            finals["P1__entropy_pi0"], 1e-8
        )
    h4_panels = [
        ("Per-token KL", "P1__kl_forward_per_token"),
        ("Summed KL", "P1__kl_forward_sum"),
        (r"Entropy-Normalised KL / $H(\pi_0)$", "P1__kl_norm_entropy"),
    ]
    for ax, (title, col) in zip(axes, h4_panels):
        if col in finals.columns and "eval__forgetting_mean_abs" in finals.columns:
            for size, g in finals.groupby("size"):
                ax.scatter(
                    g[col],
                    g["eval__forgetting_mean_abs"],
                    c=SIZE_COLORS.get(size, "gray"),
                    s=55,
                    alpha=0.85,
                    label=size,
                )
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean Forgetting (abs. drop)")
    fig.suptitle("Scale Collapse Across Model Sizes (H4)")
    p7 = out / "fig7_scale_collapse_h4.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=200)
    plt.close(fig)
    saved["fig7_scale_collapse_h4"] = p7

    return saved
