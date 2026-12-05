"""Generate REPORT.md (one page/section per hypothesis H1-H6 + Tier D) from analysis outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def _fmt(val: Any, digits: int = 4) -> str:
    try:
        f = float(val)
        if pd.isna(f):
            return "N/A"
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a clean GitHub-flavored Markdown table without external deps."""
    if df.empty:
        return ""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [_fmt(row[c]) if isinstance(row[c], (float, int)) else str(row[c]) for c in df.columns]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


def build_report_markdown(
    analyses: dict[str, Any],
    figure_paths: dict[str, Path],
    deviations: list[str] | None = None,
    out_path: str | Path = "REPORT.md",
) -> Path:
    """Write REPORT.md with one dedicated section per hypothesis, figure links, and deviations."""
    dev_lines = (
        "\n".join(f"- {d}" for d in deviations)
        if deviations
        else "- None recorded; all runs executed per research brief specification."
    )

    p_ab: pd.DataFrame = analyses["primary_ab"]
    p_c: pd.DataFrame = analyses["primary_c"]
    traj: dict[str, Any] = analyses["trajectories"]
    msum: pd.DataFrame = analyses["matched_kl_summary"]
    pinsker: pd.DataFrame = analyses["pinsker_endogeneity"]
    scale: pd.DataFrame = analyses["scale_h4"]
    ranking: pd.DataFrame = analyses["predictor_ranking"]
    low_rank: dict[str, Any] = analyses["low_rank_tier_d"]

    def _lookup_primary(df: pd.DataFrame, pred: str, target: str = "eval__forgetting_mean_abs") -> dict[str, Any]:
        if df.empty:
            return {}
        sub = df[(df["predictor"] == pred) & (df["target"] == target)]
        return sub.iloc[0].to_dict() if not sub.empty else {}

    h1_ab = _lookup_primary(p_ab, "P1__kl_forward_per_token")
    h1_c = _lookup_primary(p_c, "P1__kl_forward_per_token")
    h2_p3 = _lookup_primary(p_ab, "P3__kl_forward_per_token")

    best_norm = "N/A"
    if not scale.empty:
        best_row = scale.sort_values("slope_std_across_sizes").iloc[0]
        best_norm = f"`{best_row['normalization']}` (slope SD = {_fmt(best_row['slope_std_across_sizes'])}, F-test p = {_fmt(best_row['slope_equality_p'])})"

    top_pred = "N/A"
    if not ranking.empty:
        r0 = ranking.iloc[0]
        top_pred = f"**{r0['predictor_label']}** (LORO $R^2$ = {_fmt(r0['loro_r2'])}, 95% CI [{_fmt(r0['loro_r2_ci_low'])}, {_fmt(r0['loro_r2_ci_high'])}])"

    sections = [
        "# Research Report: KL Divergence as a Predictor of Forgetting Across Scale\n",
        "## Deviations from Brief\n" + dev_lines + "\n",
        "---\n",
        "## H1 — Replication (Task-Prompt KL Predicts Forgetting)\n",
        (
            f"- **Tiers A & B (T1, final checkpoints, size FE):** P1 forward KL achieves Spearman $\\rho = {_fmt(h1_ab.get('spearman_rho'))}$, "
            f"in-sample $R^2 = {_fmt(h1_ab.get('r2_in_sample'))}$, LORO $R^2 = {_fmt(h1_ab.get('loro_r2'))}$ (RMSE = {_fmt(h1_ab.get('loro_rmse'))}), "
            f"LOMO $R^2 = {_fmt(h1_ab.get('lomo_r2'))}$.\n"
        ),
        (
            f"- **Tier C (T2 math replication anchor):** P1 forward KL achieves Spearman $\\rho = {_fmt(h1_c.get('spearman_rho'))}$, "
            f"LORO $R^2 = {_fmt(h1_c.get('loro_r2'))}$.\n"
        ),
        (
            f"- **Trajectory mixed model (controlling for $\\log(\\text{{step}})$ + random run intercept):** "
            f"partial $\\log(\\text{{KL}})$ coefficient = {_fmt(traj.get('kl_coef'))} ($p = {_fmt(traj.get('kl_pvalue'))}$, $n = {traj.get('n', 0)}$).\n"
        ),
        f"![Figure 1]({figure_paths.get('fig1_rl_razor_p1', '')})\n",
        "---\n",
        "## H2 — Endogeneity & Pinsker Slack on Evaluation-Family Prompts (P3)\n",
        f"- **P3 Forward KL predictive strength:** Spearman $\\rho = {_fmt(h2_p3.get('spearman_rho'))}$, LORO $R^2 = {_fmt(h2_p3.get('loro_r2'))}$.\n",
        "- **Pinsker inequality slack on P3** ($|\\Delta\\mathrm{acc}| \\le \\mathrm{TV} \\le \\sqrt{\\tfrac{1}{2}\\mathrm{KL}}$):\n",
        (_df_to_markdown(pinsker) if not pinsker.empty else "_No P3 answer-level KL rows available._") + "\n",
        f"![Figure 2]({figure_paths.get('fig2_probes_p1_p4', '')})\n",
        "---\n",
        "## H3 — Sufficiency of KL Across Methods at Matched KL\n",
        "- Cross-method forgetting comparison at per-size 20th/40th/60th/80th P1 KL percentiles (within $\\pm 10\\%$):\n",
        (_df_to_markdown(msum) if not msum.empty else "_No matched-KL cells qualified._") + "\n",
        f"![Figure 3]({figure_paths.get('fig3_matched_kl', '')})\n",
        "---\n",
        "## H4 — Scaling Across Model Sizes (0.6B–14B)\n",
        f"- **Normalization best collapsing slopes across sizes:** {best_norm}.\n",
        (_df_to_markdown(scale.drop(columns=["slopes_by_size"], errors="ignore")) if not scale.empty else "_Insufficient size coverage._") + "\n",
        f"![Figure 7]({figure_paths.get('fig7_scale_collapse_h4', '')})\n",
        "---\n",
        "## H5 — Representation (Answer-Level vs. Token-Level KL)\n",
        f"- **Top-ranked predictor overall (LORO $R^2$):** {top_pred}.\n",
        f"![Figure 4]({figure_paths.get('fig4_token_vs_answer_kl', '')})\n",
        "---\n",
        "## H6 — No-Sampling Proxy (Diagonal True Fisher Distance)\n",
        "- Full predictor ranking (LORO $R^2$ with 1,000-sample bootstrap 95% CIs):\n",
        (
            _df_to_markdown(
                ranking[["predictor_label", "n", "spearman_rho", "loro_r2", "loro_r2_ci_low", "loro_r2_ci_high", "lomo_r2"]]
            )
            if not ranking.empty
            else "_No predictor ranking rows available._"
        )
        + "\n",
        f"![Figure 5]({figure_paths.get('fig5_fisher_vs_kl_p3', '')})\n",
        f"![Figure 6]({figure_paths.get('fig6_predictor_comparison', '')})\n",
        "---\n",
        "## Tier D — Low-Rank Updates (LoRA vs. Full Fine-Tuning)\n",
        (
            f"- LoRA indicator shift on the forgetting-vs-KL curve (controlling for $\\log(\\mathrm{{KL}})$ and size): "
            f"coef = {_fmt(low_rank.get('lora_shift_coef'))} (SE = {_fmt(low_rank.get('lora_shift_se'))}, $p = {_fmt(low_rank.get('lora_shift_p'))}$, "
            f"$n_{{\\text{{LoRA}}}} = {low_rank.get('n_lora', 0)}$, $n_{{\\text{{Full}}}} = {low_rank.get('n_full', 0)}$).\n"
        ),
    ]

    path = Path(out_path)
    path.write_text("\n".join(sections), encoding="utf-8")
    return path
