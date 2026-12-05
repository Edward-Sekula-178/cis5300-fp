"""Complete hypothesis-testing suite (H1-H6 + Tier D) operating solely on metrics.parquet."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from kl_forgetting.analysis.schema import pivot_checkpoint_metrics
from kl_forgetting.utils.stats import bootstrap_ci


def _safe_log(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.log(np.maximum(np.asarray(x, dtype=np.float64), eps))


def _ols_design(x_pred: np.ndarray, sizes: pd.Series) -> np.ndarray:
    """Build design matrix [1, x_pred, size_dummies...] with size fixed effects."""
    n = len(x_pred)
    cols = [np.ones(n, dtype=np.float64), np.asarray(x_pred, dtype=np.float64)]
    uniq_sizes = sorted(sizes.unique().tolist())
    for s in uniq_sizes[1:]:
        cols.append((sizes == s).to_numpy(dtype=np.float64))
    return np.column_stack(cols)


def _fit_ols_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X_train, y_train, rcond=None)
    return X_test @ beta


def evaluate_predictor_cv(
    df: pd.DataFrame,
    predictor_col: str,
    target_col: str = "eval__forgetting_mean_abs",
    use_log: bool = True,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Regress target forgetting on predictor with size fixed effects; compute Spearman, R^2, LORO, LOMO."""
    sub = df[["run_id", "size", "method", predictor_col, target_col]].dropna().copy()
    if len(sub) < 4:
        return {
            "predictor": predictor_col,
            "target": target_col,
            "n": len(sub),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "r2_in_sample": float("nan"),
            "loro_r2": float("nan"),
            "loro_r2_ci_low": float("nan"),
            "loro_r2_ci_high": float("nan"),
            "loro_rmse": float("nan"),
            "lomo_r2": float("nan"),
            "lomo_rmse": float("nan"),
        }

    x_raw = sub[predictor_col].to_numpy(dtype=np.float64)
    y = sub[target_col].to_numpy(dtype=np.float64)
    x = _safe_log(x_raw) if use_log else x_raw

    rho, rho_p = sp_stats.spearmanr(x_raw, y)

    X_full = _ols_design(x, sub["size"])
    y_hat = _fit_ols_predict(X_full, y, X_full)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2_in = 1.0 - float(np.sum((y - y_hat) ** 2)) / ss_tot if ss_tot > 0 else float("nan")

    # Leave-one-run-out CV
    loro_preds = np.empty_like(y)
    run_ids = sub["run_id"].to_numpy()
    for i, rid in enumerate(run_ids):
        mask = run_ids != rid
        if mask.sum() < 2:
            loro_preds[i] = y[mask].mean() if mask.any() else y.mean()
        else:
            loro_preds[i] = _fit_ols_predict(X_full[mask], y[mask], X_full[i : i + 1])[0]

    loro_err = y - loro_preds
    loro_rmse = float(np.sqrt(np.mean(loro_err**2)))
    loro_r2 = 1.0 - float(np.sum(loro_err**2)) / ss_tot if ss_tot > 0 else float("nan")

    # Bootstrap CI for LORO R^2
    rng = np.random.default_rng(seed)
    boot_r2s: list[float] = []
    n = len(y)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        pb = loro_preds[idx]
        sst_b = float(np.sum((yb - yb.mean()) ** 2))
        if sst_b > 0:
            boot_r2s.append(1.0 - float(np.sum((yb - pb) ** 2)) / sst_b)
    ci_lo = float(np.quantile(boot_r2s, 0.025)) if boot_r2s else float("nan")
    ci_hi = float(np.quantile(boot_r2s, 0.975)) if boot_r2s else float("nan")

    # Leave-one-method-out CV
    methods = sub["method"].to_numpy()
    lomo_preds = np.empty_like(y)
    if len(np.unique(methods)) >= 2:
        for m in np.unique(methods):
            test_mask = methods == m
            train_mask = ~test_mask
            lomo_preds[test_mask] = _fit_ols_predict(X_full[train_mask], y[train_mask], X_full[test_mask])
        lomo_err = y - lomo_preds
        lomo_rmse = float(np.sqrt(np.mean(lomo_err**2)))
        lomo_r2 = 1.0 - float(np.sum(lomo_err**2)) / ss_tot if ss_tot > 0 else float("nan")
    else:
        lomo_rmse = float("nan")
        lomo_r2 = float("nan")

    return {
        "predictor": predictor_col,
        "target": target_col,
        "n": len(sub),
        "spearman_rho": float(rho),
        "spearman_p": float(rho_p),
        "r2_in_sample": float(r2_in),
        "loro_r2": float(loro_r2),
        "loro_r2_ci_low": ci_lo,
        "loro_r2_ci_high": ci_hi,
        "loro_rmse": loro_rmse,
        "lomo_r2": float(lomo_r2),
        "lomo_rmse": lomo_rmse,
    }


def analyze_primary_h1_h2(wide_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Analysis 1: Final-checkpoint regressions on Tiers A/A-rep/B and separately Tier C."""
    finals = wide_df[wide_df["is_final"] == True].copy()
    ab = finals[finals["tier"].isin(["A", "A-rep", "B"])]
    tier_c = finals[finals["tier"] == "C"]

    kl_cols = [
        c
        for c in wide_df.columns
        if any(c.startswith(f"{p}__") for p in ("P1", "P2", "P3", "P4"))
        and ("kl_forward" in c or "kl_reverse" in c or "kl_teacher_forced" in c or "answer_kl" in c)
    ]
    target_cols = [c for c in wide_df.columns if c.startswith("eval__forgetting_abs_") or c == "eval__forgetting_mean_abs"]

    rows_ab = []
    for kcol in sorted(kl_cols):
        for tcol in sorted(target_cols):
            if kcol in ab.columns and tcol in ab.columns:
                rows_ab.append(evaluate_predictor_cv(ab, kcol, tcol, use_log=True))

    rows_c = []
    for kcol in sorted(kl_cols):
        if kcol in tier_c.columns and "eval__forgetting_mean_abs" in tier_c.columns:
            rows_c.append(evaluate_predictor_cv(tier_c, kcol, "eval__forgetting_mean_abs", use_log=True))

    return {
        "tiers_ab": pd.DataFrame(rows_ab),
        "tier_c": pd.DataFrame(rows_c),
    }


def analyze_trajectories_mixed_model(
    wide_df: pd.DataFrame,
    kl_col: str = "P1__kl_forward_per_token",
    target_col: str = "eval__forgetting_mean_abs",
) -> dict[str, float]:
    """Analysis 2: Mixed model with random intercept per run and log(step) covariate."""
    sub = wide_df[
        wide_df["tier"].isin(["A", "A-rep", "B"]) & (wide_df["step"] > 0)
    ][["run_id", "step", kl_col, target_col]].dropna().copy()
    if len(sub) < 6:
        return {"n": len(sub), "kl_coef": float("nan"), "kl_pvalue": float("nan"), "step_coef": float("nan")}

    sub["log_kl"] = _safe_log(sub[kl_col].to_numpy())
    sub["log_step"] = np.log(sub["step"].to_numpy(dtype=np.float64) + 1.0)

    try:
        import warnings

        import statsmodels.formula.api as smf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.mixedlm(f"{target_col} ~ log_kl + log_step", data=sub, groups=sub["run_id"])
            fit = model.fit(reml=True, method=["lbfgs", "powell", "nm"])
        if not bool(getattr(fit, "converged", True)):
            raise ValueError("MixedLM did not converge cleanly")
        return {
            "n": len(sub),
            "method": "statsmodels_mixedlm",
            "kl_coef": float(fit.params["log_kl"]),
            "kl_se": float(fit.bse["log_kl"]),
            "kl_pvalue": float(fit.pvalues["log_kl"]),
            "step_coef": float(fit.params["log_step"]),
        }
    except (ImportError, ValueError, np.linalg.LinAlgError):
        # Exact within-run demeaned (fixed-intercept) OLS fallback
        sub["y_dm"] = sub[target_col] - sub.groupby("run_id")[target_col].transform("mean")
        sub["kl_dm"] = sub["log_kl"] - sub.groupby("run_id")["log_kl"].transform("mean")
        sub["st_dm"] = sub["log_step"] - sub.groupby("run_id")["log_step"].transform("mean")
        X = np.column_stack([sub["kl_dm"].to_numpy(), sub["st_dm"].to_numpy()])
        y = sub["y_dm"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = max(len(y) - sub["run_id"].nunique() - 2, 1)
        s2 = float(np.sum(resid**2)) / dof
        cov = s2 * np.linalg.pinv(X.T @ X)
        se_kl = float(np.sqrt(max(cov[0, 0], 1e-18)))
        t_stat = float(beta[0] / se_kl)
        p_val = float(2.0 * (1.0 - sp_stats.t.cdf(abs(t_stat), df=dof)))
        return {
            "n": len(sub),
            "method": "within_run_fe_fallback",
            "kl_coef": float(beta[0]),
            "kl_se": se_kl,
            "kl_pvalue": p_val,
            "step_coef": float(beta[1]),
        }


def analyze_matched_kl_h3(
    wide_df: pd.DataFrame,
    kl_col: str = "P1__kl_forward_per_token",
    target_col: str = "eval__forgetting_mean_abs",
    percentiles: tuple[float, ...] = (0.20, 0.40, 0.60, 0.80),
    rel_tol: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analysis 3 (H3): Matched-KL cross-method comparison at per-size 20/40/60/80th percentiles."""
    pool = wide_df[
        wide_df["tier"].isin(["A", "A-rep", "B"]) & (wide_df["step"] > 0)
    ][["run_id", "checkpoint_id", "size", "method", "seed", "step", kl_col, target_col]].dropna().copy()

    matched_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for size, sdf in pool.groupby("size"):
        kl_vals = sdf[kl_col].to_numpy(dtype=np.float64)
        if kl_vals.size == 0:
            continue
        for q in percentiles:
            target_kl = float(np.quantile(kl_vals, q))
            pct_label = round(q * 100)
            if target_kl <= 0:
                continue

            selected_for_target: list[dict[str, Any]] = []
            for run_id, rdf in sdf.groupby("run_id"):
                rel_diff = np.abs(rdf[kl_col].to_numpy(dtype=np.float64) - target_kl) / target_kl
                best_idx = int(np.argmin(rel_diff))
                if rel_diff[best_idx] <= rel_tol:
                    row = rdf.iloc[best_idx]
                    rec = {
                        "size": size,
                        "target_percentile": pct_label,
                        "target_kl": target_kl,
                        "run_id": run_id,
                        "checkpoint_id": row["checkpoint_id"],
                        "step": int(row["step"]),
                        "method": row["method"],
                        "seed": int(row["seed"]),
                        "actual_kl": float(row[kl_col]),
                        "rel_kl_error": float(rel_diff[best_idx]),
                        "forgetting": float(row[target_col]),
                    }
                    matched_rows.append(rec)
                    selected_for_target.append(rec)

            if selected_for_target:
                tdf = pd.DataFrame(selected_for_target)
                groups = [g["forgetting"].to_numpy() for _, g in tdf.groupby("method") if len(g) > 0]
                if len(groups) >= 2 and all(len(g) >= 1 for g in groups) and sum(len(g) for g in groups) > len(groups):
                    f_stat, p_val = sp_stats.f_oneway(*groups)
                else:
                    f_stat, p_val = float("nan"), float("nan")
                for method, mdf in tdf.groupby("method"):
                    vals = mdf["forgetting"].to_numpy(dtype=np.float64)
                    ci_lo, ci_hi = bootstrap_ci(vals, n_resamples=1000, seed=0)
                    summary_rows.append(
                        {
                            "size": size,
                            "target_percentile": pct_label,
                            "target_kl": target_kl,
                            "method": method,
                            "n_runs": len(vals),
                            "forgetting_mean": float(np.mean(vals)),
                            "ci_low": ci_lo,
                            "ci_high": ci_hi,
                            "anova_f": float(f_stat),
                            "anova_p": float(p_val),
                        }
                    )

    return pd.DataFrame(matched_rows), pd.DataFrame(summary_rows)


def analyze_endogeneity_pinsker_h2(wide_df: pd.DataFrame) -> pd.DataFrame:
    """Analysis 4 (H2): Quantify Pinsker bound slack on P3 for each benchmark.

    Prefers per-benchmark `P3__answer_kl_forward_{bench}` and `P3__answer_tv_{bench}` when
    present, falling back to pooled `P3__answer_kl_forward` / `P3__answer_tv`.
    """
    finals = wide_df[
        (wide_df["is_final"] == True) & wide_df["tier"].isin(["A", "A-rep", "B"])
    ]
    rows: list[dict[str, Any]] = []
    bench_cols = [c for c in finals.columns if c.startswith("eval__forgetting_abs_")]
    for bcol in sorted(bench_cols):
        bench_name = bcol.replace("eval__forgetting_abs_", "")
        # Normalize mmlu_0shot / mmlu_5shot -> mmlu for P3 lookup
        p3_key = "mmlu" if bench_name.startswith("mmlu") else bench_name
        kl_col = (
            f"P3__answer_kl_forward_{p3_key}"
            if f"P3__answer_kl_forward_{p3_key}" in finals.columns
            else "P3__answer_kl_forward"
        )
        tv_col = (
            f"P3__answer_tv_{p3_key}"
            if f"P3__answer_tv_{p3_key}" in finals.columns
            else "P3__answer_tv"
        )
        if kl_col not in finals.columns or tv_col not in finals.columns:
            continue
        sub = finals[["checkpoint_id", "size", "method", kl_col, tv_col, bcol]].dropna()
        if sub.empty:
            continue
        obs = np.abs(sub[bcol].to_numpy(dtype=np.float64))
        tv = sub[tv_col].to_numpy(dtype=np.float64)
        kl = np.maximum(sub[kl_col].to_numpy(dtype=np.float64), 0.0)
        pinsker = np.sqrt(0.5 * kl)
        valid_p = pinsker > 1e-12
        valid_tv = tv > 1e-12
        rows.append(
            {
                "benchmark": bench_name,
                "p3_source_col": kl_col,
                "n": len(sub),
                "mean_abs_delta_acc": float(np.mean(obs)),
                "mean_tv": float(np.mean(tv)),
                "mean_pinsker_bound": float(np.mean(pinsker)),
                "mean_pinsker_utilization": float(np.mean(obs[valid_p] / pinsker[valid_p])) if valid_p.any() else float("nan"),
                "mean_tv_utilization": float(np.mean(obs[valid_tv] / tv[valid_tv])) if valid_tv.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def analyze_scale_h4(
    wide_df: pd.DataFrame,
    target_col: str = "eval__forgetting_mean_abs",
) -> pd.DataFrame:
    """Analysis 5 (H4): Test slope equality across sizes for per-token KL, summed KL, and KL / H(pi0)."""
    finals = wide_df[
        (wide_df["is_final"] == True) & wide_df["tier"].isin(["A", "A-rep", "B"])
    ].copy()

    if "P1__kl_forward_per_token" in finals.columns and "P1__entropy_pi0" in finals.columns:
        finals["P1__kl_norm_entropy"] = finals["P1__kl_forward_per_token"] / np.maximum(
            finals["P1__entropy_pi0"], 1e-8
        )

    candidates = [
        ("per_token_kl", "P1__kl_forward_per_token"),
        ("summed_kl", "P1__kl_forward_sum"),
        ("kl_over_entropy_pi0", "P1__kl_norm_entropy"),
    ]

    results: list[dict[str, Any]] = []
    for label, col in candidates:
        if col not in finals.columns or target_col not in finals.columns:
            continue
        sub = finals[["size", col, target_col]].dropna().copy()
        sizes = sorted(sub["size"].unique().tolist())
        if len(sizes) < 2 or len(sub) <= 2 * len(sizes):
            continue

        x = _safe_log(sub[col].to_numpy(dtype=np.float64))
        y = sub[target_col].to_numpy(dtype=np.float64)
        n = len(y)

        # Restricted model: y = a_size + b * log(KL)
        X_res_cols = [np.ones(n), x]
        for s in sizes[1:]:
            X_res_cols.append((sub["size"] == s).to_numpy(dtype=np.float64))
        X_res = np.column_stack(X_res_cols)
        beta_res, *_ = np.linalg.lstsq(X_res, y, rcond=None)
        rss_res = float(np.sum((y - X_res @ beta_res) ** 2))

        # Full model: y = a_size + b_size * log(KL)
        X_full_cols = list(X_res_cols)
        for s in sizes[1:]:
            X_full_cols.append((sub["size"] == s).to_numpy(dtype=np.float64) * x)
        X_full = np.column_stack(X_full_cols)
        beta_full, *_ = np.linalg.lstsq(X_full, y, rcond=None)
        rss_full = float(np.sum((y - X_full @ beta_full) ** 2))

        df_num = len(sizes) - 1
        df_den = max(n - X_full.shape[1], 1)
        f_stat = ((rss_res - rss_full) / df_num) / (rss_full / df_den) if rss_full > 0 else 0.0
        p_val = float(1.0 - sp_stats.f.cdf(max(f_stat, 0.0), df_num, df_den))

        # Extract per-size slopes b_size
        base_b = float(beta_full[1])
        slopes = {sizes[0]: base_b}
        for idx, s in enumerate(sizes[1:]):
            slopes[s] = base_b + float(beta_full[2 + (len(sizes) - 1) + idx])
        slope_std = float(np.std(list(slopes.values())))

        results.append(
            {
                "normalization": label,
                "column": col,
                "n": int(n),
                "slope_equality_f": float(f_stat),
                "slope_equality_p": p_val,
                "slope_std_across_sizes": slope_std,
                "slopes_by_size": slopes,
            }
        )
    return pd.DataFrame(results)


def analyze_predictor_ranking_h5_h6(
    wide_df: pd.DataFrame,
    target_col: str = "eval__forgetting_mean_abs",
) -> pd.DataFrame:
    """Analysis 6 (H5, H6): Rank every candidate predictor by LORO R^2 with bootstrap CIs."""
    finals = wide_df[
        (wide_df["is_final"] == True) & wide_df["tier"].isin(["A", "A-rep", "B"])
    ].copy()

    # Merge step-0 gradient alignment onto final checkpoints by run_id if present
    step0 = wide_df[wide_df["step"] == 0]
    if "P3__grad_alignment_global" in step0.columns:
        ga = step0[["run_id", "P3__grad_alignment_global"]].dropna().drop_duplicates("run_id")
        finals = finals.drop(columns=["P3__grad_alignment_global"], errors="ignore").merge(
            ga, on="run_id", how="left"
        )

    predictors: list[tuple[str, str, bool]] = [
        ("P1 Forward KL (per-token)", "P1__kl_forward_per_token", True),
        ("P1 Reverse KL (per-token)", "P1__kl_reverse_per_token", True),
        ("P1 Answer-level KL", "P1__answer_kl_forward", True),
        ("P1 Answer-level TV", "P1__answer_tv", False),
        ("P2 Teacher-forced KL", "P2__kl_teacher_forced_per_token", True),
        ("P3 Forward KL (per-token)", "P3__kl_forward_per_token", True),
        ("P3 Reverse KL (per-token)", "P3__kl_reverse_per_token", True),
        ("P3 Answer-level KL", "P3__answer_kl_forward", True),
        ("P3 Answer-level TV", "P3__answer_tv", False),
        ("P4 Forward KL (per-token)", "P4__kl_forward_per_token", True),
        ("P4 Reverse KL (per-token)", "P4__kl_reverse_per_token", True),
        ("Fisher Distance (P2)", "P2__fisher_distance", True),
        ("Fisher Distance (P3)", "P3__fisher_distance", True),
        ("Relative Weight Norm ||dW||_F/||W0||_F", "weights__weight_rel_frobenius_global", True),
        ("Weight Stable Rank", "weights__weight_stable_rank_mean", False),
        ("Linear CKA (P2)", "P2__cka_mean", False),
        ("Step-0 Gradient Alignment (P3)", "P3__grad_alignment_global", False),
    ]

    rows = []
    for label, col, use_log in predictors:
        if col in finals.columns and target_col in finals.columns:
            res = evaluate_predictor_cv(finals, col, target_col, use_log=use_log)
            res["predictor_label"] = label
            rows.append(res)

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("loro_r2", ascending=False).reset_index(drop=True)
    return out


def analyze_low_rank_tier_d(
    wide_df: pd.DataFrame,
    kl_col: str = "P1__kl_forward_per_token",
    target_col: str = "eval__forgetting_mean_abs",
) -> dict[str, Any]:
    """Analysis 7 (Tier D): Test whether LoRA runs lie on the same forgetting-vs-KL curve as Full FT."""
    finals = wide_df[wide_df["is_final"] == True].copy()
    matched_full = finals[
        (finals["tier"].isin(["A", "A-rep"]))
        & (finals["size"].isin(["S2", "S3"]))
        & (finals["method"].isin(["M1", "M3"]))
    ].copy()
    matched_full["is_lora"] = 0.0

    lora = finals[finals["tier"] == "D"].copy()
    lora["is_lora"] = 1.0

    both = pd.concat([matched_full, lora], ignore_index=True)
    sub = both[["size", "is_lora", kl_col, target_col]].dropna()
    if len(sub) < 6 or sub["is_lora"].nunique() < 2:
        return {"n": len(sub), "lora_shift_coef": float("nan"), "lora_shift_p": float("nan")}

    x = _safe_log(sub[kl_col].to_numpy(dtype=np.float64))
    y = sub[target_col].to_numpy(dtype=np.float64)
    is_lora = sub["is_lora"].to_numpy(dtype=np.float64)
    is_s3 = (sub["size"] == "S3").to_numpy(dtype=np.float64)

    X = np.column_stack([np.ones(len(y)), x, is_s3, is_lora])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    s2 = float(np.sum(resid**2)) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se_lora = float(np.sqrt(max(cov[3, 3], 1e-18)))
    t_stat = float(beta[3] / se_lora)
    p_val = float(2.0 * (1.0 - sp_stats.t.cdf(abs(t_stat), df=dof)))
    return {
        "n": len(sub),
        "n_lora": int(is_lora.sum()),
        "n_full": int((1.0 - is_lora).sum()),
        "lora_shift_coef": float(beta[3]),
        "lora_shift_se": se_lora,
        "lora_shift_p": p_val,
    }


def run_all_analyses(metrics_df: pd.DataFrame) -> dict[str, Any]:
    """Run every statistical analysis specified in the brief directly from metrics.parquet."""
    wide_df = pivot_checkpoint_metrics(metrics_df)
    primary = analyze_primary_h1_h2(wide_df)
    trajectories = analyze_trajectories_mixed_model(wide_df)
    matched_ckpts, matched_summary = analyze_matched_kl_h3(wide_df)
    pinsker = analyze_endogeneity_pinsker_h2(wide_df)
    scale = analyze_scale_h4(wide_df)
    ranking = analyze_predictor_ranking_h5_h6(wide_df)
    low_rank = analyze_low_rank_tier_d(wide_df)

    return {
        "wide_df": wide_df,
        "primary_ab": primary["tiers_ab"],
        "primary_c": primary["tier_c"],
        "trajectories": trajectories,
        "matched_kl_checkpoints": matched_ckpts,
        "matched_kl_summary": matched_summary,
        "pinsker_endogeneity": pinsker,
        "scale_h4": scale,
        "predictor_ranking": ranking,
        "low_rank_tier_d": low_rank,
    }
