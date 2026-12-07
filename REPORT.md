# Research Report: KL Divergence as a Predictor of Forgetting Across Scale

## Deviations from Brief
- Applied reduced-GPU budget cut level 4 (20 total runs, 31.6 est. GPU-hours; Tier A-rep retained).

---

## H1 — Replication (Task-Prompt KL Predicts Forgetting)

- **Tiers A & B (T1, final checkpoints, size FE):** P1 forward KL achieves Spearman $\rho = 0.5489$, in-sample $R^2 = 0.2930$, LORO $R^2 = -0.3628$ (RMSE = 0.1262), LOMO $R^2 = -3.2210$.

- **Tier C (T2 math replication anchor):** P1 forward KL achieves Spearman $\rho = 0.8000$, LORO $R^2 = -10.4791$.

- **Trajectory mixed model (controlling for $\log(\text{step})$ + random run intercept):** partial $\log(\text{KL})$ coefficient = 0.0036 ($p = 0.1843$, $n = 32$).

![Figure 1](analysis/figures/fig1_rl_razor_p1.png)

---

## H2 — Endogeneity & Pinsker Slack on Evaluation-Family Prompts (P3)

- **P3 Forward KL predictive strength:** Spearman $\rho = 0.6961$, LORO $R^2 = -0.2545$.

- **Pinsker inequality slack on P3** ($|\Delta\mathrm{acc}| \le \mathrm{TV} \le \sqrt{\tfrac{1}{2}\mathrm{KL}}$):

| benchmark | p3_source_col | n | mean_abs_delta_acc | mean_tv | mean_pinsker_bound | mean_pinsker_utilization | mean_tv_utilization |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arc_challenge | P3__answer_kl_forward_arc_challenge | 16.0000 | 0.0156 | 0.4961 | 0.5597 | 0.0254 | 0.0288 |
| generic_nll | P3__answer_kl_forward | 16.0000 | 0.1399 | 0.5042 | 0.5775 | 0.2104 | 0.2426 |
| gsm8k | P3__answer_kl_forward | 16.0000 | 0.1467 | 0.5042 | 0.5775 | 0.2288 | 0.2652 |
| hellaswag | P3__answer_kl_forward | 16.0000 | 0.0238 | 0.5042 | 0.5775 | 0.0377 | 0.0432 |
| ifeval | P3__answer_kl_forward | 16.0000 | 0.1712 | 0.5042 | 0.5775 | 0.2557 | 0.2961 |
| mmlu_0shot | P3__answer_kl_forward_mmlu | 16.0000 | 0.0699 | 0.5122 | 0.5933 | 0.1062 | 0.1246 |
| mmlu_5shot | P3__answer_kl_forward_mmlu | 16.0000 | 0.0805 | 0.5122 | 0.5933 | 0.1199 | 0.1396 |

![Figure 2](analysis/figures/fig2_probes_p1_p4.png)

---

## H3 — Sufficiency of KL Across Methods at Matched KL

- Cross-method forgetting comparison at per-size 20th/40th/60th/80th P1 KL percentiles (within $\pm 10\%$):

| size | target_percentile | target_kl | method | n_runs | forgetting_mean | ci_low | ci_high | anova_f | anova_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 20.0000 | 0.0057 | M3 | 1.0000 | 0.0162 | 0.0162 | 0.0162 | N/A | N/A |
| S1 | 40.0000 | 0.2014 | M2 | 1.0000 | 0.0039 | 0.0039 | 0.0039 | N/A | N/A |
| S1 | 60.0000 | 0.2767 | M4 | 1.0000 | 0.0022 | 0.0022 | 0.0022 | N/A | N/A |
| S1 | 80.0000 | 2.3348 | M1 | 2.0000 | 0.1132 | 0.0235 | 0.2028 | N/A | N/A |
| S2 | 60.0000 | 1.8795 | M2 | 1.0000 | 0.0966 | 0.0966 | 0.0966 | N/A | N/A |
| S3 | 40.0000 | 0.0021 | M4 | 1.0000 | -0.0015 | -0.0015 | -0.0015 | N/A | N/A |
| S3 | 60.0000 | 2.5120 | M2 | 1.0000 | -0.0564 | -0.0564 | -0.0564 | N/A | N/A |

![Figure 3](analysis/figures/fig3_matched_kl.png)

---

## H4 — Scaling Across Model Sizes (0.6B–14B)

- **Normalization best collapsing slopes across sizes:** `summed_kl` (slope SD = 0.0063, F-test p = 0.5399).

| normalization | column | n | slope_equality_f | slope_equality_p | slope_std_across_sizes |
| --- | --- | --- | --- | --- | --- |
| per_token_kl | P1__kl_forward_per_token | 16.0000 | 0.6749 | 0.5309 | 0.0068 |
| summed_kl | P1__kl_forward_sum | 16.0000 | 0.6560 | 0.5399 | 0.0063 |
| kl_over_entropy_pi0 | P1__kl_norm_entropy | 16.0000 | 0.6657 | 0.5353 | 0.0076 |

![Figure 7](analysis/figures/fig7_scale_collapse_h4.png)

---

## H5 — Representation (Answer-Level vs. Token-Level KL)

- **Top-ranked predictor overall (LORO $R^2$):** **Linear CKA (P2)** (LORO $R^2$ = 0.5335, 95% CI [-0.0652, 0.8748]).

![Figure 4](analysis/figures/fig4_token_vs_answer_kl.png)

---

## H6 — No-Sampling Proxy (Diagonal True Fisher Distance)

- Full predictor ranking (LORO $R^2$ with 1,000-sample bootstrap 95% CIs):

| predictor_label | n | spearman_rho | loro_r2 | loro_r2_ci_low | loro_r2_ci_high | lomo_r2 |
| --- | --- | --- | --- | --- | --- | --- |
| Linear CKA (P2) | 16.0000 | -0.7441 | 0.5335 | -0.0652 | 0.8748 | 0.4439 |
| P3 Answer-level KL | 16.0000 | 0.3765 | 0.0437 | -0.7083 | 0.5748 | -0.2176 |
| P3 Answer-level TV | 16.0000 | 0.4529 | -0.0328 | -0.7713 | 0.4750 | -0.3915 |
| Fisher Distance (P2) | 16.0000 | 0.6814 | -0.1464 | -1.6613 | 0.3629 | -1.9755 |
| Fisher Distance (P3) | 16.0000 | 0.7108 | -0.1625 | -1.7341 | 0.3526 | -2.2778 |
| P4 Forward KL (per-token) | 16.0000 | 0.6843 | -0.2453 | -1.9182 | 0.3190 | -3.4771 |
| P3 Forward KL (per-token) | 16.0000 | 0.6961 | -0.2545 | -1.9025 | 0.3117 | -2.8550 |
| P2 Teacher-forced KL | 16.0000 | 0.7079 | -0.2839 | -1.9880 | 0.2511 | -6.3890 |
| P4 Reverse KL (per-token) | 16.0000 | 0.6755 | -0.2943 | -1.9583 | 0.2586 | -4.6617 |
| P3 Reverse KL (per-token) | 16.0000 | 0.6755 | -0.3118 | -1.9712 | 0.2370 | -4.2785 |
| Relative Weight Norm ||dW||_F/||W0||_F | 16.0000 | 0.6784 | -0.3155 | -1.9685 | 0.2170 | -5.4623 |
| P1 Reverse KL (per-token) | 16.0000 | 0.7020 | -0.3252 | -1.9968 | 0.2032 | -3.7497 |
| P1 Forward KL (per-token) | 16.0000 | 0.5489 | -0.3628 | -1.9678 | 0.1366 | -3.2210 |
| Step-0 Gradient Alignment (P3) | 16.0000 | 0.0362 | -0.4577 | -1.3571 | -0.0812 | -0.4389 |
| P1 Answer-level TV | 16.0000 | -0.1970 | -0.4968 | -1.4705 | -0.0954 | -0.4005 |
| Weight Stable Rank | 16.0000 | -0.3223 | -0.5442 | -1.8932 | -0.1616 | -0.4304 |
| P1 Answer-level KL | 16.0000 | 0.0647 | -0.6338 | -1.6035 | -0.2659 | -0.6000 |

![Figure 5](analysis/figures/fig5_fisher_vs_kl_p3.png)

![Figure 6](analysis/figures/fig6_predictor_comparison.png)

---

## Tier D — Low-Rank Updates (LoRA vs. Full Fine-Tuning)

- LoRA indicator shift on the forgetting-vs-KL curve (controlling for $\log(\mathrm{KL})$ and size): coef = N/A (SE = None, $p = N/A$, $n_{\text{LoRA}} = 0$, $n_{\text{Full}} = 0$).
