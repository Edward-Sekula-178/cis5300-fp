# Strong baseline: KL on new-task prompts (RL's Razor)

Repository: [https://github.com/Edward-Sekula-178/cis5300-fp](https://github.com/Edward-Sekula-178/cis5300-fp). The files for this milestone are in the `milestone_2/` folder.

## Description

The strong baseline is the predictor proposed in RL's Razor (Shenfeld, Pari & Agrawal,
2025, arXiv:2509.04259): forgetting is predicted from the KL divergence between the
fine-tuned model $\pi_r$ and the base model $\pi_0$ on new-task prompts.

The KL input is the per-token KL on probe set P1 (held-out prompts from the new task),
with responses $y$ sampled from the fine-tuned model:

$$\mathrm{KL}_r = \mathbb{E}_{x \in P1}\; \mathbb{E}_{y \sim \pi_r(\cdot \mid x)} \left[ \frac{1}{|y|} \sum_{t=1}^{|y|} \mathrm{KL}\big( \pi_r(\cdot \mid x, y_{<t}) \,\|\, \pi_0(\cdot \mid x, y_{<t}) \big) \right]$$

Each token-level KL is computed exactly over the full vocabulary. This is
`P1 / kl_forward_per_token` in `metrics.parquet`, produced by
`src/kl_forgetting/measurement/kl.py` and `engine.py`.

Forgetting is then fit by ordinary least squares with one offset per model size $s(r)$:

$$\hat F_r = \alpha + \beta \log \mathrm{KL}_r + \gamma_{s(r)}$$

This is the same fit as `evaluate_predictor_cv` in
`src/kl_forgetting/analysis/stats_tests.py`. Predictions are leave-one-run-out: the
coefficients are fit on the other $n-1$ runs and applied to the held-out run.

## How to run

From the repo root (requires `numpy`, `pandas`, `pyarrow`):

```
python milestone_2/strong-baseline.py --metrics metrics.parquet --out strong_baseline_pred.csv
```

- `--metrics`: path to the repo's `metrics.parquet` (default `metrics.parquet`).
- `--out`: output CSV path (default `strong_baseline_pred.csv`).

`metrics.parquet` already contains the KL measurements. To regenerate them from
scratch, follow the execution order in `README.md` (scripts `01` to `05`).

## Sample output

First lines of `strong_baseline_pred.csv`:

```
run_id,predicted_forgetting
A-S1-M1-high-s0,0.05067323242840392
A-S1-M1-low-s0,0.08262345415747571
A-S1-M2-high-s0,0.044952472496795966
A-S1-M2-low-s0,0.0665378014752313
```

## Score

```
python milestone_2/score.py --pred strong_baseline_pred.csv --gold metrics.parquet
```

```
n_runs: 16
r2: -0.3628
rmse: 0.1262
spearman_rho: -0.0294
```

| Metric | Value |
| --- | --- |
| Held-out $R^2$ (primary) | -0.3628 |
| RMSE | 0.1262 |
| Spearman $\rho$ | -0.0294 |

The $R^2$ and RMSE match the "P1 Forward KL (per-token)" row of `REPORT.md`. The
Spearman value here is between held-out predictions and gold; `REPORT.md` reports
0.5489 for the raw KL values against gold, which is a different quantity.

Two of the 16 runs have a measured KL of exactly 0, which the log floor maps to
$\log 10^{-12}$.
