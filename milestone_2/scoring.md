# Scoring

Repository: [https://github.com/Edward-Sekula-178/cis5300-fp](https://github.com/Edward-Sekula-178/cis5300-fp). The files for this milestone are in the `milestone_2/` folder.

## Task

Each item is one fine-tuning run. A system outputs a predicted forgetting value for
each run; the gold standard is the forgetting measured for that run.

## Gold standard: forgetting

For a run $r$ with base model $\pi_0$ and final fine-tuned model $\pi_r$, forgetting is
the mean drop in benchmark score, following RL's Razor [1]:

$$F_r = \frac{1}{|B|} \sum_{b \in B} \big( s_b(\pi_0) - s_b(\pi_r) \big)$$

where $s_b(\cdot)$ is the score (in $[0,1]$) on benchmark $b$ and $B$ = {MMLU 0-shot,
ARC-Challenge, HellaSwag, GSM8K, IFEval}. This is `eval / forgetting_mean_abs` in
`metrics.parquet`, computed by `src/kl_forgetting/measurement/forgetting.py`.

## Primary metric: held-out $R^2$

Let $F_r$ be the gold forgetting of run $r$, $\hat F_r$ the system's prediction,
$\bar F$ the mean gold forgetting, and $n$ the number of runs. The score is the
coefficient of determination [2]:

$$R^2 = 1 - \frac{\sum_{r=1}^{n} (F_r - \hat F_r)^2}{\sum_{r=1}^{n} (F_r - \bar F)^2}$$

$R^2 = 1$ is a perfect prediction, $R^2 = 0$ matches always predicting $\bar F$, and
$R^2 < 0$ is worse than that. Higher is better.

Predictions must be held out: $\hat F_r$ must come from a model fit without run $r$
(leave-one-out cross-validation [3]). The repo calls this LORO (leave-one-run-out) $R^2$.

## Secondary metrics

Root mean squared error (lower is better):

$$\mathrm{RMSE} = \sqrt{\frac{1}{n} \sum_{r=1}^{n} (F_r - \hat F_r)^2}$$

Spearman rank correlation [4] between predictions and gold, where $d_r$ is the
difference between the rank of $\hat F_r$ and the rank of $F_r$ (no ties):

$$\rho = 1 - \frac{6 \sum_{r} d_r^2}{n(n^2 - 1)}$$

## Running the evaluation script

`score.py` takes a system output and the gold standard.

- `--pred`: CSV with columns `run_id,predicted_forgetting`.
- `--gold`: the repo's `metrics.parquet`, or a CSV with columns `run_id,forgetting`.

Requirements: `numpy`, `pandas`, `scipy`, `pyarrow`.

Example, run from the repo root:

```
python milestone_2/simple-baseline.py --metrics metrics.parquet --out simple_baseline_pred.csv
python milestone_2/score.py --pred simple_baseline_pred.csv --gold metrics.parquet
```

Example output:

```
n_runs: 16
r2: -0.1378
rmse: 0.1153
spearman_rho: -1.0000
```

The gold set is the 16 final checkpoints of the main-study runs (tiers A, A-rep, B)
in `metrics.parquet`.

## References

1. Shenfeld, Pari & Agrawal (2025). *RL's Razor*. arXiv:2509.04259. https://arxiv.org/abs/2509.04259
2. Coefficient of determination. https://en.wikipedia.org/wiki/Coefficient_of_determination
3. Cross-validation (statistics), leave-one-out. https://en.wikipedia.org/wiki/Cross-validation_(statistics)
4. Spearman's rank correlation coefficient. https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient
