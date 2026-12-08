# Simple baseline: mean forgetting

Repository: [https://github.com/Edward-Sekula-178/cis5300-fp](https://github.com/Edward-Sekula-178/cis5300-fp). The files for this milestone are in the `milestone_2/` folder.

## Description

The simple baseline predicts every run's forgetting as the average forgetting of the
other runs. It uses no property of the run being predicted. With leave-one-run-out
evaluation over $n$ runs:

$$\hat F_r = \frac{1}{n-1} \sum_{j \neq r} F_j$$

This is the regression analogue of a majority-class baseline.

## How to run

From the repo root (requires `pandas`, `pyarrow`):

```
python milestone_2/simple-baseline.py --metrics metrics.parquet --out simple_baseline_pred.csv
```

- `--metrics`: path to the repo's `metrics.parquet` (default `metrics.parquet`).
- `--out`: output CSV path (default `simple_baseline_pred.csv`).

## Sample output

First lines of `simple_baseline_pred.csv`:

```
run_id,predicted_forgetting
A-S1-M1-high-s0,0.059890058479532174
A-S1-M1-low-s0,0.07413450292397661
A-S1-M2-high-s0,0.0610748538011696
A-S1-M2-low-s0,0.07403508771929826
```

## Score

```
python milestone_2/score.py --pred simple_baseline_pred.csv --gold metrics.parquet
```

```
n_runs: 16
r2: -0.1378
rmse: 0.1153
spearman_rho: -1.0000
```

| Metric | Value |
| --- | --- |
| Held-out $R^2$ (primary) | -0.1378 |
| RMSE | 0.1153 |
| Spearman $\rho$ | -1.0000 |

The test set is the 16 final checkpoints of the main-study runs, each predicted
leave-one-run-out.

For this baseline the $R^2$ has a closed form, $1 - (n/(n-1))^2$, which is $-0.1378$
at $n = 16$. The Spearman value of $-1$ is an artifact of leaving one run out: removing
a high-forgetting run lowers the mean of the rest, so predictions are ordered exactly
opposite to the gold values.
