"""Statistical summary and 1,000-sample bootstrap confidence interval helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SummaryStats:
    mean: float
    median: float
    p90: float
    ci_low: float
    ci_high: float
    n: int


def bootstrap_ci(
    values: np.ndarray | list[float],
    statistic=np.mean,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute percentile bootstrap CI over 1D samples."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        val = float(statistic(arr))
        return (val, val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    samples = arr[idx]
    if statistic is np.mean:
        boot = samples.mean(axis=1)
    elif statistic is np.median:
        boot = np.median(samples, axis=1)
    else:
        boot = np.array([statistic(row) for row in samples], dtype=np.float64)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return (lo, hi)


def summarize_per_prompt(
    values: np.ndarray | list[float],
    n_resamples: int = 1000,
    seed: int = 0,
) -> SummaryStats:
    """Compute mean, median, 90th percentile, and 1,000-sample bootstrap 95% CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        nan = float("nan")
        return SummaryStats(nan, nan, nan, nan, nan, 0)
    ci_low, ci_high = bootstrap_ci(arr, statistic=np.mean, n_resamples=n_resamples, seed=seed)
    return SummaryStats(
        mean=float(arr.mean()),
        median=float(np.median(arr)),
        p90=float(np.quantile(arr, 0.90)),
        ci_low=ci_low,
        ci_high=ci_high,
        n=int(arr.size),
    )
