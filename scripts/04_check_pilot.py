#!/usr/bin/env python3
"""Step 3 Pilot Gate: Verify GRPO P1 KL > 3x noise floor within 100 steps & <= 0.5pt base repro."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def check_pilot_gates(
    pilot_metrics_path: str | Path,
    base_rerun_a_path: str | Path,
    base_rerun_b_path: str | Path,
    noise_floor_p1: float,
    max_repro_diff_pts: float = 0.5,
) -> tuple[bool, list[str]]:
    messages: list[str] = []
    ok = True

    df = pd.read_parquet(pilot_metrics_path)
    grpo_p1 = df[
        (df["tier"] == "P")
        & (df["method"].isin(["M3", "M4"]))
        & (df["step"] <= 100)
        & (df["probe"] == "P1")
        & (df["metric_name"] == "kl_forward_per_token")
    ]
    threshold = 3.0 * noise_floor_p1
    if grpo_p1.empty:
        ok = False
        messages.append("FAIL: No pilot GRPO (M3/M4) P1 KL measurements found for step <= 100.")
    else:
        max_kl = float(grpo_p1["value"].max())
        if max_kl <= threshold:
            ok = False
            messages.append(
                f"FAIL: Max pilot GRPO P1 KL ({max_kl:.6g}) <= 3x noise floor ({threshold:.6g})."
            )
        else:
            messages.append(
                f"PASS: Pilot GRPO P1 KL ({max_kl:.6g}) > 3x noise floor ({threshold:.6g})."
            )

    run_a = json.loads(Path(base_rerun_a_path).read_text(encoding="utf-8"))
    run_b = json.loads(Path(base_rerun_b_path).read_text(encoding="utf-8"))
    shared = sorted(set(run_a.keys()) & set(run_b.keys()))
    if not shared:
        ok = False
        messages.append("FAIL: Base rerun score files share no benchmark keys.")
    else:
        max_diff = max(abs(float(run_a[k]) - float(run_b[k])) for k in shared)
        if max_diff > max_repro_diff_pts:
            ok = False
            messages.append(
                f"FAIL: Base eval rerun diff ({max_diff:.3f} pts) exceeds {max_repro_diff_pts:.3f} pts."
            )
        else:
            messages.append(
                f"PASS: Base eval reproducibility max diff = {max_diff:.3f} pts (<= {max_repro_diff_pts:.3f})."
            )

    return ok, messages


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Tier P pilot validation gates.")
    parser.add_argument("--pilot-metrics", required=True)
    parser.add_argument("--base-rerun-a", required=True)
    parser.add_argument("--base-rerun-b", required=True)
    parser.add_argument("--noise-floor-p1", type=float, required=True)
    args = parser.parse_args()

    passed, msgs = check_pilot_gates(
        args.pilot_metrics, args.base_rerun_a, args.base_rerun_b, args.noise_floor_p1
    )
    for m in msgs:
        print(m)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
