# KL Divergence as a Predictor of Forgetting Across Scale

Codebase for testing whether KL divergence between a fine-tuned policy $\pi$ and its base policy $\pi_0$ predicts catastrophic forgetting across methods (SFT, RFT, GRPO), probe distributions (`P1`–`P4`), and model scales (`Qwen3-0.6B` to `Qwen3-14B`), critically engaging with *RL's Razor* (Shenfeld, Pari & Agrawal, 2025).

## Repository Layout

- `configs/`: Master study specification (`study.yaml`), `verl` SFT/GRPO base templates, and pinned `lm-evaluation-harness` configs.
- `src/kl_forgetting/envs/`: T1 text-game curriculum (`Nim` $\to$ `Tic-Tac-Toe` $\to$ `Connect-4` $\to$ `Backgammon` with `gnubg` + pure-Python solver fallback) and T2 math task (`GSM8K` + `MATH` L1–3).
- `src/kl_forgetting/data/`: Deterministic freezing and SHA-256 hashing of disjoint probe sets (`P1`–`P4`), M1 expert dataset generation, and M2 RFT rejection sampling.
- `src/kl_forgetting/training/`: `verl` configuration compiler mapping every Run ID (`{tier}-{size}-{method}-{lr}-s{seed}[-r{rank}]`) to exact SFT/RFT/GRPO/LoRA hyperparameters, custom T1/T2 reward functions, and portable job launchers.
- `src/kl_forgetting/measurement/`: Full-vocabulary fp32 KL (`KL(π‖π₀)`, `KL(π₀‖π)`, teacher-forced, answer-level KL & TV, entropy, noise floor), forgetting suite (`lm-eval`), weight-space deltas, diagonal true Fisher distance, step-0 gradient alignment, linear CKA, and linear probe retention.
- `src/kl_forgetting/analysis/`: Statistical tests for H1–H6 + Tier D, all 6 required figures, and `REPORT.md` generation directly from `metrics.parquet`.
- `scripts/`: Numbered end-to-end execution scripts following the brief's execution order (`01` through `07`).

## Execution Order

1. `python scripts/01_freeze_artifacts.py` — Freeze and hash `P1`–`P4`, evaluation subsets, chat template (`enable_thinking=False`), and library versions.
2. `python scripts/02_step0_baseline.py` — Compute step-0 base measurements (reverse-KL samples, diagonal Fisher on `P2`/`P3`, step-0 gradient alignment, noise floors, base benchmarks).
3. `python scripts/03_run_grid.py --tier P` — Run 4 pilot runs (`S1`, `M1`–`M4`, mid LR).
4. `python scripts/04_check_pilot.py` — Gate check: GRPO `P1` KL $> 3\times$ noise floor within 100 steps and base eval reproducibility $\le 0.5$ pts.
5. `python scripts/03_run_grid.py --tier A --sizes S1 S2` (then `S3 S4`, `A-rep`, `C`, `B`, `D`) and `scripts/05_measure_checkpoint.py`.
6. `python scripts/06_run_analysis.py` — Rebuild all statistics, figures, and `REPORT.md` from `metrics.parquet`.
7. `python scripts/07_prune_checkpoints.py` — Keep step 0, matched-KL checkpoints, and final checkpoints.
