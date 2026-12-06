"""Typed study specification, hyperparameter tables, and exact 96-run grid generator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import yaml

SizeCode = Literal["S1", "S2", "S3", "S4", "S5"]
MethodCode = Literal["M1", "M2", "M3", "M4"]
LRCode = Literal["low", "mid", "high"]
TierCode = Literal["P", "A", "A-rep", "B", "C", "D"]
TaskCode = Literal["T1", "T2"]
ProbeCode = Literal["P1", "P2", "P3", "P4"]


@dataclass(frozen=True)
class ModelSpec:
    code: SizeCode
    hf_id: str
    params_b: float
    role: str
    lr_scale: float
    cost_control_eval_subset: bool


MODELS: dict[SizeCode, ModelSpec] = {
    "S1": ModelSpec("S1", "Qwen/Qwen3-0.6B", 0.6, "Pilot and full grid", 1.0, False),
    "S2": ModelSpec("S2", "Qwen/Qwen3-1.7B", 1.7, "Full grid; LoRA and math ablations", 1.0, False),
    "S3": ModelSpec("S3", "Qwen/Qwen3-4B", 4.0, "Full grid; LoRA and math ablations", 1.0, False),
    "S4": ModelSpec("S4", "Qwen/Qwen3-8B", 8.0, "Full grid", 0.5, True),
    "S5": ModelSpec("S5", "Qwen/Qwen3-14B", 14.0, "Scale check only (reduced grid)", 0.5, True),
}

BASE_LRS: dict[str, dict[LRCode, float]] = {
    "sft_rft": {"low": 2.0e-6, "mid": 1.0e-5, "high": 5.0e-5},
    "grpo": {"low": 3.0e-7, "mid": 1.0e-6, "high": 3.0e-6},
}

SFT_CHECKPOINT_STEPS: tuple[int, ...] = (0, 20, 50, 100, 200, 400, 600, 800, 1000)
GRPO_CHECKPOINT_STEPS: tuple[int, ...] = (0, 10, 25, 50, 100, 200, 300, 400, 500)
PILOT_SFT_CHECKPOINT_STEPS: tuple[int, ...] = (0, 20, 50, 100, 200)
PILOT_GRPO_CHECKPOINT_STEPS: tuple[int, ...] = (0, 10, 25, 50, 100)
LEAN_SFT_CHECKPOINT_STEPS: tuple[int, ...] = (0, 40, 80)
LEAN_GRPO_CHECKPOINT_STEPS: tuple[int, ...] = (0, 15, 30)

S4_S5_HEAVY_SFT_STEPS: frozenset[int] = frozenset({0, 100, 400, 1000})
S4_S5_HEAVY_GRPO_STEPS: frozenset[int] = frozenset({0, 50, 200, 500})


def method_family(method: MethodCode) -> Literal["sft_rft", "grpo"]:
    return "sft_rft" if method in ("M1", "M2") else "grpo"


def compute_learning_rate(
    method: MethodCode,
    lr_code: LRCode,
    size: SizeCode,
    lora_rank: int | None = None,
) -> float:
    """Compute exact learning rate with S4/S5 0.5x and LoRA 10x multipliers."""
    family = method_family(method)
    lr = BASE_LRS[family][lr_code]
    lr *= MODELS[size].lr_scale
    if lora_rank is not None:
        lr *= 10.0
    return lr


@dataclass(frozen=True)
class RunSpec:
    tier: TierCode
    task: TaskCode
    size: SizeCode
    method: MethodCode
    lr_code: LRCode
    seed: int
    lora_rank: int | None = None
    execution_phase: int = 1
    include_in_analysis: bool = True
    lean_mode: bool = False
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        base = f"{self.tier}-{self.size}-{self.method}-{self.lr_code}-s{self.seed}"
        if self.lora_rank is not None:
            return f"{base}-r{self.lora_rank}"
        return base

    @property
    def model(self) -> ModelSpec:
        return MODELS[self.size]

    @property
    def family(self) -> Literal["sft_rft", "grpo"]:
        return method_family(self.method)

    @property
    def learning_rate(self) -> float:
        return compute_learning_rate(self.method, self.lr_code, self.size, self.lora_rank)

    @property
    def lora_alpha(self) -> int:
        return 2 * self.lora_rank if self.lora_rank is not None else 0

    @property
    def total_steps(self) -> int:
        if self.lean_mode:
            return 80 if self.family == "sft_rft" else 30
        if self.tier == "P":
            return 200 if self.family == "sft_rft" else 100
        return 1000 if self.family == "sft_rft" else 500

    @property
    def checkpoint_steps(self) -> tuple[int, ...]:
        if self.lean_mode:
            return LEAN_SFT_CHECKPOINT_STEPS if self.family == "sft_rft" else LEAN_GRPO_CHECKPOINT_STEPS
        if self.tier == "P":
            return PILOT_SFT_CHECKPOINT_STEPS if self.family == "sft_rft" else PILOT_GRPO_CHECKPOINT_STEPS
        return SFT_CHECKPOINT_STEPS if self.family == "sft_rft" else GRPO_CHECKPOINT_STEPS

    @property
    def max_new_tokens(self) -> int:
        if self.family == "sft_rft":
            return 2048
        return 512 if self.task == "T1" else 1024

    @property
    def kl_beta(self) -> float:
        return 0.05 if self.method == "M4" else 0.0

    def checkpoint_id(self, step: int) -> str:
        return f"{self.run_id}-k{step}"

    def run_heavy_measurements(self, step: int) -> bool:
        """Cost control: at S4/S5, run answer-KL, CKA, and full forgetting suite on sparse steps."""
        if not self.model.cost_control_eval_subset:
            return True
        if self.family == "sft_rft":
            return step in S4_S5_HEAVY_SFT_STEPS or step == self.total_steps
        return step in S4_S5_HEAVY_GRPO_STEPS or step == self.total_steps

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["run_id"] = self.run_id
        d["model_hf_id"] = self.model.hf_id
        d["learning_rate"] = self.learning_rate
        d["lora_alpha"] = self.lora_alpha
        d["total_steps"] = self.total_steps
        d["checkpoint_steps"] = list(self.checkpoint_steps)
        d["max_new_tokens"] = self.max_new_tokens
        d["kl_beta"] = self.kl_beta
        return d


def build_run_grid(
    tiers: list[TierCode] | None = None,
    budget_cut_level: int = 0,
) -> list[RunSpec]:
    """Build the exact 96-run grid (4 pilot + 92 analysis), or budget-cut subsets.

    budget_cut_level drops runs strictly in priority order:
      0: full grid (96 runs: 4 pilot + 92 analysis)
      1: drop Tier D (-8 runs)
      2: also drop Tier B (-4 runs)
      3: also drop Tier A S4 low-LR (-4 runs; 80 runs total)
      4: <$100 lean full-H1-H6 grid (20 runs across S1/S2/S3, all 4 methods M1-M4,
         Tier A + Tier C, 80 SFT / 30 GRPO steps, 3 ckpts/run, compact lm-eval)
    Tier A-rep is NEVER dropped at levels 0-3.
    """
    if budget_cut_level >= 4:
        lean_runs: list[RunSpec] = []
        # Tier A (T1): S1 (4 methods x 2 LRs = 8), S2 (4 methods x high = 4), S3 (4 methods x mid = 4)
        for method in ("M1", "M2", "M3", "M4"):
            for lr_code in ("low", "high"):
                lean_runs.append(
                    RunSpec(
                        tier="A",
                        task="T1",
                        size="S1",
                        method=method,
                        lr_code=lr_code,
                        seed=0,
                        execution_phase=4,
                        include_in_analysis=True,
                        lean_mode=True,
                    )
                )
        for method in ("M1", "M2", "M3", "M4"):
            lean_runs.append(
                RunSpec(
                    tier="A",
                    task="T1",
                    size="S2",
                    method=method,
                    lr_code="high",
                    seed=0,
                    execution_phase=4,
                    include_in_analysis=True,
                    lean_mode=True,
                )
            )
        for method in ("M1", "M2", "M3", "M4"):
            lean_runs.append(
                RunSpec(
                    tier="A",
                    task="T1",
                    size="S3",
                    method=method,
                    lr_code="mid",
                    seed=0,
                    execution_phase=5,
                    include_in_analysis=True,
                    lean_mode=True,
                )
            )
        # Tier C (T2 math / RL's Razor anchor): S1 (4 methods x mid = 4)
        for method in ("M1", "M2", "M3", "M4"):
            lean_runs.append(
                RunSpec(
                    tier="C",
                    task="T2",
                    size="S1",
                    method=method,
                    lr_code="mid",
                    seed=0,
                    execution_phase=5,
                    include_in_analysis=True,
                    lean_mode=True,
                )
            )
        if tiers is not None:
            allowed = set(tiers)
            lean_runs = [r for r in lean_runs if r.tier in allowed]
        return lean_runs

    runs: list[RunSpec] = []

    # Tier P: Pilot (4 runs, excluded from analysis)
    for method in ("M1", "M2", "M3", "M4"):
        runs.append(
            RunSpec(
                tier="P",
                task="T1",
                size="S1",
                method=method,
                lr_code="mid",
                seed=0,
                execution_phase=3,
                include_in_analysis=False,
            )
        )

    # Tier A: Core grid (4 sizes x 4 methods x 3 LRs = 48 runs)
    for size in ("S1", "S2", "S3", "S4"):
        phase = 4 if size in ("S1", "S2") else 5
        for method in ("M1", "M2", "M3", "M4"):
            for lr_code in ("low", "mid", "high"):
                runs.append(
                    RunSpec(
                        tier="A",
                        task="T1",
                        size=size,
                        method=method,
                        lr_code=lr_code,
                        seed=0,
                        execution_phase=phase,
                        include_in_analysis=True,
                    )
                )

    # Tier A-rep: Seed replicates (4 sizes x 4 methods x mid LR x seed 1 = 16 runs)
    for size in ("S1", "S2", "S3", "S4"):
        for method in ("M1", "M2", "M3", "M4"):
            runs.append(
                RunSpec(
                    tier="A-rep",
                    task="T1",
                    size=size,
                    method=method,
                    lr_code="mid",
                    seed=1,
                    execution_phase=5,
                    include_in_analysis=True,
                )
            )

    # Tier C: RL's Razor replication anchor (T2, S2/S3, M1-M4, mid/high = 16 runs)
    for size in ("S2", "S3"):
        for method in ("M1", "M2", "M3", "M4"):
            for lr_code in ("mid", "high"):
                runs.append(
                    RunSpec(
                        tier="C",
                        task="T2",
                        size=size,
                        method=method,
                        lr_code=lr_code,
                        seed=0,
                        execution_phase=5,
                        include_in_analysis=True,
                    )
                )

    # Tier B: Scale check (T1, S5, M1-M4, mid = 4 runs)
    for method in ("M1", "M2", "M3", "M4"):
        runs.append(
            RunSpec(
                tier="B",
                task="T1",
                size="S5",
                method=method,
                lr_code="mid",
                seed=0,
                execution_phase=5,
                include_in_analysis=True,
            )
        )

    # Tier D: Low-rank updates (T1, S2/S3, M1/M3, mid, LoRA rank 16 & 128 = 8 runs)
    for size in ("S2", "S3"):
        for method in ("M1", "M3"):
            for rank in (16, 128):
                runs.append(
                    RunSpec(
                        tier="D",
                        task="T1",
                        size=size,
                        method=method,
                        lr_code="mid",
                        seed=0,
                        lora_rank=rank,
                        execution_phase=5,
                        include_in_analysis=True,
                    )
                )

    # Apply budget cuts (never drop A-rep)
    if budget_cut_level >= 1:
        runs = [r for r in runs if r.tier != "D"]
    if budget_cut_level >= 2:
        runs = [r for r in runs if r.tier != "B"]
    if budget_cut_level >= 3:
        runs = [r for r in runs if not (r.tier == "A" and r.size == "S4" and r.lr_code == "low")]

    if tiers is not None:
        allowed = set(tiers)
        runs = [r for r in runs if r.tier in allowed]

    return runs


# Approximate per-run 8xH100 node-hour estimates calibrated to the brief's ~700 node-hour table
# (replaced by measured pilot throughput after Tier P completes).
_APPROX_TRAIN_NODE_HOURS_8XH100: dict[tuple[SizeCode, str, str], float] = {
    ("S1", "sft_rft", "T1"): 0.6,
    ("S1", "grpo", "T1"): 1.8,
    ("S1", "sft_rft", "T2"): 0.85,
    ("S1", "grpo", "T2"): 2.5,
    ("S2", "sft_rft", "T1"): 1.4,
    ("S2", "grpo", "T1"): 4.0,
    ("S2", "sft_rft", "T2"): 2.0,
    ("S2", "grpo", "T2"): 6.5,
    ("S3", "sft_rft", "T1"): 3.2,
    ("S3", "grpo", "T1"): 7.5,
    ("S3", "sft_rft", "T2"): 4.0,
    ("S3", "grpo", "T2"): 10.0,
    ("S4", "sft_rft", "T1"): 5.5,
    ("S4", "grpo", "T1"): 16.0,
    ("S5", "sft_rft", "T1"): 9.0,
    ("S5", "grpo", "T1"): 31.0,
}

_APPROX_MEAS_NODE_HOURS_8XH100: dict[SizeCode, float] = {
    "S1": 0.9,
    "S2": 1.6,
    "S3": 2.6,
    "S4": 3.8,  # With S4 cost-control sparse heavy evals
    "S5": 7.5,  # With S5 cost-control sparse heavy evals
}


def estimate_compute_budget(
    runs: list[RunSpec],
    gpus_per_node: int = 8,
) -> dict[str, object]:
    """Estimate training & measurement GPU-hours and node-hours for a selected run list.

    Baseline numbers match the brief's ~485 train + ~200 measurement = ~685 8xH100 node-hours
    for the full 96-run grid, scaled accurately to `gpus_per_node`.
    """
    by_tier: dict[str, dict[str, float]] = {}
    total_train_gpu_hrs = 0.0
    total_meas_gpu_hrs = 0.0

    for run in runs:
        base_train_nh = _APPROX_TRAIN_NODE_HOURS_8XH100.get((run.size, run.family, run.task), 2.0)
        if run.lean_mode:
            base_train_nh *= 0.08 if run.family == "sft_rft" else 0.033
        elif run.tier == "P":
            base_train_nh *= 0.20  # 200/1000 SFT, 100/500 GRPO
        if run.lora_rank is not None:
            base_train_nh *= 0.65  # LoRA backward/optimizer savings

        base_meas_nh = _APPROX_MEAS_NODE_HOURS_8XH100[run.size]
        if run.lean_mode:
            base_meas_nh *= 0.0625
        elif run.tier == "P":
            base_meas_nh *= 0.55

        train_gpu_hrs = base_train_nh * 8.0
        meas_gpu_hrs = base_meas_nh * 8.0
        total_train_gpu_hrs += train_gpu_hrs
        total_meas_gpu_hrs += meas_gpu_hrs

        t_rec = by_tier.setdefault(
            run.tier,
            {"runs": 0.0, "train_gpu_hours": 0.0, "meas_gpu_hours": 0.0},
        )
        t_rec["runs"] += 1.0
        t_rec["train_gpu_hours"] += train_gpu_hrs
        t_rec["meas_gpu_hours"] += meas_gpu_hrs

    scale = max(float(gpus_per_node), 1.0)
    return {
        "num_runs": len(runs),
        "num_analysis_runs": sum(1 for r in runs if r.include_in_analysis),
        "gpus_per_node": gpus_per_node,
        "train_gpu_hours": round(total_train_gpu_hrs, 1),
        "meas_gpu_hours": round(total_meas_gpu_hrs, 1),
        "total_gpu_hours": round(total_train_gpu_hrs + total_meas_gpu_hrs, 1),
        "train_node_hours": round(total_train_gpu_hrs / scale, 1),
        "meas_node_hours": round(total_meas_gpu_hrs / scale, 1),
        "total_node_hours": round((total_train_gpu_hrs + total_meas_gpu_hrs) / scale, 1),
        "by_tier": {
            t: {
                "runs": int(v["runs"]),
                "train_node_hours": round(v["train_gpu_hours"] / scale, 1),
                "meas_node_hours": round(v["meas_gpu_hours"] / scale, 1),
            }
            for t, v in by_tier.items()
        },
    }


def load_study_yaml(path: str | Path = "configs/study.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
