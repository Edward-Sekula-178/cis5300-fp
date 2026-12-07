"""Massively parallel Modal deployment for the KL-Forgetting Across Scale study.

Designed for <24h wall-clock completion via:
- Parallel Step-0 baselines across all model sizes simultaneously.
- Longest-Processing-Time-first (LPT) parallel fan-out across Modal H100 GPU containers.
- Pipelined async checkpoint measurement (spawns GPU measurement containers immediately
  as each checkpoint is saved & committed to the shared Modal Volume).
- Race-free atomic Parquet shard writing (`artifacts/metrics_shards/{checkpoint_id}.parquet`)
  merged deterministically into `metrics.parquet` + 7 figures + `REPORT.md`.
- Detached cloud orchestrator (`modal run --detach modal_app.py --stage full --budget-cut 3`)
  so your laptop does not need to stay open.

Quick commands:
  modal deploy modal_app.py
  modal run modal_app.py --stage freeze
  modal run modal_app.py --stage pilot
  modal run --detach modal_app.py --stage full --budget-cut 3
  modal run modal_app.py --stage status
  modal volume get kl-forgetting-study metrics.parquet ./metrics.parquet
  modal volume get kl-forgetting-study REPORT.md ./REPORT.md
  modal volume get kl-forgetting-study analysis ./analysis
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal

_LOCAL_SRC = Path(__file__).resolve().parent / "src"
if _LOCAL_SRC.exists() and str(_LOCAL_SRC) not in sys.path:
    sys.path.insert(0, str(_LOCAL_SRC))

APP_NAME = "kl-forgetting"
STUDY_MOUNT = "/vol/study"
HF_CACHE_MOUNT = "/root/.cache/huggingface"

app = modal.App(APP_NAME)

study_vol = modal.Volume.from_name("kl-forgetting-study", create_if_missing=True)
hf_cache_vol = modal.Volume.from_name("cis5300-hf-cache", create_if_missing=True)

COMMON_ENV = {
    "HF_HOME": HF_CACHE_MOUNT,
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "HF_ALLOW_CODE_EVAL": "1",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONPATH": "/app/src",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "gnubg")
    .pip_install(
        "numpy>=1.26",
        "scipy>=1.12",
        "pandas>=2.2",
        "pyarrow>=15.0",
        "pyyaml>=6.0",
        "pydantic>=2.6",
        "tqdm>=4.66",
        "datasets>=3.0",
        "transformers>=4.51",
        "huggingface_hub>=0.28",
        "hf_transfer>=0.1.9",
        "statsmodels>=0.14",
        "scikit-learn>=1.4",
        "matplotlib>=3.8",
        "seaborn>=0.13",
    )
    .env(COMMON_ENV)
    .add_local_dir("src", remote_path="/app/src")
    .add_local_dir("configs", remote_path="/app/configs")
    .add_local_dir("scripts", remote_path="/app/scripts")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "gnubg", "build-essential")
    .pip_install(
        "torch>=2.5",
        "vllm>=0.7",
        "transformers>=4.51",
        "datasets>=3.0",
        "accelerate>=1.0",
        "peft>=0.13",
        "safetensors>=0.4",
        "huggingface_hub>=0.28",
        "hf_transfer>=0.1.9",
        "wandb>=0.18",
        "lm-eval==0.4.7",
        "langdetect>=1.0.9",
        "immutabledict>=4.2.0",
        "nltk>=3.8",
        "numpy>=1.26",
        "scipy>=1.12",
        "pandas>=2.2",
        "pyarrow>=15.0",
        "pyyaml>=6.0",
        "pydantic>=2.6",
        "tqdm>=4.66",
        "statsmodels>=0.14",
        "scikit-learn>=1.4",
        "matplotlib>=3.8",
        "seaborn>=0.13",
    )
    .env(COMMON_ENV)
    .add_local_dir("src", remote_path="/app/src")
    .add_local_dir("configs", remote_path="/app/configs")
    .add_local_dir("scripts", remote_path="/app/scripts")
)

VOLUMES = {
    STUDY_MOUNT: study_vol,
    HF_CACHE_MOUNT: hf_cache_vol,
}


def _study_paths() -> dict[str, Path]:
    root = Path(STUDY_MOUNT)
    return {
        "root": root,
        "frozen": root / "artifacts" / "frozen",
        "datasets": root / "artifacts" / "datasets",
        "step0": root / "artifacts" / "step0",
        "checkpoints": root / "checkpoints",
        "evals": root / "evals",
        "metrics_shards": root / "artifacts" / "metrics_shards",
        "per_prompt_shards": root / "artifacts" / "per_prompt_shards",
        "metrics": root / "metrics.parquet",
        "per_prompt": root / "artifacts" / "per_prompt_kl.parquet",
        "runs_generated": root / "runs" / "generated",
        "analysis_figures": root / "analysis" / "figures",
        "analysis_tables": root / "analysis" / "tables",
        "report": root / "REPORT.md",
    }


def _select_train_fn(size: str, lean_mode: bool = False) -> modal.Function:
    if lean_mode:
        return {
            "S1": train_run_l40s,
            "S2": train_run_a100_1gpu,
            "S3": train_run_a100_2gpu,
            "S4": train_run_4gpu,
            "S5": train_run_8gpu,
        }[size]
    return {
        "S1": train_run_1gpu,
        "S2": train_run_1gpu,
        "S3": train_run_2gpu,
        "S4": train_run_4gpu,
        "S5": train_run_8gpu,
    }[size]


def _select_measure_fn(size: str, lean_mode: bool = False) -> modal.Function:
    if lean_mode:
        return {
            "S1": measure_ckpt_l40s,
            "S2": measure_ckpt_l40s,
            "S3": measure_ckpt_a100,
            "S4": measure_ckpt_1gpu,
            "S5": measure_ckpt_2gpu,
        }[size]
    return {
        "S1": measure_ckpt_1gpu,
        "S2": measure_ckpt_1gpu,
        "S3": measure_ckpt_1gpu,
        "S4": measure_ckpt_1gpu,
        "S5": measure_ckpt_2gpu,
    }[size]


def _select_step0_fn(size: str, lean_mode: bool = False) -> modal.Function:
    if lean_mode:
        return {
            "S1": step0_baseline_l40s,
            "S2": step0_baseline_l40s,
            "S3": step0_baseline_a100,
            "S4": step0_baseline_1gpu,
            "S5": step0_baseline_2gpu,
        }[size]
    return {
        "S1": step0_baseline_1gpu,
        "S2": step0_baseline_1gpu,
        "S3": step0_baseline_1gpu,
        "S4": step0_baseline_1gpu,
        "S5": step0_baseline_2gpu,
    }[size]


def _sort_runs_lpt(runs: list[Any]) -> list[Any]:
    """Longest-Processing-Time-first ordering to minimize parallel makespan."""
    size_weight = {"S5": 50, "S4": 40, "S3": 25, "S2": 12, "S1": 5}
    method_weight = {"M4": 4, "M3": 3, "M2": 2, "M1": 1}
    return sorted(
        runs,
        key=lambda r: (
            -(size_weight.get(r.size, 10) * method_weight.get(r.method, 1)),
            r.run_id,
        ),
    )


# ---------------------------------------------------------------------------
# Stage 1: Freeze Probes (P1-P4), Eval Subsets, Revisions & Training Parquets
# ---------------------------------------------------------------------------
@app.function(
    image=cpu_image,
    cpu=8.0,
    memory=32768,
    timeout=3600,
    volumes=VOLUMES,
)
def freeze_artifacts(
    mode: str = "full",
    t1_train_size: int = 64_000,
    p1_size: int = 512,
    force: bool = False,
) -> dict[str, Any]:
    study_vol.reload()
    paths = _study_paths()
    manifest_path = paths["frozen"] / "manifest.json"
    budgets_path = paths["datasets"] / "token_budgets.json"
    t1_train_path = paths["datasets"] / "T1_M1_train.parquet"
    if manifest_path.exists() and budgets_path.exists() and t1_train_path.exists() and not force:
        print(f"Frozen manifest and datasets already exist at {paths['frozen']}; skipping (pass force=True to rebuild).")
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    cmd = [
        sys.executable,
        "/app/scripts/01_freeze_artifacts.py",
        "--out-dir",
        str(paths["frozen"]),
        "--datasets-dir",
        str(paths["datasets"]),
        "--mode",
        mode,
        "--p1-size",
        str(p1_size),
        "--t1-train-size",
        str(t1_train_size),
    ]
    subprocess.run(cmd, check=True, cwd="/app")
    study_vol.commit()
    hf_cache_vol.commit()
    return json.loads(manifest_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Stage 2: Parallel Step-0 Baselines (Right-Sized per Model Scale)
# ---------------------------------------------------------------------------
def _exec_step0_impl(size: str, lean_mode: bool = False) -> dict[str, Any]:
    from kl_forgetting.measurement.engine import run_step0_baseline_for_size

    study_vol.reload()
    paths = _study_paths()

    def _commit_phase(phase: str) -> None:
        study_vol.commit()
        hf_cache_vol.commit()
        print(f"[step0:{size}] Committed volume after {phase}")

    res = run_step0_baseline_for_size(
        size=size,  # type: ignore[arg-type]
        frozen_dir=paths["frozen"],
        step0_root=paths["step0"],
        evals_root=paths["evals"],
        datasets_dir=paths["datasets"],
        device="cuda",
        on_phase_done=_commit_phase,
        lean_mode=lean_mode,
    )
    study_vol.commit()
    hf_cache_vol.commit()
    return res


@app.function(image=gpu_image, gpu="L40S", cpu=8.0, memory=65536, timeout=21600, volumes=VOLUMES)
def step0_baseline_l40s(size: str, lean_mode: bool = True) -> dict[str, Any]:
    return _exec_step0_impl(size, lean_mode=lean_mode)


@app.function(image=gpu_image, gpu="A100-80GB", cpu=8.0, memory=65536, timeout=21600, volumes=VOLUMES)
def step0_baseline_a100(size: str, lean_mode: bool = True) -> dict[str, Any]:
    return _exec_step0_impl(size, lean_mode=lean_mode)


@app.function(image=gpu_image, gpu="H100", cpu=8.0, memory=65536, timeout=21600, volumes=VOLUMES)
def step0_baseline_1gpu(size: str, lean_mode: bool = False) -> dict[str, Any]:
    return _exec_step0_impl(size, lean_mode=lean_mode)


@app.function(image=gpu_image, gpu="H100:2", cpu=16.0, memory=131072, timeout=28800, volumes=VOLUMES)
def step0_baseline_2gpu(size: str, lean_mode: bool = False) -> dict[str, Any]:
    return _exec_step0_impl(size, lean_mode=lean_mode)


@app.function(image=gpu_image, gpu="H100:4", cpu=32.0, memory=262144, timeout=36000, volumes=VOLUMES)
def step0_baseline_4gpu(size: str, lean_mode: bool = False) -> dict[str, Any]:
    return _exec_step0_impl(size, lean_mode=lean_mode)


# ---------------------------------------------------------------------------
# Stage 3: Parallel Training Workers with Pipelined Async Measurement Spawning
# ---------------------------------------------------------------------------
def _exec_train_impl(
    run_id: str,
    spawn_measurements: bool = True,
    budget_cut_level: int = 4,
) -> dict[str, Any]:
    from kl_forgetting.config import build_run_grid
    from kl_forgetting.training.exec_runner import execute_training_run

    study_vol.reload()
    paths = _study_paths()
    runs = {r.run_id: r for r in build_run_grid(budget_cut_level=budget_cut_level)}
    run = runs[run_id]
    lean_mode = run.lean_mode
    measure_fn = _select_measure_fn(run.size, lean_mode=lean_mode)
    spawned_call_ids: list[str] = []

    def _on_ckpt(rid: str, step: int, ckpt_dir: Path) -> None:
        study_vol.commit()
        if spawn_measurements:
            call = measure_fn.spawn(rid, int(step), True, budget_cut_level)
            spawned_call_ids.append(str(call.object_id))
            print(f"[{rid}] Committed step_{step} and spawned async measurement {call.object_id}")

    res = execute_training_run(
        run_id=run_id,
        datasets_dir=paths["datasets"],
        checkpoints_root=paths["checkpoints"],
        on_checkpoint=_on_ckpt,
        budget_cut_level=budget_cut_level,
    )
    study_vol.commit()
    hf_cache_vol.commit()
    res["spawned_measurement_calls"] = spawned_call_ids
    return res


@app.function(
    image=gpu_image,
    gpu="L40S",
    cpu=8.0,
    memory=65536,
    timeout=43200,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def train_run_l40s(
    run_id: str,
    spawn_measurements: bool = True,
    budget_cut_level: int = 4,
) -> dict[str, Any]:
    return _exec_train_impl(run_id, spawn_measurements=spawn_measurements, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=43200,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def train_run_a100_1gpu(
    run_id: str,
    spawn_measurements: bool = True,
    budget_cut_level: int = 4,
) -> dict[str, Any]:
    return _exec_train_impl(run_id, spawn_measurements=spawn_measurements, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="A100-80GB:2",
    cpu=16.0,
    memory=131072,
    timeout=57600,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def train_run_a100_2gpu(
    run_id: str,
    spawn_measurements: bool = True,
    budget_cut_level: int = 4,
) -> dict[str, Any]:
    return _exec_train_impl(run_id, spawn_measurements=spawn_measurements, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="H100",
    cpu=8.0,
    memory=65536,
    timeout=43200,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def train_run_1gpu(
    run_id: str,
    spawn_measurements: bool = True,
    budget_cut_level: int = 3,
) -> dict[str, Any]:
    return _exec_train_impl(run_id, spawn_measurements=spawn_measurements, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="H100:2",
    cpu=16.0,
    memory=131072,
    timeout=57600,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def train_run_2gpu(
    run_id: str,
    spawn_measurements: bool = True,
    budget_cut_level: int = 3,
) -> dict[str, Any]:
    return _exec_train_impl(run_id, spawn_measurements=spawn_measurements, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="H100:4",
    cpu=32.0,
    memory=262144,
    timeout=72000,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def train_run_4gpu(
    run_id: str,
    spawn_measurements: bool = True,
    budget_cut_level: int = 3,
) -> dict[str, Any]:
    return _exec_train_impl(run_id, spawn_measurements=spawn_measurements, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="H100:8",
    cpu=64.0,
    memory=524288,
    timeout=86400,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def train_run_8gpu(
    run_id: str,
    spawn_measurements: bool = True,
    budget_cut_level: int = 0,
) -> dict[str, Any]:
    return _exec_train_impl(run_id, spawn_measurements=spawn_measurements, budget_cut_level=budget_cut_level)


# ---------------------------------------------------------------------------
# Stage 4: Parallel Checkpoint Measurement Workers (Race-Free Shard Output)
# ---------------------------------------------------------------------------
def _exec_measure_impl(
    run_id: str,
    step: int,
    skip_if_exists: bool = True,
    budget_cut_level: int = 4,
) -> dict[str, Any]:
    from kl_forgetting.config import build_run_grid
    from kl_forgetting.measurement.engine import measure_checkpoint

    study_vol.reload()
    paths = _study_paths()
    runs = {r.run_id: r for r in build_run_grid(budget_cut_level=budget_cut_level)}
    run = runs[run_id]
    ckpt_path = paths["checkpoints"] / run_id / f"step_{step}"
    if step > 0 and not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found on volume: {ckpt_path}")

    rows = measure_checkpoint(
        run=run,
        step=step,
        checkpoint_path=ckpt_path,
        frozen_dir=paths["frozen"],
        step0_root=paths["step0"],
        metrics_parquet=paths["metrics"],
        per_prompt_parquet=paths["per_prompt"],
        evals_root=paths["evals"],
        device="cuda",
        metrics_shard_dir=paths["metrics_shards"],
        per_prompt_shard_dir=paths["per_prompt_shards"],
        skip_if_exists=skip_if_exists,
    )
    study_vol.commit()
    return {"checkpoint_id": run.checkpoint_id(step), "n_rows": len(rows)}


@app.function(
    image=gpu_image,
    gpu="L40S",
    cpu=8.0,
    memory=65536,
    timeout=14400,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def measure_ckpt_l40s(
    run_id: str,
    step: int,
    skip_if_exists: bool = True,
    budget_cut_level: int = 4,
) -> dict[str, Any]:
    return _exec_measure_impl(run_id, step, skip_if_exists=skip_if_exists, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=14400,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def measure_ckpt_a100(
    run_id: str,
    step: int,
    skip_if_exists: bool = True,
    budget_cut_level: int = 4,
) -> dict[str, Any]:
    return _exec_measure_impl(run_id, step, skip_if_exists=skip_if_exists, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="H100",
    cpu=8.0,
    memory=65536,
    timeout=14400,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def measure_ckpt_1gpu(
    run_id: str,
    step: int,
    skip_if_exists: bool = True,
    budget_cut_level: int = 3,
) -> dict[str, Any]:
    return _exec_measure_impl(run_id, step, skip_if_exists=skip_if_exists, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="H100:2",
    cpu=16.0,
    memory=131072,
    timeout=18000,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def measure_ckpt_2gpu(
    run_id: str,
    step: int,
    skip_if_exists: bool = True,
    budget_cut_level: int = 3,
) -> dict[str, Any]:
    return _exec_measure_impl(run_id, step, skip_if_exists=skip_if_exists, budget_cut_level=budget_cut_level)


@app.function(
    image=gpu_image,
    gpu="H100:4",
    cpu=32.0,
    memory=262144,
    timeout=21600,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    volumes=VOLUMES,
)
def measure_ckpt_4gpu(
    run_id: str,
    step: int,
    skip_if_exists: bool = True,
    budget_cut_level: int = 3,
) -> dict[str, Any]:
    return _exec_measure_impl(run_id, step, skip_if_exists=skip_if_exists, budget_cut_level=budget_cut_level)


# ---------------------------------------------------------------------------
# Stage 5: Shard Merge, Pilot Gate, Full Analysis (H1-H6 + 7 Figs + REPORT.md)
# ---------------------------------------------------------------------------
@app.function(image=cpu_image, cpu=8.0, memory=32768, timeout=3600, volumes=VOLUMES)
def merge_and_analyze(
    budget_cut_level: int = 4,
    prune_after: bool = False,
) -> dict[str, Any]:
    from kl_forgetting.measurement.runner import merge_parquet_shards
    from kl_forgetting.training.launcher import generate_run_artifacts

    study_vol.reload()
    paths = _study_paths()

    merged_metrics = merge_parquet_shards(
        paths["metrics_shards"],
        paths["metrics"],
        dedup_cols=["checkpoint_id", "probe", "metric_name"],
    )
    merged_pp = merge_parquet_shards(
        paths["per_prompt_shards"],
        paths["per_prompt"],
        dedup_cols=["checkpoint_id", "probe", "direction", "prompt_id", "sample_index"],
    )
    if merged_metrics is None:
        return {"status": "no_shards_found", "metrics_path": None}

    # Record resolved budget estimate for automatic REPORT.md deviation tracking
    import os

    os.chdir("/app")
    generate_run_artifacts(
        out_dir=paths["runs_generated"],
        budget_cut_level=budget_cut_level,
        n_gpus_per_node=4,
    )
    budget_json = paths["runs_generated"] / "budget_estimate.json"

    cmd = [
        sys.executable,
        "/app/scripts/06_run_analysis.py",
        "--metrics",
        str(paths["metrics"]),
        "--figures-dir",
        str(paths["analysis_figures"]),
        "--tables-dir",
        str(paths["analysis_tables"]),
        "--report-out",
        str(paths["report"]),
        "--budget-estimate",
        str(budget_json),
    ]
    subprocess.run(cmd, check=True, cwd="/app")

    if prune_after:
        subprocess.run(
            [
                sys.executable,
                "/app/scripts/07_prune_checkpoints.py",
                "--metrics",
                str(paths["metrics"]),
                "--checkpoints-root",
                str(paths["checkpoints"]),
                "--execute",
            ],
            check=True,
            cwd="/app",
        )

    study_vol.commit()
    return {
        "status": "ok",
        "metrics_path": str(merged_metrics),
        "per_prompt_path": str(merged_pp) if merged_pp else None,
        "report_path": str(paths["report"]),
    }


@app.function(image=cpu_image, cpu=4.0, memory=16384, timeout=1800, volumes=VOLUMES)
def check_pilot_gate_remote() -> dict[str, Any]:
    from kl_forgetting.measurement.runner import merge_parquet_shards

    study_vol.reload()
    paths = _study_paths()
    merged = merge_parquet_shards(
        paths["metrics_shards"],
        paths["metrics"],
        dedup_cols=["checkpoint_id", "probe", "metric_name"],
    )
    if merged is None:
        return {"passed": False, "messages": ["No pilot metric shards found."]}

    nf_path = paths["step0"] / "S1" / "noise_floors.json"
    nf_data = json.loads(nf_path.read_text(encoding="utf-8")) if nf_path.exists() else {}
    p1_floor = float(nf_data.get("P1", nf_data.get("P2", 1e-6)))

    cmd = [
        sys.executable,
        "/app/scripts/04_check_pilot.py",
        "--pilot-metrics",
        str(paths["metrics"]),
        "--base-rerun-a",
        str(paths["step0"] / "S1" / "base_scores.json"),
        "--base-rerun-b",
        str(paths["step0"] / "S1" / "base_scores_rerun_b.json"),
        "--noise-floor-p1",
        str(p1_floor),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd="/app", check=False)
    study_vol.commit()
    return {
        "passed": proc.returncode == 0,
        "noise_floor_p1": p1_floor,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


@app.function(image=cpu_image, cpu=2.0, memory=8192, timeout=600, volumes=VOLUMES)
def get_study_status(budget_cut_level: int = 4) -> dict[str, Any]:
    from kl_forgetting.config import build_run_grid

    study_vol.reload()
    paths = _study_paths()
    runs = build_run_grid(budget_cut_level=budget_cut_level)
    total_ckpts = sum(len(r.checkpoint_steps) for r in runs)
    done_runs = 0
    done_ckpts = 0
    measured_shards = (
        {p.stem for p in paths["metrics_shards"].glob("*.parquet")}
        if paths["metrics_shards"].exists()
        else set()
    )
    for r in runs:
        final_dir = paths["checkpoints"] / r.run_id / f"step_{r.total_steps}"
        if final_dir.exists():
            done_runs += 1
        for s in r.checkpoint_steps:
            if s == 0 or (paths["checkpoints"] / r.run_id / f"step_{s}").exists():
                done_ckpts += 1

    step0_done = (
        sorted(p.name for p in paths["step0"].iterdir() if (p / "base_scores.json").exists())
        if paths["step0"].exists()
        else []
    )
    return {
        "budget_cut_level": budget_cut_level,
        "frozen_ready": (paths["frozen"] / "manifest.json").exists(),
        "step0_completed_sizes": step0_done,
        "total_runs": len(runs),
        "completed_runs": done_runs,
        "total_checkpoints": total_ckpts,
        "saved_checkpoints": done_ckpts,
        "measured_checkpoint_shards": len(measured_shards),
        "report_exists": paths["report"].exists(),
    }


# ---------------------------------------------------------------------------
# Cloud Orchestrator (Detached End-to-End Parallel Execution)
# ---------------------------------------------------------------------------
@app.function(image=cpu_image, cpu=4.0, memory=16384, timeout=86400, volumes=VOLUMES)
def orchestrate_study(
    budget_cut_level: int = 4,
    tiers: list[str] | None = None,
    sizes: list[str] | None = None,
    skip_pilot_gate: bool = False,
    prune_after: bool = False,
) -> dict[str, Any]:
    """Run the complete study end-to-end inside Modal with maximal GPU parallelism."""
    from kl_forgetting.config import build_run_grid

    lean_mode = budget_cut_level >= 4

    # 1. Freeze probes & datasets
    print("=== Stage 1: Freezing probes P1-P4, eval splits & datasets ===")
    freeze_artifacts.remote(mode="full")

    selected_runs = build_run_grid(tiers=tiers, budget_cut_level=budget_cut_level)  # type: ignore[arg-type]
    if sizes:
        allowed_sizes = set(sizes)
        selected_runs = [r for r in selected_runs if r.size in allowed_sizes]

    needed_sizes = sorted({r.size for r in selected_runs} | {"S1"})

    # 2. Parallel Step-0 baselines across all required sizes
    print(f"=== Stage 2: Launching Step-0 baselines in parallel for {needed_sizes} (lean_mode={lean_mode}) ===")
    s0_calls = [_select_step0_fn(sz, lean_mode=lean_mode).spawn(sz, lean_mode) for sz in needed_sizes]
    s0_results = [c.get() for c in s0_calls]
    print(f"Step-0 completed for {len(s0_results)} sizes.")

    # 3. Tier P pilot + gate check (skipped automatically in lean budget_cut_level=4)
    pilot_runs = [r for r in selected_runs if r.tier == "P"]
    if pilot_runs and not skip_pilot_gate:
        print(f"=== Stage 3: Launching {len(pilot_runs)} Tier P pilot runs in parallel ===")
        p_calls = [
            _select_train_fn(r.size, lean_mode=r.lean_mode).spawn(r.run_id, True, budget_cut_level)
            for r in pilot_runs
        ]
        p_results = [c.get() for c in p_calls]
        # Ensure all pilot checkpoints are measured before running the gate
        p_meas_calls = [
            _select_measure_fn(r.size, lean_mode=r.lean_mode).spawn(r.run_id, int(s), True, budget_cut_level)
            for r in pilot_runs
            for s in r.checkpoint_steps
        ]
        for c in p_meas_calls:
            c.get()
        gate = check_pilot_gate_remote.remote()
        print(gate.get("stdout", ""))
        if not gate["passed"]:
            raise RuntimeError(f"Tier P pilot gate FAILED — stopping before full grid:\n{gate}")
        print(f"Pilot gate PASSED ({len(p_results)} runs verified).")

    # 4. Launch all analysis runs in LPT order (longest runs first) with pipelined measurements!
    analysis_runs = _sort_runs_lpt([r for r in selected_runs if r.tier != "P"])
    print(f"=== Stage 4: Launching {len(analysis_runs)} analysis runs in parallel (LPT order) ===")
    train_calls = [
        (r, _select_train_fn(r.size, lean_mode=r.lean_mode).spawn(r.run_id, True, budget_cut_level))
        for r in analysis_runs
    ]
    completed_runs: list[str] = []
    failed_runs: list[tuple[str, str]] = []
    for r, call in train_calls:
        try:
            call.get()
            completed_runs.append(r.run_id)
        except Exception as exc:  # noqa: BLE001
            failed_runs.append((r.run_id, str(exc)))
            print(f"[WARN] Training failed for {r.run_id}: {exc}")

    # 5. Sweep any checkpoints whose pipelined measurement hasn't landed yet
    print("=== Stage 5: Sweeping any remaining unmeasured checkpoints in parallel ===")
    meas_calls = [
        (
            r.checkpoint_id(s),
            _select_measure_fn(r.size, lean_mode=r.lean_mode).spawn(r.run_id, int(s), True, budget_cut_level),
        )
        for r in analysis_runs
        if r.run_id in set(completed_runs)
        for s in r.checkpoint_steps
    ]
    failed_meas: list[tuple[str, str]] = []
    for cid, call in meas_calls:
        try:
            call.get()
        except Exception as exc:  # noqa: BLE001
            failed_meas.append((cid, str(exc)))
            print(f"[WARN] Measurement failed for {cid}: {exc}")

    # 6. Merge shards, run H1-H6 stats, generate 7 figures & REPORT.md
    print("=== Stage 6: Merging shards & generating figures + REPORT.md ===")
    analysis_res = merge_and_analyze.remote(
        budget_cut_level=budget_cut_level,
        prune_after=prune_after,
    )
    return {
        "completed_runs": len(completed_runs),
        "failed_runs": failed_runs,
        "failed_measurements": failed_meas,
        "analysis": analysis_res,
    }


# ---------------------------------------------------------------------------
# Local CLI Entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    stage: str = "status",
    budget_cut: int = 4,
    tiers: str = "",
    sizes: str = "",
    mode: str = "full",
    skip_pilot_gate: bool = False,
    prune_after: bool = False,
    force: bool = False,
) -> None:
    """CLI dispatcher for Modal execution.

    Stages:
      status  - Print live volume progress
      freeze  - Stage 1: freeze & hash P1-P4, eval splits, datasets
      step0   - Stage 2: parallel Step-0 baselines across sizes
      pilot   - Stage 3: 4 Tier P runs + measurements + pilot gate
      train   - Stage 4: parallel training (+ pipelined async measurements)
      measure - Stage 5: sweep unmeasured checkpoints in parallel
      analyze - Stage 6: merge shards -> metrics.parquet, 7 figures, REPORT.md
      full    - End-to-end detached cloud orchestrator (recommended with --detach)
    """
    from kl_forgetting.config import build_run_grid

    lean_mode = budget_cut >= 4
    tier_list = [t.strip() for t in tiers.split(",") if t.strip()] or None
    size_list = [s.strip() for s in sizes.split(",") if s.strip()] or None

    if stage == "status":
        print(json.dumps(get_study_status.remote(budget_cut_level=budget_cut), indent=2))
        return

    if stage == "freeze":
        res = freeze_artifacts.remote(mode=mode, force=force)
        print(f"Frozen manifest SHA-256: {res.get('manifest_sha256')}")
        return

    if stage == "step0":
        default_sizes = (
            ["S1", "S2", "S3"]
            if budget_cut >= 4
            else (["S1", "S2", "S3", "S4"] if budget_cut >= 2 else ["S1", "S2", "S3", "S4", "S5"])
        )
        target_sizes = size_list or default_sizes
        calls = [_select_step0_fn(sz, lean_mode=lean_mode).spawn(sz, lean_mode) for sz in target_sizes]
        out = [c.get() for c in calls]
        print(json.dumps(out, indent=2))
        return

    if stage == "pilot":
        runs = build_run_grid(tiers=["P"])
        t_calls = [_select_train_fn(r.size, lean_mode=lean_mode).spawn(r.run_id, True, 0) for r in runs]
        for c in t_calls:
            c.get()
        m_calls = [
            _select_measure_fn(r.size, lean_mode=lean_mode).spawn(r.run_id, int(s), True, 0)
            for r in runs
            for s in r.checkpoint_steps
        ]
        for c in m_calls:
            c.get()
        gate = check_pilot_gate_remote.remote()
        print(json.dumps(gate, indent=2))
        return

    if stage == "train":
        runs = build_run_grid(tiers=tier_list, budget_cut_level=budget_cut)  # type: ignore[arg-type]
        if size_list:
            runs = [r for r in runs if r.size in set(size_list)]
        ordered = _sort_runs_lpt(runs)
        calls = [
            _select_train_fn(r.size, lean_mode=r.lean_mode).spawn(r.run_id, True, budget_cut)
            for r in ordered
        ]
        res = [c.get() for c in calls]
        print(f"Completed {len(res)} training runs.")
        return

    if stage == "measure":
        runs = build_run_grid(tiers=tier_list, budget_cut_level=budget_cut)  # type: ignore[arg-type]
        if size_list:
            runs = [r for r in runs if r.size in set(size_list)]
        calls = [
            _select_measure_fn(r.size, lean_mode=r.lean_mode).spawn(r.run_id, int(s), True, budget_cut)
            for r in runs
            for s in r.checkpoint_steps
        ]
        res = [c.get() for c in calls]
        print(f"Measured {len(res)} checkpoints.")
        return

    if stage == "analyze":
        res = merge_and_analyze.remote(budget_cut_level=budget_cut, prune_after=prune_after)
        print(json.dumps(res, indent=2))
        return

    if stage == "full":
        res = orchestrate_study.remote(
            budget_cut_level=budget_cut,
            tiers=tier_list,
            sizes=size_list,
            skip_pilot_gate=skip_pilot_gate,
            prune_after=prune_after,
        )
        print(json.dumps(res, indent=2))
        return

    raise SystemExit(f"Unknown stage '{stage}'. Choose from: status, freeze, step0, pilot, train, measure, analyze, full.")
