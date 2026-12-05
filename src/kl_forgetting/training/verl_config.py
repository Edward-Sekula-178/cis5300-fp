"""Compile RunSpec objects into exact verl YAML configs and CLI commands."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from kl_forgetting.config import RunSpec


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _choose_micro_batch_per_gpu(global_batch: int, total_gpus: int, params_b: float) -> int:
    """Choose largest valid micro-batch size per GPU dividing global_batch / total_gpus."""
    per_gpu_target = max(1, global_batch // max(total_gpus, 1))
    cap = 4 if params_b <= 4.0 else (2 if params_b <= 8.0 else 1)
    for mb in range(min(cap, per_gpu_target), 0, -1):
        if global_batch % (mb * max(total_gpus, 1)) == 0:
            return mb
    return 1


def build_verl_config(
    run: RunSpec,
    train_data_path: str,
    val_data_path: str,
    output_root: str = "checkpoints",
    n_gpus_per_node: int = 8,
    nnodes: int = 1,
    base_config_dir: str | Path = "configs/verl",
) -> dict[str, Any]:
    """Map a RunSpec onto a fully resolved verl SFT or GRPO configuration dictionary."""
    base_dir = Path(base_config_dir)
    ckpt_dir = str(Path(output_root) / run.run_id)
    total_gpus = max(1, n_gpus_per_node * nnodes)
    mb_per_gpu = _choose_micro_batch_per_gpu(64, total_gpus, run.model.params_b)

    if run.family == "sft_rft":
        cfg = copy.deepcopy(_load_yaml(base_dir / "sft_base.yaml"))
        cfg["data"]["train_files"] = train_data_path
        cfg["data"]["val_files"] = val_data_path
        cfg["data"]["train_batch_size"] = 64
        cfg["data"]["micro_batch_size_per_gpu"] = mb_per_gpu
        cfg["data"]["max_length"] = 2048
        cfg["data"]["apply_chat_template_kwargs"] = {"enable_thinking": False}

        cfg["model"]["partial_pretrain"] = run.model.hf_id
        cfg["model"]["lora_rank"] = run.lora_rank or 0
        cfg["model"]["lora_alpha"] = run.lora_alpha
        cfg["model"]["target_modules"] = "all-linear"
        cfg["model"].setdefault("fsdp_config", {}).update(
            {
                "model_dtype": "bf16",
                "master_weight_dtype": "fp32",
                "optimizer_state_dtype": "fp32",
            }
        )

        cfg["optim"]["lr"] = run.learning_rate
        cfg["optim"]["betas"] = [0.9, 0.95]
        cfg["optim"]["eps"] = 1.0e-8
        cfg["optim"]["weight_decay"] = 0.0
        cfg["optim"]["lr_scheduler"] = "constant_with_warmup"
        cfg["optim"]["warmup_steps_ratio"] = 20.0 / float(run.total_steps)
        cfg["optim"]["clip_grad"] = 1.0

        cfg["trainer"]["project_name"] = "kl-forgetting"
        cfg["trainer"]["experiment_name"] = run.run_id
        cfg["trainer"]["default_local_dir"] = ckpt_dir
        cfg["trainer"]["total_training_steps"] = run.total_steps
        cfg["trainer"]["seed"] = run.seed
        cfg["trainer"]["save_checkpoint_steps"] = list(run.checkpoint_steps)
        if run.method == "M2":
            cfg["rft"] = {
                "samples_per_prompt": 16,
                "temperature": 1.0,
                "refresh_every_steps": 100,
                "match_m1_tokens": True,
            }
        cfg["study_metadata"] = run.to_dict()
        return cfg

    # GRPO (M3 / M4)
    cfg = copy.deepcopy(_load_yaml(base_dir / "grpo_base.yaml"))
    cfg["data"]["train_files"] = train_data_path
    cfg["data"]["val_files"] = val_data_path
    cfg["data"]["train_batch_size"] = 64
    cfg["data"]["max_response_length"] = run.max_new_tokens
    cfg["data"]["apply_chat_template_kwargs"] = {"enable_thinking": False}

    cfg["algorithm"]["adv_estimator"] = "grpo"
    cfg["algorithm"]["norm_adv_by_std_in_grpo"] = False
    cfg["algorithm"]["use_kl_in_reward"] = False

    cfg["actor_rollout_ref"]["model"]["path"] = run.model.hf_id
    cfg["actor_rollout_ref"]["model"]["lora_rank"] = run.lora_rank or 0
    cfg["actor_rollout_ref"]["model"]["lora_alpha"] = run.lora_alpha
    cfg["actor_rollout_ref"]["model"]["target_modules"] = "all-linear"

    actor = cfg["actor_rollout_ref"]["actor"]
    actor["ppo_mini_batch_size"] = 64
    actor["ppo_micro_batch_size_per_gpu"] = mb_per_gpu
    actor["ppo_epochs"] = 1
    actor["clip_ratio"] = 0.2
    actor["loss_agg_mode"] = "seq-mean-token-sum-norm"
    actor["use_kl_loss"] = run.method == "M4"
    actor["kl_loss_coef"] = run.kl_beta
    actor["kl_loss_type"] = "low_var_kl"  # Schulman k3 estimator
    actor["grad_clip"] = 1.0
    actor["optim"]["lr"] = run.learning_rate
    actor["optim"]["betas"] = [0.9, 0.95]
    actor["optim"]["eps"] = 1.0e-8
    actor["optim"]["weight_decay"] = 0.0
    actor["optim"]["lr_warmup_steps"] = 20
    actor["optim"]["warmup_style"] = "constant"
    actor.setdefault("fsdp_config", {}).update(
        {
            "model_dtype": "bf16",
            "master_weight_dtype": "fp32",
            "optimizer_state_dtype": "fp32",
        }
    )

    rollout = cfg["actor_rollout_ref"]["rollout"]
    rollout["n"] = 8
    rollout["temperature"] = 1.0
    rollout["top_p"] = 1.0
    rollout["top_k"] = -1
    rollout["response_length"] = run.max_new_tokens
    rollout["tensor_model_parallel_size"] = (
        1 if run.model.params_b <= 4.0 else min(n_gpus_per_node, 2 if run.model.params_b <= 8.0 else 4)
    )
    if run.task == "T1":
        rollout["self_play"] = {
            "enabled": True,
            "self_play_prob": 0.80,
            "frozen_base_opponent_prob": 0.20,
            "opponent_base_model": run.model.hf_id,
            "illegal_move_reward": -0.5,
            "manager_class": "kl_forgetting.training.self_play.T1SelfPlayRolloutManager",
        }

    cfg["trainer"]["project_name"] = "kl-forgetting"
    cfg["trainer"]["experiment_name"] = run.run_id
    cfg["trainer"]["default_local_dir"] = ckpt_dir
    cfg["trainer"]["total_training_steps"] = run.total_steps
    cfg["trainer"]["n_gpus_per_node"] = n_gpus_per_node
    cfg["trainer"]["nnodes"] = nnodes
    cfg["trainer"]["seed"] = run.seed
    cfg["trainer"]["save_checkpoint_steps"] = list(run.checkpoint_steps)
    cfg["study_metadata"] = run.to_dict()
    return cfg


def write_verl_config(cfg: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def build_verl_command(run: RunSpec, config_path: str | Path, n_gpus_per_node: int = 8) -> list[str]:
    """Return the exact command list to launch training via verl (or M2 iterative RFT driver)."""
    cfg_path = Path(config_path)
    if run.method == "M2":
        return [
            "python3",
            "-m",
            "kl_forgetting.training.rft_driver",
            "--run-id",
            run.run_id,
            "--config",
            str(cfg_path.resolve()),
            "--prompt-pool",
            f"artifacts/datasets/{run.task}_M1_train.parquet",
            "--token-budgets",
            "artifacts/datasets/token_budgets.json",
            "--gpus-per-node",
            str(n_gpus_per_node),
        ]
    if run.family == "sft_rft":
        return [
            "torchrun",
            f"--nproc_per_node={n_gpus_per_node}",
            "-m",
            "verl.trainer.fsdp_sft_trainer",
            f"--config-path={cfg_path.parent.resolve()}",
            f"--config-name={cfg_path.stem}",
        ]
    return [
        "python3",
        "-m",
        "verl.trainer.main_ppo",
        f"--config-path={cfg_path.parent.resolve()}",
        f"--config-name={cfg_path.stem}",
    ]
