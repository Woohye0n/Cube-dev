"""Training utilities shared by the JEPA / VoCo pretraining and the finetune trainers.

Moved verbatim out of the retired pixel-level trainer (cube/training/flow_matching_train.py, deleted
2026-10-26 at the user's request) together with that module's two import-time side effects, which every
importer relied on: the MONAI / CUDA deprecation-warning filter and torch.multiprocessing's "file_system"
sharing strategy (DataLoader workers pass tensors through files rather than file descriptors).
"""
import warnings

# Suppress a noisy MONAI/CUDA deprecation warning emitted during import on this environment.
warnings.filterwarnings(
    "ignore",
    message=(
        r"The cuda\.cudart module is deprecated and will be removed in a future release, "
        r"please switch to use the cuda\.bindings\.runtime module instead\."
    ),
    category=FutureWarning,
)

import argparse
import json
import math
import os
import random
from datetime import timedelta
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cube.cli.train_args import DEFAULT_TASK_SAMPLING_WEIGHTS

try:
    mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_distributed(device_type: str, timeout_minutes: int) -> tuple[bool, int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0, 1, 0
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    backend = "nccl" if device_type == "cuda" else "gloo"
    timeout = timedelta(minutes=max(1, int(timeout_minutes)))
    init_kwargs: dict[str, Any] = {
        "backend": backend,
        "init_method": "env://",
        "timeout": timeout,
    }
    if backend == "nccl" and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        init_kwargs["device_id"] = torch.device("cuda", local_rank)
    try:
        dist.init_process_group(**init_kwargs)
    except TypeError:
        # Older PyTorch builds do not accept device_id.
        init_kwargs.pop("device_id", None)
        dist.init_process_group(**init_kwargs)
    return True, rank, world_size, local_rank

def cleanup_distributed(is_distributed: bool) -> None:
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()

def write_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")

def parse_sparse_keep_levels(raw_levels: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    levels = tuple(int(v) for v in raw_levels)
    if not levels:
        raise ValueError("sparse_keep_levels must not be empty")
    if any(v <= 1 for v in levels):
        raise ValueError(f"All sparse keep levels must be > 1, got {levels}")
    return levels

def parse_sparse_keep_weights(
    raw_weights: Optional[list[float] | tuple[float, ...]],
    expected_len: int,
) -> Optional[tuple[float, ...]]:
    if raw_weights is None:
        return None
    weights = tuple(float(v) for v in raw_weights)
    if len(weights) != int(expected_len):
        raise ValueError(
            f"sparse_keep_weights length must match sparse_keep_levels: "
            f"expected {expected_len}, got {len(weights)}"
        )
    if any(v < 0 for v in weights):
        raise ValueError(f"All sparse_keep_weights must be >= 0, got {weights}")
    if sum(weights) <= 0:
        raise ValueError(f"At least one sparse_keep_weight must be > 0, got {weights}")
    return weights

def parse_task_sampling_weights(
    raw_weights: Optional[list[float] | tuple[float, ...]],
) -> tuple[float, ...]:
    if raw_weights is None:
        return DEFAULT_TASK_SAMPLING_WEIGHTS
    weights = tuple(float(v) for v in raw_weights)
    if len(weights) < 2 or len(weights) > 10:
        raise ValueError(
            "task_sampling_weights must contain between two and ten values: "
            "[slice_thickness, motion_mri, b0_inhomogeneity, b1_inhomogeneity, "
            "metal_artifact, low_dose_ct, motion_ct, gibbs_ringing, wrap_around, "
            "susceptibility]. Missing trailing task weights are padded with zero."
        )
    # Pad short inputs to SEVEN, not eight. The 8th slot (Gibbs) is only wired into
    # jepa_train's task list; flow_matching_train still builds a 7-tuple of task ids, and
    # padding everyone to 8 would hand it a length mismatch on every existing launcher.
    # Passing 8 explicitly is therefore JEPA-only for now.
    if len(weights) < 7:
        weights = weights + (0.0,) * (7 - len(weights))
    if any(v < 0 for v in weights):
        raise ValueError(f"All task_sampling_weights must be >= 0, got {weights}")
    if sum(weights) <= 0:
        raise ValueError(f"At least one task_sampling_weight must be > 0, got {weights}")
    return weights

def get_fixed_input_size(args: argparse.Namespace) -> tuple[int, int, int]:
    return (int(args.input_depth), int(args.input_height), int(args.input_width))

def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(int(total_steps), 1)
    warmup_steps = min(max(int(warmup_steps), 0), total_steps - 1)
    min_lr_ratio = max(0.0, min(1.0, min_lr_ratio))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = max(0.0, min(1.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

def compute_grad_norm(parameters: List[torch.nn.Parameter]) -> float:
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    return float(torch.norm(torch.stack([g.norm(2) for g in grads]), 2).item())


__all__ = ["set_seed", "setup_distributed", "cleanup_distributed", "write_jsonl", "parse_sparse_keep_levels", "parse_sparse_keep_weights", "parse_task_sampling_weights", "get_fixed_input_size", "build_warmup_cosine_scheduler", "compute_grad_norm"]
