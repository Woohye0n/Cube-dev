"""Pieces shared by finetune/segmentation and finetune/classification: the Cube encoder, the schedule, the step-indexed
batch sampler and the run records."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Sampler

REPO = Path(__file__).resolve().parents[1]
# the EMA target encoder of checkpoints/jepa_primusm_ras2mm_261023/step55495.pt
# (scripts/release/export_jepa_target_encoder.py)
CUBE_ENCODER = REPO / "checkpoints/brats_cmp_assets/ours_final_step55495_target_encoder.pt"
# Primus-M as pretrained: 3D RoPE only (no absolute positions), LayerScale 0.1, no register tokens
PRIMUS_M = dict(embed_dim=864, patch_embed_size=(8, 8, 8), num_classes=3, eva_depth=16, eva_numheads=12,
                use_abs_pos_embed=False, use_rot_pos_emb=True, drop_path_rate=0.0, init_values=0.1,
                scale_attn_inner=True, num_register_tokens=0)
EMBED_DIM = PRIMUS_M["embed_dim"]
GLOBAL_BATCH = 16


# ---------------------------------------------------------------------------------------------------- the encoder
def load_encoder_state(path) -> dict:
    """down_projection.* + eva.* tensors from an exported encoder (.pt / .safetensors) or a pretraining checkpoint."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:            # a pretraining checkpoint also pickles its arguments
        ck = torch.load(path, map_location="cpu", weights_only=False)
    if "target_encoder" in ck:
        return ck["target_encoder"]
    if "model" in ck:
        return {k[len("target_encoder."):]: v for k, v in ck["model"].items() if k.startswith("target_encoder.")}
    return ck


def widen_patch_embed(conv: nn.Conv3d, in_channels: int) -> nn.Conv3d:
    """The 1-channel pretrained patch embedding for in_channels inputs: the kernel copied to every channel, divided by
    their number (at initialisation the embedding of the channel mean)."""
    new = nn.Conv3d(in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    bias=conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight.repeat(1, in_channels, 1, 1, 1) / in_channels)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def build_encoder(state: dict | None, crop: int, in_channels: int = 1, seed: int = 42) -> nn.ModuleDict:
    """Primus-M encoder (patch embedding + Eva blocks); state None = random initialisation (seeded)."""
    from dynamic_network_architectures.architectures.primus import Primus
    if crop % 8:
        raise ValueError("the crop must be divisible by the patch size 8")
    if state is None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1000)
            backbone = Primus(input_channels=in_channels, input_shape=(crop,) * 3, **PRIMUS_M)
        return nn.ModuleDict({"down_projection": backbone.down_projection, "eva": backbone.eva})
    backbone = Primus(input_channels=1, input_shape=(crop,) * 3, **PRIMUS_M)
    encoder = nn.ModuleDict({"down_projection": backbone.down_projection, "eva": backbone.eva})
    encoder.load_state_dict(state, strict=True)
    if in_channels != 1:
        encoder["down_projection"].proj = widen_patch_embed(encoder["down_projection"].proj, in_channels)
    return encoder


def encode(encoder: nn.ModuleDict, x: torch.Tensor):
    """x (B, C, D, H, W) -> tokens (B, N, 864) and the token grid (B, 864, d, h, w) shape."""
    z = encoder["down_projection"](x)
    b, c, d, h, w = z.shape
    tokens, keep = encoder["eva"](z.flatten(2).transpose(1, 2))
    if keep is not None:
        raise RuntimeError("patch dropout must be off")
    return tokens, (b, c, d, h, w)


def to_pretraining_layout(x: torch.Tensor) -> torch.Tensor:
    """(B, C, R, A, S) -> (B, C, S, R, A): Cube was pretrained on RAS+ volumes with the S axis first."""
    return x.permute(0, 1, 4, 2, 3)


def scale_to_unit(raw: np.ndarray, percentiles) -> np.ndarray:
    """(x - p0.5) / (p99.5 - p0.5) clipped to [0, 1] per channel, the scan's own percentiles (Cube's pretraining
    normalisation)."""
    out = np.empty(raw.shape, dtype=np.float32)
    for c, (lo, hi) in enumerate(percentiles):
        out[c] = np.clip((raw[c].astype(np.float32) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------------------------------- training
def learning_rate(step: int, total: int, warmup: int, peak: float) -> float:
    """1-based update: linear warmup, then polynomial decay (power 0.9) to 0."""
    if not 1 <= step <= total or not 0 <= warmup < total:
        raise ValueError("invalid step / schedule")
    if step <= warmup:
        return peak * step / warmup
    return peak * (1 - (step - warmup) / (total - warmup)) ** 0.9


def evaluation_steps(total: int, every: int = 0) -> list[int]:
    """Steps at ceil(10 %, 20 %, ..., 100 %) of the schedule, plus every multiple of `every` when it is > 0."""
    if total < 1 or every < 0:
        raise ValueError("invalid evaluation schedule")
    steps = {math.ceil(total * k / 10) for k in range(1, 11)}
    if every:
        steps |= set(range(every, total + 1, every))
    return sorted(steps)


class StepBatchSampler(Sampler):
    """Global sample indices (step * world + rank) * batch + 0..batch-1: a run sees the same samples whatever its GPU
    count at the same global batch, and resumes exactly at a step."""

    def __init__(self, start: int, stop: int, rank: int, world: int, batch: int):
        self.start, self.stop, self.rank, self.world, self.batch = start, stop, rank, world, batch

    def __iter__(self):
        for step in range(self.start, self.stop):
            base = (step * self.world + self.rank) * self.batch
            yield list(range(base, base + self.batch))

    def __len__(self):
        return self.stop - self.start


def amp_context(device: torch.device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


def dist_env() -> tuple[int, int, int]:
    return tuple(int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))


# ---------------------------------------------------------------------------------------------------- records
def atomic_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def atomic_npy(path, array: np.ndarray) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def append_jsonl(path, event: str, **values) -> dict:
    row = {"time": time.time(), "event": event, **values}
    with Path(path).open("a", buffering=1) as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
    return row


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def object_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def state_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(path: Path, modules: dict, **extra) -> None:
    payload = {name: m.state_dict() for name, m in modules.items()}
    payload.update(extra)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class Log:
    """events_rank<r>.jsonl and stdout (one JSON line per event); rank 0 also keeps status.json current."""

    def __init__(self, root: Path, rank: int, name: str):
        self.root, self.rank = Path(root), rank
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = {"run": name, "rank": rank, "pid": os.getpid(), "phase": "initializing", "started": time.time()}

    def event(self, event: str, **values) -> None:
        self.state.update(values, last_event=event, updated=time.time())
        append_jsonl(self.root / f"events_rank{self.rank}.jsonl", event, **values)
        if self.rank == 0:
            atomic_json(self.root / "status.json", self.state)
        print(json.dumps({"rank": self.rank, "event": event, **values}), flush=True)
