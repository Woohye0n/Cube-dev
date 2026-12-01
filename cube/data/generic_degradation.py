"""Generic image degradations: the augmentation baseline of Cube's clinical degradation synthesis.

run_cube_pretrain.sh GENERIC_DEGRADATION=1 (jepa_train --generic-degradation): the context encoder gets one of three
modality-agnostic degradations of the clean volume, the target encoder the clean volume, as in Cube; nothing of the
physics-based synthesis (reconstruction_tasks) runs. CT and MRI are degraded alike, on the reformatted input (RAS+,
2 mm, 160^3, per-volume p0.5 / p99.5 scaled to [0, 1]). The ranges follow nnU-Net's intensity augmentations:

  0  Gaussian noise    clean + N(0, sigma^2), sigma ~ U(0.01, 0.10); not clipped
  1  Gaussian blur     isotropic, sigma ~ U(0.5, 1.5) voxels (1-3 mm), replicate padding
  2  low resolution    area-downsampled by f ~ U(1.5, 3) on every axis, trilinear back to the grid

Every batch holds the three tasks in equal shares (the remainder drawn at random), in a random order. All draws come
from a generator seeded by (seed, stream, step, rank), so a resumed run repeats its degradations and every validation
pass sees the same ones.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

TASK_NOISE = 0
TASK_BLUR = 1
TASK_LOW_RESOLUTION = 2
TASK_NAMES = ("noise", "blur", "low_resolution")

NOISE_SIGMA = (0.01, 0.10)
BLUR_SIGMA = (0.5, 1.5)
LOW_RES_FACTOR = (1.5, 3.0)

STREAM_TRAIN = 0
STREAM_VAL = 1


def generic_generator(seed: int, stream: int, step: int, rank: int, device: torch.device) -> torch.Generator:
    """The generator of one batch: training batches by (step, rank), validation batches by (batch index, rank)."""
    g = torch.Generator(device=device)
    g.manual_seed((int(seed) * 1_000_003 + int(stream) * 7_919 + int(step) * 104_729 + int(rank)) % (2 ** 63))
    return g


def balanced_task_ids(n: int, g: torch.Generator, device: torch.device) -> torch.Tensor:
    """n task ids with each task floor(n / 3) or ceil(n / 3) times, in a random order."""
    offset = int(torch.randint(len(TASK_NAMES), (1,), generator=g, device=device).item())
    ids = (torch.arange(n, device=device) + offset) % len(TASK_NAMES)
    return ids[torch.randperm(n, generator=g, device=device)]


def _uniform(lo: float, hi: float, g: torch.Generator, device: torch.device) -> float:
    return lo + (hi - lo) * float(torch.rand((), generator=g, device=device).item())


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable isotropic Gaussian blur of a [C, D, H, W] volume (sigma in voxels)."""
    radius = max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = kernel / kernel.sum()
    c = x.shape[0]
    y = x.unsqueeze(0)
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = kernel.numel()
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = radius   # F.pad lists the last axis first
        y = F.conv3d(F.pad(y, pad, mode="replicate"), kernel.view(shape).expand(c, *shape[1:]), groups=c)
    return y.squeeze(0)


def low_resolution(x: torch.Tensor, factor: float) -> torch.Tensor:
    """A [C, D, H, W] volume area-downsampled by `factor` on every axis, then trilinearly back to its grid."""
    size = tuple(x.shape[1:])
    small = tuple(max(1, int(round(s / factor))) for s in size)
    y = F.interpolate(x.unsqueeze(0), size=small, mode="area")
    return F.interpolate(y, size=size, mode="trilinear", align_corners=False).squeeze(0)


def generic_degrade(clean: torch.Tensor, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """(degraded, task ids) of a [B, C, D, H, W] batch; `clean` is left untouched."""
    x = clean.float()
    task_ids = balanced_task_ids(x.shape[0], g, x.device)
    out = torch.empty_like(x)
    for i, task in enumerate(task_ids.tolist()):
        if task == TASK_NOISE:
            sigma = _uniform(*NOISE_SIGMA, g, x.device)
            out[i] = x[i] + sigma * torch.randn(x[i].shape, generator=g, device=x.device, dtype=x.dtype)
        elif task == TASK_BLUR:
            out[i] = gaussian_blur(x[i], _uniform(*BLUR_SIGMA, g, x.device))
        else:
            out[i] = low_resolution(x[i], _uniform(*LOW_RES_FACTOR, g, x.device))
    return out.to(clean.dtype), task_ids


__all__ = [
    "BLUR_SIGMA",
    "LOW_RES_FACTOR",
    "NOISE_SIGMA",
    "STREAM_TRAIN",
    "STREAM_VAL",
    "TASK_BLUR",
    "TASK_LOW_RESOLUTION",
    "TASK_NAMES",
    "TASK_NOISE",
    "balanced_task_ids",
    "gaussian_blur",
    "generic_degrade",
    "generic_generator",
    "low_resolution",
]
