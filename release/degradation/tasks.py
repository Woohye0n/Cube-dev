"""Degradation tasks: registry, default parameters, routing, seeding and synthesis."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from .ct_low_dose import build_low_dose_observation_batch
from .ct_metal import sample_metal_artifact_batch
from .ct_motion import build_ct_motion_observation_batch
from .mri_b0 import build_b0_inhomogeneity_observation_batch
from .mri_b1 import build_b1_inhomogeneity_observation_batch
from .mri_gibbs import build_gibbs_ringing_observation_batch
from .mri_motion import sample_motion_artifact_batch
from .slice_thickness import build_random_profiled_slice_observation


TASK_SLICE_THICKNESS = 0
TASK_MOTION_ARTIFACT_MRI = 1
TASK_B0_INHOMOGENEITY = 2
TASK_B1_INHOMOGENEITY = 3
TASK_METAL_ARTIFACT = 4
TASK_LOW_DOSE_CT = 5
TASK_MOTION_ARTIFACT_CT = 6
TASK_GIBBS_RINGING = 7

@dataclass(frozen=True)
class TaskSpec:
    """One task; ``grid`` is the volume it expects: "model" (2 mm, 160^3) or "scan" (the whole scan at 256^3)."""

    task_id: int
    name: str
    modalities: tuple[str, ...]
    module: str
    grid: str


TASKS: dict[int, TaskSpec] = {
    TASK_SLICE_THICKNESS: TaskSpec(TASK_SLICE_THICKNESS, "slice_thickness", ("ct", "mr"), "slice_thickness", "model"),
    TASK_MOTION_ARTIFACT_MRI: TaskSpec(TASK_MOTION_ARTIFACT_MRI, "mri_motion", ("mr",), "mri_motion", "model"),
    TASK_B0_INHOMOGENEITY: TaskSpec(TASK_B0_INHOMOGENEITY, "mri_b0", ("mr",), "mri_b0", "model"),
    TASK_B1_INHOMOGENEITY: TaskSpec(TASK_B1_INHOMOGENEITY, "mri_b1", ("mr",), "mri_b1", "model"),
    TASK_METAL_ARTIFACT: TaskSpec(TASK_METAL_ARTIFACT, "ct_metal", ("ct",), "ct_metal", "scan"),
    TASK_LOW_DOSE_CT: TaskSpec(TASK_LOW_DOSE_CT, "ct_low_dose", ("ct",), "ct_low_dose", "scan"),
    TASK_MOTION_ARTIFACT_CT: TaskSpec(TASK_MOTION_ARTIFACT_CT, "ct_motion", ("ct",), "ct_motion", "scan"),
    TASK_GIBBS_RINGING: TaskSpec(TASK_GIBBS_RINGING, "mri_gibbs", ("mr",), "mri_gibbs", "model"),
}
TASK_IDS_BY_NAME: dict[str, int] = {spec.name: tid for tid, spec in TASKS.items()}


@dataclass(frozen=True)
class CubeParams:
    """Default synthesis parameters of every task."""

    slice_thickness_levels: tuple[int, ...] = (2, 3, 4)
    slice_thickness_weights: Optional[tuple[float, ...]] = (1.0, 1.0, 1.0)
    slice_gap_vox_range: tuple[float, float] = (0.0, 0.0)
    slice_ct_plateau_fraction: float = 0.60
    slice_mr_truncate_sigma: float = 3.0
    mr_voxel_scale: float = 0.45
    b0_shift_range: tuple[float, float] = (0.45, 3.6)
    b0_phase_encoding_dims: tuple[int, ...] = (0, 1, 2)
    b1_bias_range: tuple[float, float] = (0.7, 1.3)
    metal_implant_types: tuple[str, ...] = ("auto",)
    metal_implant_size_scale: float = 1.0
    low_dose_fraction_range: tuple[float, float] = (0.05, 0.25)
    low_dose_full_dose_photons: float = 1e7
    low_dose_electronic_noise_std: float = 3.0
    low_dose_detector_cross_talk: float = 0.02
    low_dose_dark_current_counts: float = 0.0
    low_dose_detector_gain_variation: float = 0.0
    low_dose_detector_gain_kernel_size: int = 17
    low_dose_simulate_noisy_calibration: bool = False
    gibbs_retained_fraction_range: tuple[float, float] = (0.55, 0.75)
    gibbs_acquisition_axes: tuple[tuple[int, ...], ...] = ((1,), (2,))


CUBE = CubeParams()


def infer_sequence_type(path) -> str:
    """Best-effort MRI acquisition family from the path: 'epi', 'spgr_t1w' or 'structural'."""
    path = Path(path)
    tokens = {
        token
        for part in path.parts
        for token in re.split(r"[^a-z0-9]+", part.lower())
        if token
    }
    if tokens.intersection(
        {"epi", "dwi", "dw", "diff", "diffusion", "adc", "bold", "fmri", "fa", "md"}
    ):
        return "epi"
    if tokens.intersection(
        {"t1", "t1w", "mprage", "spgr", "bravo", "tfe", "irspgr"}
    ):
        return "spgr_t1w"
    return "structural"


CUBE_TASK_WEIGHTS: tuple[float, ...] = (1.0,) * 8


def eligible_tasks(modality: str, *, has_anatomy: bool = True) -> list[int]:
    """Task ids eligible for a volume of this modality (metal only with an anatomy record)."""
    mod = _norm_modality(modality)
    out = []
    for tid in range(len(CUBE_TASK_WEIGHTS)):
        if mod == "ct" and tid in (TASK_B0_INHOMOGENEITY, TASK_B1_INHOMOGENEITY, TASK_GIBBS_RINGING,
                                   TASK_MOTION_ARTIFACT_MRI):
            continue
        if mod != "ct" and tid in (TASK_METAL_ARTIFACT, TASK_LOW_DOSE_CT, TASK_MOTION_ARTIFACT_CT):
            continue
        if tid == TASK_METAL_ARTIFACT and not has_anatomy:
            continue
        out.append(tid)
    return out


def draw_task(modality: str, rng: "np.random.Generator | None" = None, *, has_anatomy: bool = True) -> int:
    """One task id, uniform over the eligible tasks (``rng=None`` uses numpy's global generator)."""
    weight_sum = max(float(sum(CUBE_TASK_WEIGHTS)), 1e-8)
    probs = tuple(float(v) / weight_sum for v in CUBE_TASK_WEIGHTS)
    ids = eligible_tasks(modality, has_anatomy=has_anatomy)
    p = np.asarray([probs[t] for t in ids], dtype=np.float64)
    p = p / p.sum()
    choose = rng.choice if rng is not None else np.random.choice
    return int(choose(ids, p=p))


def seed_everything(seed: int) -> None:
    """Seed python ``random``, numpy and torch (CPU and every CUDA device)."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def task_id(task: "int | str") -> int:
    if isinstance(task, str):
        if task not in TASK_IDS_BY_NAME:
            raise KeyError(f"unknown task {task!r}; choose from {sorted(TASK_IDS_BY_NAME)}")
        return TASK_IDS_BY_NAME[task]
    tid = int(task)
    if tid not in TASKS:
        raise KeyError(f"unknown task id {tid}; the task ids are {sorted(TASKS)}")
    return tid


def _norm_modality(modality: str) -> str:
    value = str(modality).strip().lower()
    if value in {"ct", "computed_tomography", "computed-tomography"}:
        return "ct"
    if value in {"mr", "mri", "magnetic_resonance", "magnetic-resonance"}:
        return "mr"
    raise ValueError(f"modality must be 'ct' or 'mr', got {modality!r}")


def _subset_metadata(
    values: Optional[Sequence[str]],
    selector: torch.Tensor,
    fallback: str,
) -> list[str]:
    indices = selector.detach().view(-1).nonzero(as_tuple=False).view(-1).cpu().tolist()
    if values is None:
        return [fallback] * len(indices)
    return [str(values[int(index)]) for index in indices]


def synthesize_batch(
    volumes: torch.Tensor,
    task_ids: "Sequence[int | str] | torch.Tensor",
    *,
    modalities: Optional[Sequence[str]] = None,
    sequence_types: Optional[Sequence[str]] = None,
    anatomies: Optional[Sequence] = None,
    native_shapes: Optional[Sequence[Sequence[int]]] = None,
    seed: Optional[int] = None,
    params: CubeParams = CUBE,
) -> torch.Tensor:
    """Degrade a batch [B, 1, D, H, W] or [B, D, H, W] in [0, 1], one task per item; returns [B, 1, D, H, W]."""
    dense_vol = volumes.unsqueeze(1) if volumes.ndim == 4 else volumes
    if dense_vol.ndim != 5 or dense_vol.shape[1] != 1:
        raise ValueError(f"expected volumes [B, 1, D, H, W] or [B, D, H, W], got {tuple(volumes.shape)}")
    if isinstance(task_ids, torch.Tensor):
        task_ids = task_ids.view(-1).tolist()
    task_ids = torch.tensor([task_id(t) for t in task_ids], device=dense_vol.device, dtype=torch.long)
    if dense_vol.shape[0] != task_ids.numel():
        raise ValueError(f"Expected {dense_vol.shape[0]} task ids, got {task_ids.numel()}")
    if modalities is not None and len(modalities) != dense_vol.shape[0]:
        raise ValueError(f"Expected {dense_vol.shape[0]} modalities, got {len(modalities)}")
    if sequence_types is not None and len(sequence_types) != dense_vol.shape[0]:
        raise ValueError(f"Expected {dense_vol.shape[0]} sequence types, got {len(sequence_types)}")
    if native_shapes is not None:
        native_shapes = [[int(v) for v in row] for row in native_shapes]
    if seed is not None:
        seed_everything(int(seed))

    observed = torch.zeros_like(dense_vol)

    slice_selector = task_ids == int(TASK_SLICE_THICKNESS)
    motion_selector = task_ids == int(TASK_MOTION_ARTIFACT_MRI)
    b0_selector = task_ids == int(TASK_B0_INHOMOGENEITY)
    b1_selector = task_ids == int(TASK_B1_INHOMOGENEITY)
    metal_selector = task_ids == int(TASK_METAL_ARTIFACT)
    low_dose_selector = task_ids == int(TASK_LOW_DOSE_CT)
    ct_motion_selector = task_ids == int(TASK_MOTION_ARTIFACT_CT)
    gibbs_selector = task_ids == int(TASK_GIBBS_RINGING)

    if bool(slice_selector.any().item()):
        dense_slice = dense_vol[slice_selector]
        observed_slice = build_random_profiled_slice_observation(
            dense_slice,
            thickness_levels=params.slice_thickness_levels,
            thickness_weights=params.slice_thickness_weights,
            gap_vox_range=params.slice_gap_vox_range,
            modalities=_subset_metadata(modalities, slice_selector, "mr"),
            ct_plateau_fraction=params.slice_ct_plateau_fraction,
            mr_truncate_sigma=params.slice_mr_truncate_sigma,
        )
        observed[slice_selector] = observed_slice

    if bool(motion_selector.any().item()):
        dense_motion = dense_vol[motion_selector]
        observed_motion = sample_motion_artifact_batch(dense_motion, voxel_scale=params.mr_voxel_scale)
        observed[motion_selector] = observed_motion

    if bool(gibbs_selector.any().item()):
        dense_gibbs = dense_vol[gibbs_selector]
        observed_gibbs = build_gibbs_ringing_observation_batch(
            dense_gibbs,
            retained_fraction_range=params.gibbs_retained_fraction_range,
            acquisition_axes=params.gibbs_acquisition_axes,
            native_shapes=(None if native_shapes is None
                           else [native_shapes[i] for i in
                                 torch.nonzero(gibbs_selector, as_tuple=False).flatten().tolist()]),
        )
        observed[gibbs_selector] = observed_gibbs

    if bool(ct_motion_selector.any().item()):
        dense_ct_motion = dense_vol[ct_motion_selector]
        observed_ctm = build_ct_motion_observation_batch(dense_ct_motion)
        observed[ct_motion_selector] = observed_ctm

    if bool(b0_selector.any().item()):
        dense_b0 = dense_vol[b0_selector]
        observed_b0 = build_b0_inhomogeneity_observation_batch(
            dense_b0,
            shift_range=params.b0_shift_range,
            phase_encoding_dims=params.b0_phase_encoding_dims,
            sequence_types=_subset_metadata(sequence_types, b0_selector, "structural"),
        )
        observed[b0_selector] = observed_b0

    if bool(b1_selector.any().item()):
        dense_b1 = dense_vol[b1_selector]
        observed_b1 = build_b1_inhomogeneity_observation_batch(
            dense_b1,
            bias_range=params.b1_bias_range,
            sequence_types=_subset_metadata(sequence_types, b1_selector, "spgr_t1w"),
        )
        observed[b1_selector] = observed_b1

    if bool(metal_selector.any().item()):
        dense_metal = dense_vol[metal_selector]
        observed_metal = sample_metal_artifact_batch(
            dense_metal,
            implant_types=params.metal_implant_types,
            implant_size_scale=params.metal_implant_size_scale,
            anatomies=(None if anatomies is None else
                       [anatomies[i] for i in torch.nonzero(metal_selector, as_tuple=False).flatten().tolist()]),
        )
        observed[metal_selector] = observed_metal

    if bool(low_dose_selector.any().item()):
        dense_low_dose = dense_vol[low_dose_selector]
        observed_low_dose = build_low_dose_observation_batch(
            dense_low_dose,
            dose_fraction_range=params.low_dose_fraction_range,
            full_dose_photons=params.low_dose_full_dose_photons,
            electronic_noise_std=params.low_dose_electronic_noise_std,
            detector_cross_talk=params.low_dose_detector_cross_talk,
            dark_current_counts=params.low_dose_dark_current_counts,
            detector_gain_variation=params.low_dose_detector_gain_variation,
            detector_gain_kernel_size=params.low_dose_detector_gain_kernel_size,
            simulate_noisy_calibration=params.low_dose_simulate_noisy_calibration,
        )
        observed[low_dose_selector] = observed_low_dose

    return observed


def synthesize(
    volume: torch.Tensor,
    task: "int | str",
    *,
    modality: Optional[str] = None,
    sequence_type: Optional[str] = None,
    anatomy=None,
    native_shape: Optional[Sequence[int]] = None,
    seed: Optional[int] = None,
    params: CubeParams = CUBE,
) -> torch.Tensor:
    """Degrade one volume [D, H, W] (or [1, D, H, W]) in [0, 1] with one task; returns the same shape."""
    tid = task_id(task)
    spec = TASKS[tid]
    if modality is None:
        if len(spec.modalities) != 1:
            raise ValueError(f"{spec.name} needs modality='ct' or 'mr' (CT trapezoid vs MR Gaussian slice profile)")
        modality = spec.modalities[0]
    modality = _norm_modality(modality)
    if modality not in spec.modalities:
        raise ValueError(f"{spec.name} applies to {'/'.join(spec.modalities)} volumes only, got {modality!r}")
    if volume.ndim == 3:
        batch = volume[None, None]
    elif volume.ndim == 4 and volume.shape[0] == 1:
        batch = volume[None]
    else:
        raise ValueError(f"expected one volume [D, H, W] or [1, D, H, W], got {tuple(volume.shape)}")
    out = synthesize_batch(
        batch,
        [tid],
        modalities=[modality],
        sequence_types=None if sequence_type is None else [sequence_type],
        anatomies=None if anatomy is None else [anatomy],
        native_shapes=None if native_shape is None else [native_shape],
        seed=seed,
        params=params,
    )
    return out[0, 0] if volume.ndim == 3 else out[0]


__all__ = [
    "CUBE",
    "CUBE_TASK_WEIGHTS",
    "CubeParams",
    "TASKS",
    "TASK_B0_INHOMOGENEITY",
    "TASK_B1_INHOMOGENEITY",
    "TASK_GIBBS_RINGING",
    "TASK_IDS_BY_NAME",
    "TASK_LOW_DOSE_CT",
    "TASK_METAL_ARTIFACT",
    "TASK_MOTION_ARTIFACT_CT",
    "TASK_MOTION_ARTIFACT_MRI",
    "TASK_SLICE_THICKNESS",
    "TaskSpec",
    "draw_task",
    "eligible_tasks",
    "infer_sequence_type",
    "seed_everything",
    "synthesize",
    "synthesize_batch",
    "task_id",
]
