from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import torch

from .b0_inhomogeneity import build_b0_inhomogeneity_observation_batch
from .b0_inhomogeneity_v2 import B0AnatomyConfig, build_b0_inhomogeneity_observation_batch_v2
from .b1_inhomogeneity import build_b1_inhomogeneity_observation_batch
from .b1_inhomogeneity_v2 import build_b1_inhomogeneity_observation_batch_v2
from dataclasses import replace as _replace

from .gibbs_ringing import build_gibbs_ringing_observation_batch
from .susceptibility import build_susceptibility_observation_batch
from .wrap_around import build_wrap_around_observation_batch
from .low_dose import DEFAULT_FULL_DOSE_PHOTONS, build_low_dose_observation_batch
from .low_dose_v2 import (
    DEFAULT_FULL_DOSE_PHOTONS_V2,
    build_low_dose_observation_batch_v2,
)
from .metal_artifact import build_metal_artifact_observation_batch  # ===== NEW: Metal artifact support =====
from .motion_artifact import (
    build_motion_artifact_observation_batch,
    motion_lowfreq_conditioning,
    project_reliable_spectrum,
)
from .ct_motion_artifact import build_ct_motion_observation_batch, CTMotionConfig
from .slice_thickness import (
    build_conditioned_start_state,
    build_random_sparse_observation,
)
from .slice_thickness_v2 import build_random_profiled_slice_observation


TASK_SLICE_THICKNESS = 0
TASK_MOTION_ARTIFACT_MRI = 1  # MRI motion: k-space line corruption (segmented rigid + NUFFT)
TASK_MOTION_ARTIFACT = TASK_MOTION_ARTIFACT_MRI  # backward-compat alias (== MRI motion)
TASK_B0_INHOMOGENEITY = 2
TASK_B1_INHOMOGENEITY = 3
TASK_METAL_ARTIFACT = 4  # ===== NEW: Metal artifact task =====
TASK_LOW_DOSE_CT = 5
TASK_MOTION_ARTIFACT_CT = 6  # CT motion: sinogram/FBP projection inconsistency (streaks) — distinct task
TASK_GIBBS_RINGING = 7  # MRI finite Cartesian k-space support -> sinc/Gibbs ringing
TASK_WRAP_AROUND = 8  # MRI phase-encode FOV smaller than the object -> aliasing (fold-in)
TASK_SUSCEPTIBILITY = 9  # MRI implant dipole field -> void + readout displacement + pile-up

SYNTHESIS_PROFILES = ("legacy", "clinical_v2")
_ACTIVE_SYNTHESIS_PROFILE = "legacy"


def set_synthesis_profile(profile: str) -> str:
    """Select the four clinically revised forward models for later calls."""
    global _ACTIVE_SYNTHESIS_PROFILE
    value = str(profile).strip().lower()
    if value not in SYNTHESIS_PROFILES:
        raise ValueError(
            f"synthesis profile must be one of {SYNTHESIS_PROFILES}, got {profile!r}"
        )
    _ACTIVE_SYNTHESIS_PROFILE = value
    return value


def active_synthesis_profile() -> str:
    return _ACTIVE_SYNTHESIS_PROFILE


def _subset_metadata(
    values: Optional[Sequence[str]],
    selector: torch.Tensor,
    fallback: str,
) -> list[str]:
    indices = selector.detach().view(-1).nonzero(as_tuple=False).view(-1).cpu().tolist()
    if values is None:
        return [fallback] * len(indices)
    return [str(values[int(index)]) for index in indices]


def project_observed(
    x: torch.Tensor,
    observed: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    # Hard data-consistency projection: force x to equal `observed` where
    # mask==1, keep x where mask==0. With the all-zero hard_constraint_mask
    # used by every task this is the identity, preserving the flow-matching
    # boundary condition (xt == x1 at t=1) and letting the reliable-spectrum
    # projection act on x itself rather than on observed + x.
    return observed * mask + x * (1.0 - mask)


@dataclass
class ReconstructionTaskBatch:
    target: torch.Tensor
    task_ids: torch.Tensor
    observed: torch.Tensor
    conditioning_mask: torch.Tensor
    hard_constraint_mask: torch.Tensor
    update_mask: torch.Tensor
    # Fourier-domain data-consistency guidance. Populated ONLY for MRI k-space tasks
    # (k-space is MRI's native measurement domain); left all-zero for CT tasks (metal/low_dose/
    # ct_motion), whose native domain is the sinogram — so the spectrum projection is a no-op and
    # CT relies on image-domain conditioning. Named "spectrum" (not "kspace") to avoid implying
    # CT uses k-space. See project_reliable_spectrum.
    spectrum_guidance_mask: torch.Tensor
    guidance_spectrum: torch.Tensor
    start_state: torch.Tensor


def unpack_volume_task_batch(
    batch: torch.Tensor | dict[str, torch.Tensor],
    default_task_id: int = TASK_SLICE_THICKNESS,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        if "volume" in batch and "task_id" in batch:
            x = batch["volume"]
            task_ids = batch["task_id"]
        else:
            raise ValueError(f"Unsupported batch dictionary keys: {tuple(batch.keys())}")
    else:
        x = batch
        task_ids = torch.full((x.shape[0],), int(default_task_id), dtype=torch.long)
    if x.ndim != 5:
        raise ValueError(f"Expected volume batch [B, C, D, H, W], got shape {tuple(x.shape)}")
    task_ids = task_ids.view(-1).to(dtype=torch.long)
    if task_ids.numel() != x.shape[0]:
        raise ValueError(f"Expected {x.shape[0]} task ids, got {task_ids.numel()}")
    return x, task_ids


def apply_reconstruction_constraints(
    x: torch.Tensor,
    observed: torch.Tensor,
    hard_constraint_mask: torch.Tensor,
    guidance_spectrum: torch.Tensor,
    spectrum_guidance_mask: torch.Tensor,
) -> torch.Tensor:
    x = project_observed(x, observed, hard_constraint_mask)
    x = project_reliable_spectrum(x, guidance_spectrum, spectrum_guidance_mask)
    return x


def build_reconstruction_task_batch(
    dense_vol: torch.Tensor,
    task_ids: torch.Tensor,
    sparse_keep_levels: tuple[int, ...],
    sparse_keep_weights: Optional[tuple[float, ...]],
    motion_corruption_pct_range: tuple[float, float],
    motion_translation_std: float,
    motion_rotation_std: float,
    motion_n_seg_min: int,
    motion_n_seg_max: int,
    motion_preserve_center_pct: float,
    motion_sampling_scheme: str,
    motion_freq_encoding_dims: tuple[int, ...],
    motion_nufft_eps: float,
    b0_shift_range: tuple[float, float],
    b0_phase_encoding_dims: tuple[int, ...],
    b1_bias_range: tuple[float, float],
    # (0.65, 0.90) -> (0.55, 0.75) (v4.1), to span the review ladder exactly. Two things were
    # wrong with the old pair. The strong end stopped at 0.65 while the review sheet went to 0.62,
    # so the model never saw the hardest case it was being judged on; and the mild end at 0.90
    # removes so little that the sample is a no-op wearing a Gibbs label. The review's verdict was
    # that the ringing reads as blur rather than stripes, which is an argument for moving the
    # whole distribution down, not just extending its tail.
    gibbs_retained_fraction_range: tuple[float, float] = (0.55, 0.75),
    gibbs_acquisition_axes: tuple[tuple[int, ...], ...] = ((1,), (2,)),
    # None, not the literal (0.72, 0.92) it used to default to. The two are identical for
    # in-plane wrap -- WrapAroundConfig.fov_fraction_range is the same pair -- but passing a
    # concrete range down disables the slice-axis branch in build_wrap_around_observation_batch,
    # which redraws from the gentler slice_fov_fraction_range (0.82-0.96) because slab
    # oversampling makes slice-direction wrap milder than in-plane on a real scanner. With a
    # concrete range the 3-D slice axis would have been driven at in-plane severity.
    wrap_fov_fraction_range: "tuple[float, float] | None" = None,
    wrap_phase_encoding_axes: tuple[int, ...] = (1, 2),
    susceptibility_peak_shift_vox_range: tuple[float, float] = (3.0, 12.0),
    susceptibility_readout_axes: tuple[int, ...] = (1, 2),
    # --- v4, from the v3 radiology review -------------------------------------------------
    # "이미지 분류를 TE와 시퀀스 ... 로 나누시는 게 좋겠습니다": a spin echo refocuses static
    # dephasing, so the same implant is near-silent on SE and worst on EPI. None keeps the v3
    # sequence-agnostic behaviour.
    susceptibility_sequence: str | None = "gre",
    # "공동 두 개가 소뇌 영역 안에 있습니다": v3 placed sources in the inferior 45% of the volume,
    # which is cerebellum on a brain-only scan. "intracranial" puts them in the parenchyma.
    susceptibility_placement: str = "intracranial",
    # "3D 이미지에서는 slice-encoding 방향으로도 artifact가 생깁니다": a 3-D slab phase-encodes
    # along the slice axis as well, so it can alias there.
    wrap_acquisition: str = "2d",
    # "실제 임플란트들의 종류를 가정하고 해당 모양을 모사하는 것이 좋아 보입니다": named clinical
    # devices sized in millimetres with the correct long axis, replacing the abstract
    # sphere/rod/disk/screw/blob draw whose random 3-D axis kept landing in-plane.
    metal_implant_types: tuple[str, ...] | None = None,
    metal_implant_size_scale: float = 1.0,
    # v4.1: one anatomy record per batch item (cube/data/ct_anatomy.py; '' / None where the
    # volume has none). Named devices are placed from it -- vertebrae, femurs, pelvic cavity,
    # aortic root, vein path -- instead of the v4 density guess that the review rejected.
    metal_anatomies: "Sequence | None" = None,
    # Matrix each volume was acquired at, before this repo resampled it to a cube. Gibbs
    # truncation is a fraction of the ACQUIRED matrix; without this it is a fraction of the array
    # and removes only resize sidelobes on the many volumes whose native axes are under 256.
    native_shapes: "list | None" = None,
    # Pre-synthesised observed volumes for the cached CT tasks, plus a [B] mask saying which rows
    # they are valid for. Rows with a hit are REMOVED from the low_dose / motion_ct selectors
    # before synthesis -- writing over the result afterwards would keep the 2.81 s cost that the
    # cache exists to remove -- and then filled in from the cache.
    cached_observed: "torch.Tensor | None" = None,
    cached_observed_mask: "torch.Tensor | None" = None,
    # ===== NEW: Metal artifact parameters =====
    metal_diameter_range: tuple[float, float] = (5.0, 20.0),
    metal_intensity_range: tuple[float, float] = (0.5, 1.0),
    metal_position_jitter: float = 10.0,
    low_dose_fraction_range: tuple[float, float] = (0.05, 0.25),
    # None = let each path use its own calibrated default: the image-domain v1 keeps 1e5,
    # the projection-domain v2 uses DEFAULT_FULL_DOSE_PHOTONS_V2. A caller that passes a
    # number overrides both, which is what a sweep wants.
    low_dose_full_dose_photons: Optional[float] = None,
    low_dose_attenuation_scale: float = 0.35,
    low_dose_electronic_noise_std: float = 3.0,
    low_dose_detector_cross_talk: float = 0.02,
    low_dose_dark_current_counts: float = 0.0,
    low_dose_detector_gain_variation: float = 0.0,
    low_dose_detector_gain_kernel_size: int = 17,
    low_dose_simulate_noisy_calibration: bool = False,
    low_dose_max_intensity_noise_std: float = 0.20,
    # --- B0 estimation-error tuning (defaults match deployable preset) ---
    b0_estimation_error_enabled: bool = True,
    b0_estimation_low_freq_scale: float = 0.15,
    b0_estimation_iid_scale: float = 0.03,
    b0_estimation_patch_prob: float = 0.2,
    b0_estimation_patch_magnitude_scale: float = 0.5,
    # --- B1 estimation-error tuning ---
    b1_estimation_error_enabled: bool = True,
    b1_estimation_smoothing_kernel: int = 7,
    b1_estimation_iid_scale: float = 0.05,
    # --- Metal geometry / boundary ambiguity ---
    metal_geometry_types: tuple[str, ...] = ("sphere", "rod", "disk", "screw", "blob"),
    metal_geometry_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0),
    metal_boundary_blur_sigma_range: tuple[float, float] = (0.5, 2.0),
    metal_boundary_threshold_drift: float = 0.15,
    task_slice_thickness: int = TASK_SLICE_THICKNESS,
    task_motion_artifact: int = TASK_MOTION_ARTIFACT,
    task_b0_inhomogeneity: int = TASK_B0_INHOMOGENEITY,
    task_b1_inhomogeneity: int = TASK_B1_INHOMOGENEITY,
    task_metal_artifact: int = TASK_METAL_ARTIFACT,  # ===== NEW =====
    task_low_dose_ct: int = TASK_LOW_DOSE_CT,
    task_motion_artifact_ct: int = TASK_MOTION_ARTIFACT_CT,
    task_gibbs_ringing: int = TASK_GIBBS_RINGING,
    task_wrap_around: int = TASK_WRAP_AROUND,
    task_susceptibility: int = TASK_SUSCEPTIBILITY,
    ct_motion_config: Optional[CTMotionConfig] = None,
    # slice-thickness input representation. False (default) = legacy 0-punctured observed
    # (kept slices clean, rest zero) — required by pixel-recon data-consistency (kept slices are
    # the hard measurement, the model fills the gaps). True = dense-compressed observed (observed
    # z-slices stacked + upsampled back to full z), the spatially in-distribution "thick slice"
    # input — use for representation encoders (JEPA) that consume `observed` directly and collapse
    # on the 0-holes. Only affects `observed`; `conditioning_mask`/`start_state` stay punctured.
    slice_densify: bool = False,
    slice_densify_mode: str = "nearest",
    slice_gap_vox_range: tuple[float, float] = (0.0, 0.0),
    slice_ct_plateau_fraction: float = 0.60,
    slice_mr_truncate_sigma: float = 3.0,
    modalities: Optional[Sequence[str]] = None,
    sequence_types: Optional[Sequence[str]] = None,
    synthesis_profile: Optional[str] = None,
) -> ReconstructionTaskBatch:
    task_ids = task_ids.to(device=dense_vol.device, dtype=torch.long)
    if dense_vol.shape[0] != task_ids.numel():
        raise ValueError(f"Expected {dense_vol.shape[0]} task ids, got {task_ids.numel()}")
    profile = str(synthesis_profile or _ACTIVE_SYNTHESIS_PROFILE).strip().lower()
    if profile not in SYNTHESIS_PROFILES:
        raise ValueError(f"unknown synthesis profile: {profile!r}")
    if modalities is not None and len(modalities) != dense_vol.shape[0]:
        raise ValueError(f"Expected {dense_vol.shape[0]} modalities, got {len(modalities)}")
    if sequence_types is not None and len(sequence_types) != dense_vol.shape[0]:
        raise ValueError(f"Expected {dense_vol.shape[0]} sequence types, got {len(sequence_types)}")

    observed = torch.zeros_like(dense_vol)
    conditioning_mask = torch.zeros_like(dense_vol)
    hard_constraint_mask = torch.zeros_like(dense_vol)
    update_mask = torch.ones_like(dense_vol)
    spectrum_guidance_mask = torch.zeros_like(dense_vol)
    guidance_spectrum = torch.zeros(dense_vol.shape, device=dense_vol.device, dtype=torch.complex64)
    start_state = torch.zeros_like(dense_vol)

    slice_selector = task_ids == int(task_slice_thickness)
    motion_selector = task_ids == int(task_motion_artifact)
    b0_selector = task_ids == int(task_b0_inhomogeneity)
    b1_selector = task_ids == int(task_b1_inhomogeneity)
    metal_selector = task_ids == int(task_metal_artifact)  # ===== NEW: Metal artifact selector =====
    low_dose_selector = task_ids == int(task_low_dose_ct)
    ct_motion_selector = task_ids == int(task_motion_artifact_ct)
    _cache_hit = None
    if cached_observed is not None and cached_observed_mask is not None:
        # Any task the cache covers (low_dose, motion_ct, metal by default; MR motion / B0 when
        # CUBE_DEGCACHE_TASKS adds them): a hit row is removed from its live selector BEFORE
        # synthesis -- overwriting afterwards would keep the cost the cache exists to remove.
        from .degradation_cache import CACHED_TASK_IDS as _cached_ids
        _cacheable = torch.zeros_like(task_ids, dtype=torch.bool)
        for _tid in _cached_ids:
            _cacheable |= task_ids == int(_tid)
        _cache_hit = cached_observed_mask.to(task_ids.device).view(-1).bool() & _cacheable
        low_dose_selector = low_dose_selector & ~_cache_hit
        ct_motion_selector = ct_motion_selector & ~_cache_hit
        metal_selector = metal_selector & ~_cache_hit
        motion_selector = motion_selector & ~_cache_hit
        b0_selector = b0_selector & ~_cache_hit
    gibbs_selector = task_ids == int(task_gibbs_ringing)
    wrap_selector = task_ids == int(task_wrap_around)
    susceptibility_selector = task_ids == int(task_susceptibility)

    if bool(slice_selector.any().item()):
        dense_slice = dense_vol[slice_selector]
        if profile == "clinical_v2":
            observed_slice, mask_slice, _, _, _ = build_random_profiled_slice_observation(
                dense_slice,
                thickness_levels=sparse_keep_levels,
                thickness_weights=sparse_keep_weights,
                gap_vox_range=slice_gap_vox_range,
                modalities=_subset_metadata(modalities, slice_selector, "mr"),
                densify=slice_densify,
                densify_mode=slice_densify_mode,
                ct_plateau_fraction=slice_ct_plateau_fraction,
                mr_truncate_sigma=slice_mr_truncate_sigma,
            )
        else:
            observed_slice, mask_slice, _, _ = build_random_sparse_observation(
                dense_slice,
                keep_levels=sparse_keep_levels,
                keep_weights=sparse_keep_weights,
                densify=slice_densify,
                densify_mode=slice_densify_mode,
            )
        observed[slice_selector] = observed_slice
        conditioning_mask[slice_selector] = mask_slice
        update_mask[slice_selector] = 1.0
        start_state[slice_selector] = build_conditioned_start_state(
            observed_slice,
            mask_slice,
            noise=torch.rand_like(dense_slice),
        )

    if bool(motion_selector.any().item()):
        dense_motion = dense_vol[motion_selector]
        observed_motion, reliable_motion, guidance_motion = build_motion_artifact_observation_batch(
            dense_motion,
            corruption_pct_range=motion_corruption_pct_range,
            translation_std=motion_translation_std,
            rotation_std_deg=motion_rotation_std,
            n_seg_min=motion_n_seg_min,
            n_seg_max=motion_n_seg_max,
            preserve_center_pct=motion_preserve_center_pct,
            sampling_scheme=motion_sampling_scheme,
            freq_encoding_dims=motion_freq_encoding_dims,
            nufft_eps=motion_nufft_eps,
        )
        observed[motion_selector] = observed_motion
        # Option B: condition motion on a center-k-space (low-frequency)
        # reconstruction of the corrupted observation instead of applying the
        # hard k-space projection to x_t. This matches the conditioning paradigm
        # of the other tasks, is deployable on real scans, and keeps the FFT
        # round-trip out of the training graph. The hard k-space projection is
        # applied only at inference (see flow_matching_recon_infer.py), so
        # spectrum_guidance_mask / guidance_spectrum are intentionally left zero here.
        conditioning_mask[motion_selector] = motion_lowfreq_conditioning(reliable_motion, guidance_motion)
        update_mask[motion_selector] = 1.0
        start_state[motion_selector] = observed_motion

    if bool(gibbs_selector.any().item()):
        dense_gibbs = dense_vol[gibbs_selector]
        observed_gibbs, support_gibbs, acquired_gibbs, _, _ = (
            build_gibbs_ringing_observation_batch(
                dense_gibbs,
                retained_fraction_range=gibbs_retained_fraction_range,
                acquisition_axes=gibbs_acquisition_axes,
                native_shapes=(None if native_shapes is None
                               else [native_shapes[i] for i in
                                     torch.nonzero(gibbs_selector, as_tuple=False).flatten().tolist()]),
            )
        )
        observed[gibbs_selector] = observed_gibbs
        # This known MRI acquisition support is deployable conditioning, not an oracle map.
        conditioning_mask[gibbs_selector] = support_gibbs
        spectrum_guidance_mask[gibbs_selector] = support_gibbs
        guidance_spectrum[gibbs_selector] = acquired_gibbs
        update_mask[gibbs_selector] = 1.0
        start_state[gibbs_selector] = observed_gibbs

    if bool(wrap_selector.any().item()):
        dense_wrap = dense_vol[wrap_selector]
        from .wrap_around import WrapAroundConfig as _WrapCfg
        _wrap_cfg = _replace(_WrapCfg(), acquisition=str(wrap_acquisition))
        observed_wrap, fold_wrap, _ = build_wrap_around_observation_batch(
            dense_wrap,
            fov_fraction_range=wrap_fov_fraction_range,
            # Pass the caller's axis list through UNCHANGED. An earlier v4 draft replaced it with
            # None whenever acquisition was 3-D, reasoning that a 3-D run should be free to pick
            # the slice axis -- but that discarded an EXPLICIT request for axis 0 and fell back to
            # a random draw, so the 3-D sheet reproduced the in-plane result byte for byte
            # (wrap_3d fov 82% and wrap fov 82% both came out at MAD 0.0720). The widening to
            # include axis 0 belongs in WrapAroundConfig, which already applies it only when no
            # explicit list is given.
            phase_encoding_axes=wrap_phase_encoding_axes,
            cfg=_wrap_cfg,
        )
        observed[wrap_selector] = observed_wrap
        # The fold map follows from the prescribed FOV, which the scanner knows, so it is
        # deployable conditioning rather than an oracle. No k-space guidance: aliasing corrupts
        # the sampling grid itself, so there is no reliable frequency subset to project onto.
        conditioning_mask[wrap_selector] = fold_wrap
        update_mask[wrap_selector] = 1.0
        start_state[wrap_selector] = observed_wrap

    if bool(susceptibility_selector.any().item()):
        dense_sus = dense_vol[susceptibility_selector]
        from .susceptibility import SusceptibilityConfig as _SusCfg
        _sus_cfg = _replace(_SusCfg(), sequence=susceptibility_sequence,
                            placement=str(susceptibility_placement))
        observed_sus, void_sus, _ = build_susceptibility_observation_batch(
            dense_sus,
            peak_shift_vox_range=susceptibility_peak_shift_vox_range,
            readout_axes=susceptibility_readout_axes,
            cfg=_sus_cfg,
        )
        observed[susceptibility_selector] = observed_sus
        # NOT the void map: a scanner cannot tell destroyed signal from absent tissue. The model
        # gets the observation only, exactly as it would at deployment.
        conditioning_mask[susceptibility_selector] = 0.0
        update_mask[susceptibility_selector] = 1.0
        start_state[susceptibility_selector] = observed_sus

    if bool(ct_motion_selector.any().item()):
        # CT motion: sinogram-domain (projection-inconsistency / FBP) artifact — physically
        # distinct from MRI k-space ghosting, hence a separate task id for AdaLN conditioning.
        dense_ct_motion = dense_vol[ct_motion_selector]
        observed_ctm, reliable_ctm, guidance_ctm = build_ct_motion_observation_batch(
            dense_ct_motion,
            cfg=ct_motion_config if ct_motion_config is not None else CTMotionConfig(),
            preserve_center_pct=motion_preserve_center_pct,
        )
        observed[ct_motion_selector] = observed_ctm
        conditioning_mask[ct_motion_selector] = motion_lowfreq_conditioning(reliable_ctm, guidance_ctm)
        update_mask[ct_motion_selector] = 1.0
        start_state[ct_motion_selector] = observed_ctm

    if bool(b0_selector.any().item()):
        dense_b0 = dense_vol[b0_selector]
        if profile == "clinical_v2":
            b0_cfg = replace(
                B0AnatomyConfig(),
                estimation_low_freq_scale=b0_estimation_low_freq_scale,
                estimation_iid_scale=b0_estimation_iid_scale,
                estimation_patch_prob=b0_estimation_patch_prob,
                estimation_patch_magnitude_scale=b0_estimation_patch_magnitude_scale,
            )
            observed_b0, displacement_b0, _ = build_b0_inhomogeneity_observation_batch_v2(
                dense_b0,
                shift_range=b0_shift_range,
                phase_encoding_dims=b0_phase_encoding_dims,
                sequence_types=_subset_metadata(sequence_types, b0_selector, "structural"),
                estimation_error_enabled=b0_estimation_error_enabled,
                cfg=b0_cfg,
            )
        else:
            observed_b0, displacement_b0, _ = build_b0_inhomogeneity_observation_batch(
                dense_b0,
                shift_range=b0_shift_range,
                phase_encoding_dims=b0_phase_encoding_dims,
                estimation_error_enabled=b0_estimation_error_enabled,
                estimation_low_freq_scale=b0_estimation_low_freq_scale,
                estimation_iid_scale=b0_estimation_iid_scale,
                estimation_patch_prob=b0_estimation_patch_prob,
                estimation_patch_magnitude_scale=b0_estimation_patch_magnitude_scale,
            )
        observed[b0_selector] = observed_b0
        conditioning_mask[b0_selector] = displacement_b0
        update_mask[b0_selector] = 1.0
        start_state[b0_selector] = observed_b0

    if bool(b1_selector.any().item()):
        dense_b1 = dense_vol[b1_selector]
        if profile == "clinical_v2":
            observed_b1, condition_b1, _ = build_b1_inhomogeneity_observation_batch_v2(
                dense_b1,
                bias_range=b1_bias_range,
                sequence_types=_subset_metadata(sequence_types, b1_selector, "spgr_t1w"),
                estimation_error_enabled=b1_estimation_error_enabled,
                estimation_smoothing_kernel=b1_estimation_smoothing_kernel,
                estimation_iid_scale=b1_estimation_iid_scale,
            )
        else:
            observed_b1, condition_b1, _ = build_b1_inhomogeneity_observation_batch(
                dense_b1,
                bias_range=b1_bias_range,
                estimation_error_enabled=b1_estimation_error_enabled,
                estimation_smoothing_kernel=b1_estimation_smoothing_kernel,
                estimation_iid_scale=b1_estimation_iid_scale,
            )
        observed[b1_selector] = observed_b1
        conditioning_mask[b1_selector] = condition_b1
        update_mask[b1_selector] = 1.0
        start_state[b1_selector] = observed_b1

    # ===== NEW: Metal artifact task processing =====
    if bool(metal_selector.any().item()):
        dense_metal = dense_vol[metal_selector]
        observed_metal, metal_mask, _hard_metal_mask = build_metal_artifact_observation_batch(
            dense_metal,
            metal_diameter_range=metal_diameter_range,
            metal_intensity_range=metal_intensity_range,
            position_jitter=metal_position_jitter,
            geometry_types=metal_geometry_types,
            geometry_weights=metal_geometry_weights,
            boundary_blur_sigma_range=metal_boundary_blur_sigma_range,
            boundary_threshold_drift=metal_boundary_threshold_drift,
            implant_types=metal_implant_types,
            implant_size_scale=metal_implant_size_scale,
            **({"anatomies": [metal_anatomies[i] for i in
                              torch.nonzero(metal_selector, as_tuple=False).flatten().tolist()]}
               if metal_anatomies is not None else {}),
        )
        observed[metal_selector] = observed_metal
        # Soft, boundary-ambiguous mask — matches what a real metal segmenter
        # would produce from the corrupted observation (no oracle geometry).
        conditioning_mask[metal_selector] = metal_mask
        # Hard constraint not used for metal artifact (soft artifact)
        update_mask[metal_selector] = 1.0
        start_state[metal_selector] = observed_metal

    if bool(low_dose_selector.any().item()):
        dense_low_dose = dense_vol[low_dose_selector]
        if profile == "clinical_v2":
            observed_low_dose, noise_condition_low_dose, _ = build_low_dose_observation_batch_v2(
                dense_low_dose,
                dose_fraction_range=low_dose_fraction_range,
                full_dose_photons=(DEFAULT_FULL_DOSE_PHOTONS_V2
                                   if low_dose_full_dose_photons is None
                                   else low_dose_full_dose_photons),
                electronic_noise_std=low_dose_electronic_noise_std,
                detector_cross_talk=low_dose_detector_cross_talk,
                dark_current_counts=low_dose_dark_current_counts,
                detector_gain_variation=low_dose_detector_gain_variation,
                detector_gain_kernel_size=low_dose_detector_gain_kernel_size,
                simulate_noisy_calibration=low_dose_simulate_noisy_calibration,
                max_intensity_noise_std=low_dose_max_intensity_noise_std,
            )
        else:
            observed_low_dose, noise_condition_low_dose, _ = build_low_dose_observation_batch(
                dense_low_dose,
                dose_fraction_range=low_dose_fraction_range,
                full_dose_photons=(DEFAULT_FULL_DOSE_PHOTONS
                                   if low_dose_full_dose_photons is None
                                   else low_dose_full_dose_photons),
                attenuation_scale=low_dose_attenuation_scale,
                electronic_noise_std=low_dose_electronic_noise_std,
                detector_cross_talk=low_dose_detector_cross_talk,
                dark_current_counts=low_dose_dark_current_counts,
                detector_gain_variation=low_dose_detector_gain_variation,
                detector_gain_kernel_size=low_dose_detector_gain_kernel_size,
                simulate_noisy_calibration=low_dose_simulate_noisy_calibration,
                max_intensity_noise_std=low_dose_max_intensity_noise_std,
            )
        observed[low_dose_selector] = observed_low_dose
        conditioning_mask[low_dose_selector] = noise_condition_low_dose
        update_mask[low_dose_selector] = 1.0
        start_state[low_dose_selector] = observed_low_dose

    if _cache_hit is not None and bool(_cache_hit.any().item()):
        # The cache stores `observed` only -- that is all the JEPA objective consumes
        # (model(observed, target)). update_mask/start_state are set so the pixel trainer, which
        # does read them, sees the same shape of batch it would from live synthesis; the
        # conditioning maps are left at their defaults because no cached task feeds them today.
        cached = cached_observed.to(observed.device, observed.dtype)
        # The dataset stores [D,H,W] per sample, so the collated tensor is [B,D,H,W] while
        # `observed` is [B,1,D,H,W]. Restore the channel axis explicitly: with exactly one cache
        # hit in the batch the two shapes broadcast anyway, which is why a single-hit test passes
        # and a batch with two or more hits dies with
        #   shape mismatch: value tensor of shape [3,256,256,256] cannot be broadcast to
        #   indexing result of shape [3,1,256,256,256]
        if cached.ndim == observed.ndim - 1:
            cached = cached.unsqueeze(1)
        observed[_cache_hit] = cached[_cache_hit]
        update_mask[_cache_hit] = 1.0
        start_state[_cache_hit] = cached[_cache_hit]

    return ReconstructionTaskBatch(
        target=dense_vol,
        task_ids=task_ids,
        observed=observed,
        conditioning_mask=conditioning_mask,
        hard_constraint_mask=hard_constraint_mask,
        update_mask=update_mask,
        spectrum_guidance_mask=spectrum_guidance_mask,
        guidance_spectrum=guidance_spectrum,
        start_state=start_state,
    )


def prepare_reconstruction_task_batch(
    batch: torch.Tensor | dict[str, Any],
    device: torch.device,
    sparse_keep_levels: tuple[int, ...],
    sparse_keep_weights: Optional[tuple[float, ...]],
    motion_corruption_pct_range: tuple[float, float],
    motion_translation_std: float,
    motion_rotation_std: float,
    motion_n_seg_min: int,
    motion_n_seg_max: int,
    motion_preserve_center_pct: float,
    motion_sampling_scheme: str,
    motion_freq_encoding_dims: tuple[int, ...],
    motion_nufft_eps: float,
    b0_shift_range: tuple[float, float],
    b0_phase_encoding_dims: tuple[int, ...],
    b1_bias_range: tuple[float, float],
    # (0.65, 0.90) -> (0.55, 0.75) (v4.1), to span the review ladder exactly. Two things were
    # wrong with the old pair. The strong end stopped at 0.65 while the review sheet went to 0.62,
    # so the model never saw the hardest case it was being judged on; and the mild end at 0.90
    # removes so little that the sample is a no-op wearing a Gibbs label. The review's verdict was
    # that the ringing reads as blur rather than stripes, which is an argument for moving the
    # whole distribution down, not just extending its tail.
    gibbs_retained_fraction_range: tuple[float, float] = (0.55, 0.75),
    gibbs_acquisition_axes: tuple[tuple[int, ...], ...] = ((1,), (2,)),
    # None, not the literal (0.72, 0.92) it used to default to. The two are identical for
    # in-plane wrap -- WrapAroundConfig.fov_fraction_range is the same pair -- but passing a
    # concrete range down disables the slice-axis branch in build_wrap_around_observation_batch,
    # which redraws from the gentler slice_fov_fraction_range (0.82-0.96) because slab
    # oversampling makes slice-direction wrap milder than in-plane on a real scanner. With a
    # concrete range the 3-D slice axis would have been driven at in-plane severity.
    wrap_fov_fraction_range: "tuple[float, float] | None" = None,
    wrap_phase_encoding_axes: "tuple[int, ...] | None" = (1, 2),
    # Forwarded, not just accepted by the inner builder. This wrapper is what every trainer calls,
    # so a v4 knob that exists only on build_reconstruction_task_batch is unreachable from a run.
    wrap_acquisition: str = "2d",
    susceptibility_sequence: "str | None" = "gre",
    susceptibility_placement: str = "intracranial",
    susceptibility_peak_shift_vox_range: tuple[float, float] = (3.0, 12.0),
    susceptibility_readout_axes: tuple[int, ...] = (1, 2),
    # ===== NEW: Metal artifact parameters =====
    metal_diameter_range: tuple[float, float] = (5.0, 20.0),
    metal_intensity_range: tuple[float, float] = (0.5, 1.0),
    metal_position_jitter: float = 10.0,
    low_dose_fraction_range: tuple[float, float] = (0.05, 0.25),
    # None = let each path use its own calibrated default: the image-domain v1 keeps 1e5,
    # the projection-domain v2 uses DEFAULT_FULL_DOSE_PHOTONS_V2. A caller that passes a
    # number overrides both, which is what a sweep wants.
    low_dose_full_dose_photons: Optional[float] = None,
    low_dose_attenuation_scale: float = 0.35,
    low_dose_electronic_noise_std: float = 3.0,
    low_dose_detector_cross_talk: float = 0.02,
    low_dose_dark_current_counts: float = 0.0,
    low_dose_detector_gain_variation: float = 0.0,
    low_dose_detector_gain_kernel_size: int = 17,
    low_dose_simulate_noisy_calibration: bool = False,
    low_dose_max_intensity_noise_std: float = 0.20,
    b0_estimation_error_enabled: bool = True,
    b0_estimation_low_freq_scale: float = 0.15,
    b0_estimation_iid_scale: float = 0.03,
    b0_estimation_patch_prob: float = 0.2,
    b0_estimation_patch_magnitude_scale: float = 0.5,
    b1_estimation_error_enabled: bool = True,
    b1_estimation_smoothing_kernel: int = 7,
    b1_estimation_iid_scale: float = 0.05,
    metal_geometry_types: tuple[str, ...] = ("sphere", "rod", "disk", "screw", "blob"),
    metal_geometry_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0),
    metal_boundary_blur_sigma_range: tuple[float, float] = (0.5, 2.0),
    metal_boundary_threshold_drift: float = 0.15,
    slice_densify: bool = False,
    slice_densify_mode: str = "nearest",
    slice_gap_vox_range: tuple[float, float] = (0.0, 0.0),
    slice_ct_plateau_fraction: float = 0.60,
    slice_mr_truncate_sigma: float = 3.0,
    modalities: Optional[Sequence[str]] = None,
    sequence_types: Optional[Sequence[str]] = None,
    native_shapes: Optional[Sequence[Sequence[int]]] = None,
    cached_observed: "torch.Tensor | None" = None,
    cached_observed_mask: "torch.Tensor | None" = None,
    synthesis_profile: Optional[str] = None,
    non_blocking: bool = True,
    # v4.1 named devices. Forwarded, not just accepted downstream: this wrapper is what every
    # trainer calls, and until now the named-device knobs existed only on
    # build_reconstruction_task_batch, so no training run ever drew a named device.
    metal_implant_types: "tuple[str, ...] | None" = None,
    metal_implant_size_scale: float = 1.0,
    metal_anatomies: "Sequence | None" = None,
) -> ReconstructionTaskBatch:
    x, task_ids = unpack_volume_task_batch(batch)
    if isinstance(batch, dict):
        if modalities is None:
            modalities = batch.get("modality")
        if sequence_types is None:
            sequence_types = batch.get("sequence_type")
        if cached_observed is None:
            cached_observed = batch.get("cached_observed")
            cached_observed_mask = batch.get("cached_observed_mask")
        if native_shapes is None:
            ns = batch.get("native_shape")
            if ns is not None:
                native_shapes = [[int(v) for v in row] for row in ns]
        if metal_anatomies is None:
            metal_anatomies = batch.get("anatomy")
    x = x.to(device=device, non_blocking=non_blocking)
    task_ids = task_ids.to(device=device, non_blocking=non_blocking)
    return build_reconstruction_task_batch(
        x,
        task_ids=task_ids,
        sparse_keep_levels=sparse_keep_levels,
        sparse_keep_weights=sparse_keep_weights,
        motion_corruption_pct_range=motion_corruption_pct_range,
        motion_translation_std=motion_translation_std,
        motion_rotation_std=motion_rotation_std,
        motion_n_seg_min=motion_n_seg_min,
        motion_n_seg_max=motion_n_seg_max,
        motion_preserve_center_pct=motion_preserve_center_pct,
        motion_sampling_scheme=motion_sampling_scheme,
        motion_freq_encoding_dims=motion_freq_encoding_dims,
        motion_nufft_eps=motion_nufft_eps,
        b0_shift_range=b0_shift_range,
        b0_phase_encoding_dims=b0_phase_encoding_dims,
        b1_bias_range=b1_bias_range,
        gibbs_retained_fraction_range=gibbs_retained_fraction_range,
        gibbs_acquisition_axes=gibbs_acquisition_axes,
        wrap_fov_fraction_range=wrap_fov_fraction_range,
        wrap_phase_encoding_axes=wrap_phase_encoding_axes,
        wrap_acquisition=wrap_acquisition,
        susceptibility_sequence=susceptibility_sequence,
        susceptibility_placement=susceptibility_placement,
        susceptibility_peak_shift_vox_range=susceptibility_peak_shift_vox_range,
        susceptibility_readout_axes=susceptibility_readout_axes,
        # ===== NEW: Pass metal artifact parameters =====
        metal_diameter_range=metal_diameter_range,
        metal_intensity_range=metal_intensity_range,
        metal_position_jitter=metal_position_jitter,
        low_dose_fraction_range=low_dose_fraction_range,
        low_dose_full_dose_photons=low_dose_full_dose_photons,
        low_dose_attenuation_scale=low_dose_attenuation_scale,
        low_dose_electronic_noise_std=low_dose_electronic_noise_std,
        low_dose_detector_cross_talk=low_dose_detector_cross_talk,
        low_dose_dark_current_counts=low_dose_dark_current_counts,
        low_dose_detector_gain_variation=low_dose_detector_gain_variation,
        low_dose_detector_gain_kernel_size=low_dose_detector_gain_kernel_size,
        low_dose_simulate_noisy_calibration=low_dose_simulate_noisy_calibration,
        low_dose_max_intensity_noise_std=low_dose_max_intensity_noise_std,
        b0_estimation_error_enabled=b0_estimation_error_enabled,
        b0_estimation_low_freq_scale=b0_estimation_low_freq_scale,
        b0_estimation_iid_scale=b0_estimation_iid_scale,
        b0_estimation_patch_prob=b0_estimation_patch_prob,
        b0_estimation_patch_magnitude_scale=b0_estimation_patch_magnitude_scale,
        b1_estimation_error_enabled=b1_estimation_error_enabled,
        b1_estimation_smoothing_kernel=b1_estimation_smoothing_kernel,
        b1_estimation_iid_scale=b1_estimation_iid_scale,
        metal_geometry_types=metal_geometry_types,
        metal_geometry_weights=metal_geometry_weights,
        metal_boundary_blur_sigma_range=metal_boundary_blur_sigma_range,
        metal_boundary_threshold_drift=metal_boundary_threshold_drift,
        slice_densify=slice_densify,
        slice_densify_mode=slice_densify_mode,
        slice_gap_vox_range=slice_gap_vox_range,
        slice_ct_plateau_fraction=slice_ct_plateau_fraction,
        slice_mr_truncate_sigma=slice_mr_truncate_sigma,
        modalities=modalities,
        sequence_types=sequence_types,
        native_shapes=native_shapes,
        cached_observed=cached_observed,
        cached_observed_mask=cached_observed_mask,
        synthesis_profile=synthesis_profile,
        metal_implant_types=metal_implant_types,
        metal_implant_size_scale=metal_implant_size_scale,
        metal_anatomies=metal_anatomies,
    )


__all__ = [
    "SYNTHESIS_PROFILES",
    "TASK_WRAP_AROUND",
    "TASK_SUSCEPTIBILITY",
    "active_synthesis_profile",
    "set_synthesis_profile",
    "TASK_B0_INHOMOGENEITY",
    "TASK_B1_INHOMOGENEITY",
    "TASK_GIBBS_RINGING",
    "TASK_LOW_DOSE_CT",
    "TASK_METAL_ARTIFACT",  # ===== NEW: Metal artifact task =====
    "TASK_MOTION_ARTIFACT",
    "TASK_SLICE_THICKNESS",
    "ReconstructionTaskBatch",
    "apply_reconstruction_constraints",
    "build_reconstruction_task_batch",
    "prepare_reconstruction_task_batch",
    "project_observed",
    "unpack_volume_task_batch",
]
