"""MRI wrap-around (aliasing) from a phase-encode FOV smaller than the object.

WHAT THE SCANNER DOES. The phase-encode FOV is set by the k-space sample spacing: FOV_pe =
1/dk_pe. Anatomy lying outside that FOV does not disappear — it is indistinguishable from anatomy
one FOV further in, so it folds onto the opposite edge of the image. Radiologists see this as the
nose superimposed on the back of the head, or arms folded onto the abdomen. It is one of the most
common protocol artifacts, and unlike the other degradations here it is purely a sampling effect:
no noise, no blur, no signal loss.

WHY THERE IS NO ZOOM. Aliasing is a convolution with a Dirac comb of spacing FOV_pe: the object
is replicated every FOV voxels along the phase axis and the replicas superpose. On an unchanged
reconstruction grid that needs the object to extend past the FOV -- NOT past the grid. An earlier
version of this module conflated the two, concluded that in-place aliasing was impossible on these
cropped volumes, and instead cropped to the FOV and resampled back, which magnified the output by
grid/FOV. Once the FOV is a fraction of the OBJECT (see _object_extent) the object exceeds it by
construction, so the replicate-and-sum runs directly on the 256 grid and the anatomy keeps its
scale. The measurement that forced this: at FOV 90% the crop-and-resample path put only 5.4-5.7%
of its change into the fold and the other 94% into a 1.5x magnification, so a model trained on it
would learn to de-zoom rather than to de-alias -- and a 50% magnification is not what a
radiologist calls wrap-around anyway.

HOW THE FOLDED SIGNAL COMBINES. Real aliasing superposes complex signal; these volumes are
magnitudes with no phase, so the superposition has to be approximated. Adding magnitudes -- the
obvious choice, and the first one written here -- overstates it badly, saturating the folded
anatomy to white until it stops being readable. Root-sum-of-squares is what incoherent
superposition of two magnitudes actually gives, and it keeps the fold while leaving the anatomy
intact. Measured on the in-place path across the ladder (the figures quoted here before were
taken on the crop-and-resample path and no longer describe this code): in-plane FOV 96% -> 72%
raises total signal 1.36x -> 1.79x and newly clips 0.13% -> 0.68% of voxels, against 0.32%
already at the ceiling in the clean volume. RSS still cannot reproduce the partial cancellation
real phase produces, so the fold here stays somewhat more conspicuous than a worst-case real one
-- the honest direction for something the model must learn to undo.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class WrapAroundConfig:
    # Fraction of the object extent that the phase-encode FOV covers. 1.0 = no wrap.
    fov_fraction_range: tuple[float, float] = (0.72, 0.92)
    # Candidate phase-encode axes within [D,H,W]. Axis 0 is the slice direction: 2-D multi-slice
    # acquisitions cannot alias along it (each slice is excited separately), so it is excluded.
    # A 3-D sequence can alias along the second phase-encode axis, which is one of these two.
    phase_encoding_axes: tuple[int, ...] = (1, 2)
    min_fov_voxels: int = 32
    # Intensity above which a voxel counts as subject, for the object-extent measurement.
    object_threshold: float = 0.08
    # v4: 3-D slice-encoding aliasing, requested by the v3 review -- "3D 이미지에서는
    # slice-encoding 방향으로도 artifact가 생깁니다. 뇌/척추 3D 시퀀스의 시상/관상면
    # 이미지에서 위아래 끝이 반대편으로 넘어오는 형태로 흔히 봅니다."
    # A 3-D acquisition phase-encodes along the slab direction as well, so it CAN alias along
    # axis 0; the wrap then shows on sagittal/coronal reformats as the top of the head folding in
    # at the bottom, which is the presentation the reviewer describes. 2-D keeps the v3 behaviour.
    acquisition: str = "2d"             # "2d" | "3d"
    # Slab oversampling makes slice-direction wrap milder than in-plane wrap on real scanners, so
    # the 3-D slice axis gets its own, gentler FOV range rather than reusing the in-plane one.
    slice_fov_fraction_range: tuple[float, float] = (0.82, 0.96)


#: A slice counts as holding the subject when its tissue area reaches this fraction of the
#: fullest slice. Chosen to exclude the near-empty end slices of a head volume (area ~0.001 of
#: a peak ~0.45) while keeping the tapering neck and vertex (area ~0.05-0.1 of peak).
_EXTENT_AREA_FRACTION: float = 0.10


def _alias_on_grid(vol: torch.Tensor, axis: int, fov: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Replicate ``vol`` with period ``fov`` along ``axis`` and sum, on the unchanged grid.

    ``observed[j] = sum_m vol[j + m*fov]`` over every shift that stays in range -- the Dirac-comb
    convolution that undersampling k-space by 1/fov performs. Returns ``(sum, occupancy)`` where
    occupancy counts how many source samples reached each output sample, so occupancy > 1 marks
    the fold band from the geometry alone, with no reference to the clean volume.
    """
    n = int(vol.shape[axis])
    moved = vol.movedim(axis, 0)
    acc = torch.zeros_like(moved)
    occ = torch.zeros(n, device=vol.device, dtype=moved.dtype)
    ones = torch.ones(n, device=vol.device, dtype=moved.dtype)
    m_max = n // max(fov, 1) + 1
    for m in range(-m_max, m_max + 1):
        shift = m * fov
        if shift >= n or -shift >= n:
            continue
        if shift >= 0:                     # out[j] += src[j + shift]
            acc[: n - shift] += moved[shift:]
            occ[: n - shift] += ones[shift:]
        else:                              # out[j] += src[j - |shift|]
            t = -shift
            acc[t:] += moved[: n - t]
            occ[t:] += ones[: n - t]
    shape = [1] * moved.ndim
    shape[0] = n
    return acc.movedim(0, axis), occ.reshape(shape).expand_as(moved).movedim(0, axis)


@torch.no_grad()
def _object_extent(vol: torch.Tensor, axis: int, threshold: float) -> int:
    """Voxels along ``axis`` that actually hold the subject.

    Falls back to the full grid when nothing clears the threshold, so an empty or oddly scaled
    volume degrades to the old grid-relative behaviour instead of raising.
    """
    dims = tuple(d for d in range(vol.ndim) if d != axis)
    # Per-slice tissue AREA, not "does any voxel clear the threshold". An any()-based extent is
    # decided by its worst outlier: on an OpenMind MPRAGE whose head spans D 32-223, a handful of
    # stray voxels at the array edges (tissue area 0.0005, i.e. 0.05% of the slice) reported
    # extent = 256, so FOV 90% folded two 13-voxel slabs of empty air. The fold then contributed
    # 1.0% of the change and the remaining 99% was pure magnification -- a zoom wearing a wrap
    # label, which is the same no-op-labelled-as-degraded failure that moving the FOV from
    # grid-relative to object-relative was supposed to end.
    area = (vol > float(threshold)).float().mean(dim=dims)
    peak = float(area.max())
    if peak <= 0.0:
        return int(vol.shape[axis])
    idx = torch.nonzero(area >= _EXTENT_AREA_FRACTION * peak, as_tuple=False).flatten()
    if idx.numel() == 0:
        return int(vol.shape[axis])
    return int(idx.max() - idx.min()) + 1


def apply_wrap_around(
    vol: torch.Tensor,
    *,
    fov_fraction: float,
    axis: int,
    cfg: WrapAroundConfig = WrapAroundConfig(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias a single ``[D,H,W]`` volume. Returns ``(observed, fold_map)``.

    ``fold_map`` marks, on the output grid, where folded-in tissue landed on top of tissue that
    genuinely belongs there. It is derived from the geometry alone (not from the clean volume), so
    it is deployable conditioning rather than an oracle: a scanner knows its own FOV.
    """
    if vol.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(vol.shape)}")
    n = int(vol.shape[axis])
    # v4: the FOV is a fraction of the OBJECT, not of the grid -- which is what this config has
    # always claimed ("Fraction of the object extent that the phase-encode FOV covers") and what
    # aliasing physically depends on: tissue outside the prescribed FOV is what folds, and a
    # scanner's FOV is prescribed around the patient, not around an array.
    #
    # Taking the fraction of the grid instead made the degradation a no-op on any volume whose
    # subject does not reach the array edge. On an OpenMind T1w with tissue spanning voxels 37-219
    # of 256, FOV 92% keeps the central 235 -- the whole head -- so nothing folded, yet the sample
    # was still labelled wrap-degraded. The reality check found this on the second volume it drew.
    extent = _object_extent(vol, axis, cfg.object_threshold)
    fov = int(round(float(fov_fraction) * float(extent)))
    fov = max(int(cfg.min_fov_voxels), min(n, fov - (fov % 2)))
    if fov >= n:                                    # nothing lies outside the FOV
        return vol.clone(), torch.zeros_like(vol)

    # RSS, not a plain sum -- see the module docstring.
    acc, occupancy = _alias_on_grid(vol.float() ** 2, axis, fov)
    observed = acc.clamp_min(0.0).sqrt().clamp_(0.0, 1.0)
    # Where wrapped content can land AND there is signal to be confused by it. Geometry alone
    # (occupancy > 1) is true over grid - |n - 2*fov| voxels, about two thirds of the grid at a
    # realistic FOV, because air replicated onto air still counts as two samples; intersecting it
    # with the OBSERVED image -- not the clean one -- keeps the mask informative while staying
    # deployable, since a scanner knows both its own FOV and its own reconstruction.
    fold_map = ((occupancy > 1.5) & (observed > float(cfg.object_threshold))).to(observed.dtype)
    return observed, fold_map


@torch.no_grad()
def build_wrap_around_observation_batch(
    dense_vol: torch.Tensor,
    fov_fraction_range: tuple[float, float] | None = None,
    phase_encoding_axes: tuple[int, ...] | None = None,
    *,
    cfg: WrapAroundConfig = WrapAroundConfig(),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[B,1,D,H,W]`` -> ``(observed, fold_map, fov_fraction)``.

    ``fov_fraction`` is returned broadcast to volume shape so callers can log or condition on the
    realised severity without re-deriving it from the images.
    """
    if dense_vol.ndim != 5 or dense_vol.shape[1] != 1:
        raise ValueError(f"expected [B,1,D,H,W], got {tuple(dense_vol.shape)}")
    lo, hi = (float(v) for v in (fov_fraction_range or cfg.fov_fraction_range))
    if lo > hi:
        lo, hi = hi, lo
    if not 0.0 < lo <= hi <= 1.0:
        raise ValueError(f"fov_fraction_range must satisfy 0 < lo <= hi <= 1, got {(lo, hi)}")
    axes = tuple(int(a) for a in (phase_encoding_axes or cfg.phase_encoding_axes))
    if str(cfg.acquisition).lower() == "3d" and phase_encoding_axes is None:
        # A 3-D slab is phase-encoded along the slice direction too, so axis 0 joins the draw.
        axes = tuple(dict.fromkeys((0,) + axes))
    if not axes or any(a not in (0, 1, 2) for a in axes):
        raise ValueError(f"phase_encoding_axes must be a non-empty subset of (0,1,2), got {axes}")

    observed = torch.empty_like(dense_vol)
    fold = torch.zeros_like(dense_vol)
    realised = torch.empty_like(dense_vol)
    for b in range(dense_vol.shape[0]):
        f = float(torch.empty(1, device=dense_vol.device).uniform_(lo, hi).item())
        a = axes[int(torch.randint(len(axes), (1,), device=dense_vol.device).item())]
        if a == 0 and fov_fraction_range is None:
            # Slice-direction wrap is milder: slab oversampling is routine, in-plane oversampling
            # is not. Redraw f from the gentler slice range so a 3-D run does not report an
            # in-plane severity for an artifact that never reaches it.
            slo, shi = (float(v) for v in cfg.slice_fov_fraction_range)
            f = float(torch.empty(1, device=dense_vol.device).uniform_(slo, shi).item())
        obs_b, fold_b = apply_wrap_around(dense_vol[b, 0], fov_fraction=f, axis=a, cfg=cfg)
        observed[b, 0] = obs_b
        fold[b, 0] = fold_b
        realised[b, 0] = f
    return observed, fold, realised
