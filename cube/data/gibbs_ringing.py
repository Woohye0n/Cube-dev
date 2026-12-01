"""MRI Gibbs-ringing synthesis by finite Cartesian k-space acquisition.

Gibbs ringing is not additive image noise. It is the sinc point-spread response
produced when a finite Cartesian acquisition stops abruptly at the edge of its
sampled k-space. The implementation therefore applies a hard, centred
rectangular k-space support and reconstructs its zero-filled magnitude image.

v3, after clinical review of the v2 samples ("the mechanism is right but the image is not what one
pictures as Gibbs; real ringing is a few bright/dark bands PARALLEL to a sharp boundary — skull
inner table, cord-CSF, ventricle margin"):

  ONE axis, not two. v2 truncated both in-plane axes, which makes the response radially symmetric
  and reads as global softening rather than banding. Clinically the phase-encode direction is the
  truncated one (frequency encoding is cheap and sampled to full matrix), so the fringes run
  parallel to edges and along a single direction. Default is now one PE axis per volume.

  MILDER truncation. v2 kept 0.40-0.85 of k-space; 0.40 is far outside anything a scanner would
  produce and blurs the image instead of ringing it. A 256 acquisition reconstructed from a 192
  phase-encode matrix is ~0.75, so the range is now 0.65-0.90 — the regime where a handful of
  discrete fringes appear next to high-contrast boundaries.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import torch

from .motion_artifact import fft3_centered, ifft3_centered


# (0.62, 0.84), narrowed from (0.65, 0.90) on the v2 review.
#
# The review asked for the appearance, not just the mechanism: "대조가 급한 경계에 평행한 밝고
# 어두운 줄이 몇 개 반복되는 형태". Measured on an exact step edge, the number of alternating
# bands beside the edge is set by how much k-space is thrown away:
#     retain 0.90 -> 1 band     0.84 -> 3     0.82 -> 4     0.72 -> 7     0.62 -> ~9
# At 0.90 the profile just decays monotonically -- a soft halo, not banding -- so the top half of
# the old range could not produce what was described no matter how the sample was drawn.
#
# The lower bound is set by what a protocol actually prescribes rather than by taste: at a 256 FOV
# these fractions are reconstruction matrices of 159-215, and clinical brain phase matrices run
# 160-224. So every draw in this range is both a real protocol and visibly banded.
DEFAULT_GIBBS_RETAINED_FRACTION_RANGE = (0.62, 0.84)
# One entry per acquisition orientation; each entry is the PHASE-ENCODE axis (or axes) that the
# acquisition truncates. Single-axis entries reproduce the clinical appearance; ((1, 2),) — both
# in-plane axes at once, the v2 default — is kept available for 3D acquisitions that really do
# truncate two phase-encode directions.
DEFAULT_GIBBS_ACQUISITION_AXES = ((1,), (2,))


@dataclass(frozen=True)
class GibbsRingingConfig:
    retained_fraction_range: tuple[float, float] = DEFAULT_GIBBS_RETAINED_FRACTION_RANGE
    acquisition_axes: tuple[tuple[int, ...], ...] = DEFAULT_GIBBS_ACQUISITION_AXES


def _validate_axes(axes: Sequence[int]) -> tuple[int, ...]:
    out = tuple(int(axis) for axis in axes)
    if not out or len(set(out)) != len(out) or any(axis not in (0, 1, 2) for axis in out):
        raise ValueError(f"acquisition axes must be unique spatial axes in (0, 1, 2), got {out}")
    return out


def _odd_support_size(size: int, fraction: float) -> int:
    """Choose a DC-centred, conjugate-symmetric support whenever it is truncated."""
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"retained fraction must be in (0, 1], got {fraction}")
    if float(fraction) >= 1.0:
        return int(size)
    keep = min(max(int(round(int(size) * float(fraction))), 1), int(size) - 1)
    if keep % 2 == 0:
        keep = keep - 1 if keep > 1 else min(3, int(size) - 1)
    return max(1, keep)


def centered_cartesian_support(
    shape: Sequence[int],
    retained_fraction: float,
    acquisition_axes: Sequence[int],
    *,
    native_shape: Sequence[int] | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a centred hard k-space mask with shape ``[D, H, W]``.

    ``native_shape`` is the matrix the scan was acquired at, before this repo resampled it to a
    cube; when given, the retained fraction is a fraction of THAT rather than of the array.
    """
    spatial_shape = tuple(int(v) for v in shape)
    if len(spatial_shape) != 3 or any(v <= 0 for v in spatial_shape):
        raise ValueError(f"expected a positive 3D shape, got {spatial_shape}")
    axes = _validate_axes(acquisition_axes)
    support = torch.ones(spatial_shape, device=device, dtype=dtype)
    for axis in axes:
        size = spatial_shape[axis]
        # v4: truncate relative to the matrix the scan ACTUALLY acquired, not to the array.
        # Every volume in this corpus is resampled to 256^3 and a random sample of 20 OpenMind
        # scans had 20/20 with at least one native axis below 256 -- the FA/MD maps are
        # 112x112x60, i.e. 23-44% of the grid. Truncating 84% of 256 on such an axis removes no
        # acquired signal at all; what little it does remove is trilinear-interpolation sidelobe,
        # so the sample carries a gibbs label while the ringing is an artifact of the resize
        # (measured MAD 0.00053 against 0.00166 on a near-native volume).
        #
        # The native matrix is not estimated from the spectrum. An earlier attempt did that and
        # failed: trilinear upsampling leaves sidelobes well above any fixed relative threshold,
        # so the detector reported 256/256/256 for a 112x112x60 volume, and knee-finding located
        # the break on only one of three axes. The loader already returns `orig_shape_dhw`, so
        # the number is carried through instead of guessed.
        size_eff = size if native_shape is None else max(int(min(size, native_shape[axis])), 8)
        keep = _odd_support_size(size_eff, retained_fraction)
        if keep == size:
            continue
        centre = size // 2
        half = keep // 2
        line = torch.zeros(size, device=device, dtype=dtype)
        line[centre - half:centre + half + 1] = 1.0
        view = [1, 1, 1]
        view[axis] = size
        support = support * line.view(view)
    return support


def apply_gibbs_ringing(
    volume: torch.Tensor,
    retained_fraction: float,
    acquisition_axes: Sequence[int] = (1, 2),
    native_shape: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply finite Cartesian sampling to one ``[D,H,W]`` magnitude volume.

    Returns the zero-filled magnitude reconstruction, centred k-space support,
    and the acquired (masked) centred k-space. No apodization is applied:
    a hard acquisition boundary is the mechanism that creates Gibbs ringing.
    """
    if volume.ndim != 3:
        raise ValueError(f"expected volume [D,H,W], got {tuple(volume.shape)}")
    support = centered_cartesian_support(
        volume.shape,
        retained_fraction,
        acquisition_axes,
        native_shape=native_shape,
        device=volume.device,
        dtype=volume.dtype,
    )
    full_kspace = fft3_centered(volume).to(torch.complex64)
    acquired_kspace = full_kspace * support.to(full_kspace.dtype)
    observed = ifft3_centered(acquired_kspace).abs().to(volume.dtype).clamp_(0.0, 1.0)
    return observed, support, acquired_kspace


def build_gibbs_ringing_observation_batch(
    dense_vol: torch.Tensor,
    retained_fraction_range: tuple[float, float] | None = None,
    acquisition_axes: tuple[tuple[int, ...], ...] | None = None,
    *,
    native_shapes: Sequence[Sequence[int]] | None = None,
    cfg: GibbsRingingConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, ...]]]:
    """Synthesize Gibbs ringing for ``[B,1,D,H,W]`` MRI batches.

    The returned support and acquired spectrum can be passed directly to the
    reconstruction pipeline's centred k-space data-consistency projection.

    ``cfg`` and the two explicit arguments are equivalent ways to say the same thing; an explicit
    argument wins where it is given. GibbsRingingConfig used to be exported without being consumed
    anywhere, so constructing one and handing it over had no effect at all -- the same silent
    no-op that metal's implant size and low-dose's photon count each turned out to be. The None
    sentinels matter: defaulting the arguments to the module constants instead would let a caller
    who passed only cfg have it overwritten by those defaults, which is exactly how the low-dose
    version of this bug worked.
    """
    if dense_vol.ndim != 5 or dense_vol.shape[1] != 1:
        raise ValueError(f"expected dense_vol [B,1,D,H,W], got {tuple(dense_vol.shape)}")
    base = cfg or GibbsRingingConfig()
    if retained_fraction_range is None:
        retained_fraction_range = base.retained_fraction_range
    if acquisition_axes is None:
        acquisition_axes = base.acquisition_axes
    low, high = (float(v) for v in retained_fraction_range)
    if low > high:
        low, high = high, low
    if not 0.0 < low <= high <= 1.0:
        raise ValueError(
            f"retained_fraction_range must satisfy 0 < low <= high <= 1, got {(low, high)}"
        )
    axis_options = tuple(_validate_axes(axes) for axes in acquisition_axes)
    if not axis_options:
        raise ValueError("acquisition_axes must contain at least one axis tuple")

    observed = torch.empty_like(dense_vol)
    support = torch.zeros_like(dense_vol)
    acquired = torch.zeros(dense_vol.shape, device=dense_vol.device, dtype=torch.complex64)
    fractions = torch.empty(dense_vol.shape[0], device=dense_vol.device, dtype=torch.float32)
    selected_axes: list[tuple[int, ...]] = []
    for batch_idx in range(dense_vol.shape[0]):
        fraction = random.uniform(low, high)
        axes = random.choice(axis_options)
        observed_i, support_i, acquired_i = apply_gibbs_ringing(
            dense_vol[batch_idx, 0],
            retained_fraction=fraction,
            acquisition_axes=axes,
            native_shape=(None if native_shapes is None else native_shapes[batch_idx]),
        )
        observed[batch_idx, 0] = observed_i
        support[batch_idx, 0] = support_i
        acquired[batch_idx, 0] = acquired_i
        fractions[batch_idx] = fraction
        selected_axes.append(axes)
    return observed, support, acquired, fractions, selected_axes


__all__ = [
    "DEFAULT_GIBBS_ACQUISITION_AXES",
    "DEFAULT_GIBBS_RETAINED_FRACTION_RANGE",
    "GibbsRingingConfig",
    "apply_gibbs_ringing",
    "build_gibbs_ringing_observation_batch",
    "centered_cartesian_support",
]
