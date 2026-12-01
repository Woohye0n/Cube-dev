"""MRI susceptibility artifact from dental prostheses, surgical clips and other small implants.

WHAT THE SCANNER SEES. A ferromagnetic or paramagnetic implant is magnetised by B0 and becomes a
dipole. The field it adds falls off as 1/r^3 and, crucially, is not monotonic: it is positive
along B0 and negative perpendicular to it, giving the artifact its lobed, bow-tie shape rather
than a symmetric blob. Three things follow, and a synthesis that produces only the first one does
not look like the real thing:

1. SIGNAL VOID. Within and around the implant the field varies so steeply across a voxel that the
   spins dephase before readout. The void is always larger than the metal itself ("blooming").

2. GEOMETRIC DISPLACEMENT ALONG READOUT. Off-resonance is indistinguishable from position along
   the frequency-encode axis, so tissue is displaced by dB0/BW voxels. This is what makes the
   artifact directional: it shifts along readout and barely at all along phase-encode.

3. PILE-UP. The displacement is not uniform, so the map compresses on one side of the implant and
   stretches on the other. Compressed tissue stacks into fewer voxels and appears as a BRIGHT rim;
   stretched tissue thins out into a dark band. The bright rim opposite a dark band is the single
   most recognisable feature of a dental artifact.

WHY FORWARD SCATTER AND NOT grid_sample. Pile-up is a many-to-one mapping. A backward warp
(grid_sample) asks "what belongs at this output voxel" and answers with one interpolated sample,
so it reproduces the displacement and the void but CANNOT brighten anything -- it conserves
intensity per output voxel by construction. Only a forward splat, where several source voxels
accumulate into the same output voxel, produces the bright rim. So this module scatters with
linear splatting along the readout axis and accepts the cost.

ORIENTATION. B0 is taken as array axis 0, which is the slice axis the loader puts z on; for the
head and neck scans this corpus contains, that is superior-inferior, i.e. the true B0 direction of
a cylindrical-bore magnet. Anterior/posterior is NOT distinguished: the corpus does not carry a
consistent orientation convention, so implants are placed on the tissue surface in the inferior
part of the volume (jaw and neck for a head scan) rather than at an anatomically named tooth.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


#: v4 sequence dependence, asked for by the v3 review ("이미지 분류를 TE와 시퀀스, 예를 들면
#: spin-echo나 gradient-echo, EPI 등의 경우로 나누시는 게 좋겠습니다"). v3 produced one
#: sequence-agnostic artifact, which is wrong in a way a radiologist reads immediately: a spin
#: echo refocuses STATIC dephasing with its 180 deg pulse, so the same implant that blooms on GRE
#: is nearly quiet on SE, while EPI is worse than either because its phase-encode bandwidth is
#: tiny and the geometric shift scales as 1/bandwidth.
#:
#:   dephasing_scale  how much intravoxel signal loss survives the refocusing pulse
#:   shift_scale      geometric displacement relative to a spoiled GRE readout
#:   te_ms            the echo times each sequence is actually run at
SEQUENCES: dict[str, dict] = {
    "se":  {"te_ms": (80.0, 120.0), "te_ref_ms": 100.0, "dephasing_scale": 0.20, "shift_scale": 0.25},
    "gre": {"te_ms": (10.0, 30.0),  "te_ref_ms": 20.0,  "dephasing_scale": 1.00, "shift_scale": 1.00},
    "epi": {"te_ms": (50.0, 90.0),  "te_ref_ms": 70.0,  "dephasing_scale": 1.30, "shift_scale": 3.00},
}


@dataclass(frozen=True)
class SusceptibilityConfig:
    n_sources_range: tuple[int, int] = (1, 3)
    # Implant radius in voxels. A molar amalgam is ~4-6 mm; at 1 mm isotropic that is 2-3 voxels
    # of radius, and an aneurysm clip is smaller still.
    source_radius_vox_range: tuple[float, float] = (1.5, 3.5)
    # Peak geometric displacement in voxels. Governed by dB0/bandwidth-per-pixel in reality; at a
    # typical 200 Hz/px readout a dental amalgam displaces tissue by several voxels.
    peak_shift_vox_range: tuple[float, float] = (3.0, 12.0)
    readout_axes: tuple[int, ...] = (1, 2)
    # Void radius as a multiple of the implant radius (blooming).
    void_radius_scale: float = 2.2
    # Strength of the gradient-driven dephasing that widens the void beyond its hard core.
    dephasing_strength: float = 3.0
    # Sources are placed where there is tissue, in the inferior fraction of the volume.
    tissue_threshold: float = 0.12
    inferior_fraction: float = 0.45
    # v4 placement. "inferior_surface" is the v3 behaviour and assumes the volume actually
    # contains a jaw; on a brain-dominant volume its inferior 45% is cerebellum, which is what the
    # review caught ("공동 두 개가 소뇌 영역 안에 있습니다"). "intracranial" places the source
    # inside the parenchyma, away from the surface, which is where an aneurysm or haemostatic clip
    # really sits and which the reviewer confirmed is feasible on this corpus.
    placement: str = "intracranial"
    interior_erosion_vox: int = 12      # keep intracranial sources off the scalp/skull surface
    # v4 sequence dependence; None -> sequence-agnostic v3 behaviour.
    sequence: str | None = "gre"
    te_ms: float | None = None          # None -> draw from the sequence's own TE range
    # Field values are clipped before normalisation: the analytic dipole diverges at r -> 0 and a
    # single unclipped voxel would set the scale for the whole map and flatten everything else.
    field_clip_quantile: float = 0.999


def _dipole_field(shape: tuple[int, int, int], centre, radius: float, device) -> torch.Tensor:
    """Field of one magnetised sphere on the voxel grid, in arbitrary units.

    ``(3cos^2(theta) - 1) / r^3`` with theta from B0 (axis 0). Inside the sphere the analytic form
    diverges, so the core is filled with the value at the surface -- the core is going to be voided
    anyway and only its sign matters for the surrounding lobes.
    """
    zz, yy, xx = torch.meshgrid(
        *[torch.arange(s, device=device, dtype=torch.float32) for s in shape], indexing="ij"
    )
    dz, dy, dx = zz - centre[0], yy - centre[1], xx - centre[2]
    r2 = dz * dz + dy * dy + dx * dx
    r = torch.sqrt(r2.clamp_min(1e-6))
    cos2 = (dz * dz) / r2.clamp_min(1e-6)
    field = (radius ** 3) * (3.0 * cos2 - 1.0) / r.clamp_min(radius) ** 3
    return field


def _scatter_along_axis(vol: torch.Tensor, shift: torch.Tensor, axis: int) -> torch.Tensor:
    """Forward-splat ``vol`` by a per-voxel ``shift`` along ``axis`` with linear weights.

    Many-to-one by design: where the shift map compresses, several source voxels land on the same
    output voxel and their intensities add. That accumulation IS the pile-up.
    """
    n = vol.shape[axis]
    v = vol.movedim(axis, 0).reshape(n, -1)
    s = shift.movedim(axis, 0).reshape(n, -1)
    base = torch.arange(n, device=vol.device, dtype=torch.float32).unsqueeze(1)
    dst = base + s
    lo = torch.floor(dst)
    w_hi = dst - lo
    out = torch.zeros_like(v)
    for idx_f, w in ((lo, 1.0 - w_hi), (lo + 1.0, w_hi)):
        valid = (idx_f >= 0) & (idx_f <= n - 1)
        idx = idx_f.clamp(0, n - 1).long()
        out.scatter_add_(0, idx, v * w * valid)
    return out.reshape(vol.movedim(axis, 0).shape).movedim(0, axis)


@torch.no_grad()
def apply_susceptibility(
    vol: torch.Tensor,
    *,
    peak_shift_vox: float,
    readout_axis: int,
    n_sources: int,
    cfg: SusceptibilityConfig = SusceptibilityConfig(),
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Corrupt one ``[D,H,W]`` volume. Returns ``(observed, void_mask)``.

    ``void_mask`` is where signal was destroyed rather than moved. A scanner cannot produce this
    map, so it is returned for analysis and NOT used as conditioning.
    """
    if vol.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(vol.shape)}")
    device = vol.device
    shape = tuple(int(s) for s in vol.shape)
    img = vol.float()

    tissue = img > float(cfg.tissue_threshold)
    if str(cfg.placement) == "intracranial":
        # Erode the tissue mask so sources land in the interior, not on the scalp. Max-pooling the
        # BACKGROUND by k and inverting is an erosion of the foreground by k, and it runs on GPU
        # without a morphology dependency.
        k = int(cfg.interior_erosion_vox)
        if k > 0:
            bg = (~tissue).float()[None, None]
            grown = torch.nn.functional.max_pool3d(bg, kernel_size=2 * k + 1, stride=1, padding=k)
            candidates = tissue & (grown[0, 0] < 0.5)
        else:
            candidates = tissue.clone()
        if not bool(candidates.any()):                 # erosion ate everything -> fall back
            candidates = tissue
    else:
        z_limit = max(1, int(shape[0] * float(cfg.inferior_fraction)))
        candidates = tissue.clone()
        candidates[z_limit:] = False
        if not bool(candidates.any()):                 # no inferior tissue -> allow anywhere
            candidates = tissue
    if not bool(candidates.any()):                     # empty volume
        return img.clone(), torch.zeros_like(img)

    flat = candidates.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    field = torch.zeros(shape, device=device, dtype=torch.float32)
    core = torch.zeros(shape, device=device, dtype=torch.bool)
    lo_r, hi_r = (float(v) for v in cfg.source_radius_vox_range)
    for _ in range(max(1, int(n_sources))):
        pick = int(flat[torch.randint(flat.numel(), (1,), device=device, generator=generator)].item())
        centre = (pick // (shape[1] * shape[2]),
                  (pick // shape[2]) % shape[1],
                  pick % shape[2])
        radius = float(torch.empty(1, device=device).uniform_(lo_r, hi_r, generator=generator).item())
        field = field + _dipole_field(shape, centre, radius, device)
        zz, yy, xx = torch.meshgrid(
            *[torch.arange(s, device=device, dtype=torch.float32) for s in shape], indexing="ij"
        )
        rr = torch.sqrt((zz - centre[0]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[2]) ** 2)
        core |= rr <= radius * float(cfg.void_radius_scale)

    scale = torch.quantile(field.abs().reshape(-1).float(), float(cfg.field_clip_quantile))
    field = (field / scale.clamp_min(1e-6)).clamp_(-1.0, 1.0)

    # Sequence/TE scaling. Dephasing is the part the 180 deg pulse undoes, so it carries both the
    # sequence factor and the TE ratio; the geometric shift carries only the sequence factor,
    # because it is set by readout bandwidth rather than by echo time.
    deph_scale, shift_scale = 1.0, 1.0
    if cfg.sequence is not None:
        seq = SEQUENCES.get(str(cfg.sequence).lower())
        if seq is None:
            raise ValueError(f"unknown sequence {cfg.sequence!r}; choose from {sorted(SEQUENCES)}")
        te = float(cfg.te_ms) if cfg.te_ms is not None else float(
            torch.empty(1, device=device).uniform_(*seq["te_ms"], generator=generator).item())
        deph_scale = float(seq["dephasing_scale"]) * (te / float(seq["te_ref_ms"]))
        shift_scale = float(seq["shift_scale"])

    shift = field * float(peak_shift_vox) * shift_scale
    observed = _scatter_along_axis(img, shift, readout_axis)

    # Dephasing: the readout-direction gradient of the displacement is what spreads signal within
    # a voxel. The reference is FIXED at 1.0 -- a gradient of one voxel of displacement per voxel
    # is total compression, so it is a physical unit, not a property of this volume. Normalising
    # by the volume's own gradient quantile instead (as the first version did) divides the peak
    # shift out of both numerator and denominator, which made the dropout identical at 3 and 12
    # voxels and flattened the whole severity sweep: L1 came out 0.0218 / 0.0220 / 0.0221.
    grad = torch.gradient(shift, dim=readout_axis)[0].abs()
    observed = observed * torch.exp(-float(cfg.dephasing_strength) * deph_scale * grad.clamp(0.0, 3.0))
    observed = observed.masked_fill(core, 0.0)
    return observed.clamp_(0.0, 1.0), core.float()


@torch.no_grad()
def build_susceptibility_observation_batch(
    dense_vol: torch.Tensor,
    peak_shift_vox_range: tuple[float, float] | None = None,
    readout_axes: tuple[int, ...] | None = None,
    *,
    cfg: SusceptibilityConfig = SusceptibilityConfig(),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[B,1,D,H,W]`` -> ``(observed, void_mask, realised_peak_shift)``."""
    if dense_vol.ndim != 5 or dense_vol.shape[1] != 1:
        raise ValueError(f"expected [B,1,D,H,W], got {tuple(dense_vol.shape)}")
    lo, hi = (float(v) for v in (peak_shift_vox_range or cfg.peak_shift_vox_range))
    if lo > hi:
        lo, hi = hi, lo
    axes = tuple(int(a) for a in (readout_axes or cfg.readout_axes))
    if not axes or any(a not in (0, 1, 2) for a in axes):
        raise ValueError(f"readout_axes must be a non-empty subset of (0,1,2), got {axes}")
    n_lo, n_hi = (int(v) for v in cfg.n_sources_range)

    observed = torch.empty_like(dense_vol)
    void = torch.zeros_like(dense_vol)
    realised = torch.empty_like(dense_vol)
    for b in range(dense_vol.shape[0]):
        shift = float(torch.empty(1, device=dense_vol.device).uniform_(lo, hi).item())
        axis = axes[int(torch.randint(len(axes), (1,), device=dense_vol.device).item())]
        n_src = int(torch.randint(n_lo, n_hi + 1, (1,), device=dense_vol.device).item())
        obs_b, void_b = apply_susceptibility(
            dense_vol[b, 0], peak_shift_vox=shift, readout_axis=axis, n_sources=n_src, cfg=cfg
        )
        observed[b, 0] = obs_b
        void[b, 0] = void_b
        realised[b, 0] = shift
    return observed, void, realised
