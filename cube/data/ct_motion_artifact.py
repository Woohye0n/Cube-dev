"""CT-specific motion artifact synthesis (sinogram / projection domain).

Unlike MRI motion (k-space line corruption, see ``motion_artifact.py``), CT acquires
*projections* (Radon transform / sinogram) as the gantry rotates. Patient motion during the
scan makes the projections mutually inconsistent, so filtered back-projection (FBP) produces
the characteristic CT motion artifacts — streaks, doubling/edge-splitting and blur — rather
than ghosts.

Method (standard sinogram-domain motion simulation; cf. sinogram-domain CT motion works such as
Sebastian et al., "Simulating Sinogram-Domain Motion ... in HR-pQCT", arXiv:2509.10961, 2025,
and the broader projection-inconsistency CT-motion literature):
  1. Forward-project the clean image to a sinogram (parallel beam), one view per gantry angle.
  2. The patient follows a time-varying *rigid in-plane* pose (rotation + translation); each
     view is the projection of the object **at its pose at that view's acquisition time** —
     i.e. inconsistent views.
  3. Reconstruct the inconsistent sinogram with FBP -> motion-corrupted image.
To keep the clean target exact (avoid FBP round-trip degradation leaking into the pair), we add
only the *motion residual* ``FBP(motion_sino) - FBP(clean_sino)`` onto the true clean image.

Processed per axial slice (gantry rotates in-plane); the same rigid trajectory is shared by all
slices (rigid body). Through-plane motion is not modelled (standard for in-plane CT-motion sim).

Torch / GPU; ``apply_ct_motion`` returns the corrupted volume. ``build_ct_motion_observation_batch``
matches the MRI-motion builder contract (observed, central-cube mask, FFT(observed)) so the same
low-frequency conditioning is reused downstream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .motion_artifact import fft3_centered, get_center_square_mask, build_kspace_line_mask_from_tensor


@dataclass
class CTMotionConfig:
    n_angles: int = 128                 # gantry views over 180deg (parallel beam)
    rotation_std_deg: float = 3.0       # in-plane rotation amplitude
    translation_frac_std: float = 0.02  # translation amplitude as fraction of FOV
    n_traj_components: int = 4          # smooth trajectory low-freq components
    n_events: int = 1                   # sudden movement events (step changes)
    event_rotation_std_deg: float = 4.0
    event_translation_frac_std: float = 0.03
    motion_onset_frac: float = 0.3      # still until this fraction of the scan, then moves


# ---------------------------------------------------------------------------
def _affine(x: torch.Tensor, rot: float, tx: float, ty: float) -> torch.Tensor:
    """Rotate [B,H,W] by ``rot`` (rad) about the center and translate by (tx,ty) in normalized
    [-1,1] output coords. Bilinear, zero-padded."""
    B, H, W = x.shape
    c, s = math.cos(rot), math.sin(rot)
    theta = torch.tensor([[c, -s, tx], [s, c, ty]], dtype=x.dtype, device=x.device)[None].expand(B, 2, 3)
    grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
    return F.grid_sample(x[:, None], grid, align_corners=False, padding_mode="zeros")[:, 0]


def _ramp_filter(proj: torch.Tensor) -> torch.Tensor:
    """Apply the ramp (Ram-Lak) filter along the detector axis of [B, A, W]."""
    W = proj.shape[-1]
    n = 1
    while n < 2 * W:
        n *= 2
    freqs = torch.fft.rfftfreq(n, device=proj.device)
    ramp = (2.0 * freqs).to(proj.dtype)  # |f|, scaled
    P = torch.fft.rfft(proj, n=n, dim=-1)
    filt = torch.fft.irfft(P * ramp, n=n, dim=-1)[..., :W]
    return filt


def _radon_motion(img: torch.Tensor, angles: torch.Tensor, poses) -> torch.Tensor:
    """Motion-aware forward projection. img [B,H,W]; poses: (A,3) rot(rad),tx,ty per view.
    View a = sum over rows of the object rotated by (theta_a + phi_a) and translated -> [B,W]."""
    rows = []
    for a in range(angles.shape[0]):
        th = float(angles[a]); phi, tx, ty = (float(v) for v in poses[a])
        r = _affine(img, th + phi, tx, ty)
        rows.append(r.sum(dim=1))            # integrate along H
    return torch.stack(rows, dim=1)          # [B, A, W]


def _fbp(sino: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Filtered back-projection of [B,A,W] over parallel-beam ``angles`` -> [B,H,W] (H=W)."""
    B, A, W = sino.shape
    filt = _ramp_filter(sino)
    recon = sino.new_zeros(B, W, W)
    for a in range(A):
        th = float(angles[a])
        smear = filt[:, a, :][:, None, :].expand(B, W, W)  # broadcast along the summed axis
        recon = recon + _affine(smear, -th, 0.0, 0.0)
    return recon * (math.pi / (2.0 * A))


# ---------------------------------------------------------------------------
def _sample_trajectory(cfg: CTMotionConfig, rng=np.random):
    """Per-view rigid pose (rot[rad], tx, ty) over n_angles, gated by motion onset."""
    A = cfg.n_angles
    t = np.linspace(0.0, 1.0, A)
    active = np.clip((t - cfg.motion_onset_frac) / max(1e-6, 1.0 - cfg.motion_onset_frac), 0.0, 1.0)

    def smooth(amp):
        sig = np.zeros(A)
        for k in range(1, cfg.n_traj_components + 1):
            sig += rng.normal(0, 1) / k * np.sin(2 * np.pi * k * t + rng.uniform(0, 2 * np.pi))
        sig -= sig[0]
        sd = sig.std()
        return (sig / sd * amp if sd > 1e-8 else sig)

    def events(amp):
        out = np.zeros(A)
        for _ in range(cfg.n_events):
            out += rng.normal(0, amp) * (t >= rng.uniform(0.1, 0.95))
        return out

    rot = (smooth(math.radians(cfg.rotation_std_deg)) + events(math.radians(cfg.event_rotation_std_deg))) * active
    tx = (smooth(cfg.translation_frac_std) + events(cfg.event_translation_frac_std)) * active
    ty = (smooth(cfg.translation_frac_std) + events(cfg.event_translation_frac_std)) * active
    return np.stack([rot, tx, ty], axis=1)  # (A,3)


@torch.no_grad()
def apply_ct_motion(vol: torch.Tensor, cfg: CTMotionConfig = CTMotionConfig(), rng=np.random) -> torch.Tensor:
    """Corrupt a single [D,H,W] CT volume with sinogram-domain motion. Returns [D,H,W] in [0,1].
    Only the motion *residual* (FBP(motion)-FBP(clean)) is added to the true clean volume."""
    if vol.ndim != 3:
        raise ValueError(f"expected [D,H,W], got {tuple(vol.shape)}")
    D, H, W = vol.shape
    if H != W:
        # Radon/FBP needs a square grid. Pretraining volumes are 256^3 so this never fired there,
        # but downstream eval resamples to each dataset's native median spacing, which is rarely
        # square. Pad to a square FOV, simulate, crop back — the motion residual inside the
        # original extent is unaffected. Edge replication rather than zeros, so the pad does not
        # introduce a hard air/tissue step that would radiate streaks of its own.
        # Mirrors the same fix in metal_artifact_v2.apply_metal_artifact_v2.
        side = max(H, W)
        ph, pw = side - H, side - W
        pad_vol = torch.nn.functional.pad(vol[:, None], (0, pw, 0, ph), mode="replicate")[:, 0]
        return apply_ct_motion(pad_vol, cfg, rng)[:, :H, :W]
    angles = torch.linspace(0.0, math.pi, cfg.n_angles, device=vol.device)
    poses = _sample_trajectory(cfg, rng)
    static = np.zeros((cfg.n_angles, 3))
    img = vol.float()                                   # [D,H,W] as B=D slices
    clean_recon = _fbp(_radon_motion(img, angles, static), angles)
    motion_recon = _fbp(_radon_motion(img, angles, poses), angles)
    residual = motion_recon - clean_recon               # FBP round-trip error cancels
    return (img + residual).clamp_(0.0, 1.0)


@torch.no_grad()
def build_ct_motion_observation_batch(dense_vol: torch.Tensor, cfg: CTMotionConfig = CTMotionConfig(),
                                      preserve_center_pct: float = 0.07, freq_dim: int = 2):
    """Batch [B,1,D,H,W] -> (observed, central_cube_mask, guidance_spectrum), matching the MRI
    motion builder contract so ``motion_lowfreq_conditioning`` is reused unchanged."""
    observed = torch.empty_like(dense_vol)
    for b in range(dense_vol.shape[0]):
        observed[b, 0] = apply_ct_motion(dense_vol[b, 0], cfg)
    vol_shape = tuple(int(v) for v in dense_vol.shape[2:])
    phase_dims = tuple(d for d in range(3) if d != freq_dim)
    phase_shape = (vol_shape[phase_dims[0]], vol_shape[phase_dims[1]])
    center = torch.from_numpy(get_center_square_mask(phase_shape, pct=float(preserve_center_pct))).to(dense_vol.device, dense_vol.dtype)
    reliable = build_kspace_line_mask_from_tensor(center, vol_shape, freq_dim).to(dense_vol.device, dense_vol.dtype)
    spectrum_guidance_mask = reliable.view(1, 1, *vol_shape).expand(dense_vol.shape[0], 1, *vol_shape).contiguous()
    guidance_spectrum = fft3_centered(observed).to(torch.complex64)
    return observed, spectrum_guidance_mask, guidance_spectrum


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = torch.rand(8, 96, 96, device=dev)  # tiny smoke
    out = apply_ct_motion(v, CTMotionConfig(n_angles=64))
    print("apply_ct_motion:", tuple(out.shape), "range", float(out.min()), float(out.max()),
          "MAD(obs,clean)=", float((out - v).abs().mean()))
