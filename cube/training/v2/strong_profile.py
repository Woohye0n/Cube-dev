"""Strong CT synthesis profile (2026-10-21): one place that both the degradation-cache builder and
training install, so a cache miss during training is synthesised at the strength the cache holds.

    low dose   dose fraction LOG-uniform in [0.01, 0.25]   (base: uniform [0.05, 0.25])
    CT motion  CTMotionConfig() defaults: rotation std 3 deg, translation 2% FOV, one 4 deg / 3% event,
               onset 0.3                                  (base: the v2.jepa soft patch, 1.2 deg / 0.8% / none)
    metal      METAL_VARIANT=clinical_strong (cube/training/v2/metal.py), read per call from the env

Install AFTER cube.training.v2.jepa has been imported (it installs the soft CT-motion patch at
import time; this replaces it). Opt-in: training calls it only with CUBE_STRONG_SYNTH=1
(run_jepa_v4.sh STRONG_SYNTH=1), the builder only with --profile strong.
"""
from __future__ import annotations

import math
import os

import torch

LOW_DOSE_RANGE: tuple[float, float] = (0.01, 0.25)
_INSTALLED = False
_DESC = ""


def install_strong_synthesis(*, set_metal_variant: bool = True, verbose: bool = True) -> str:
    """Patch the low-dose sampler and the CT-motion builder; returns a one-line description."""
    global _INSTALLED, _DESC
    if _INSTALLED:   # idempotent: a second call must not wrap the patches again
        return _DESC
    import cube.data.low_dose_v2 as ld2
    import cube.data.reconstruction_tasks as rt
    from cube.data.ct_motion_artifact import CTMotionConfig, build_ct_motion_observation_batch as ct_raw

    def log_uniform_dose(batch_size, dose_fraction_range=None, device=None, dtype=torch.float32):
        lo, hi = math.log(LOW_DOSE_RANGE[0]), math.log(LOW_DOSE_RANGE[1])
        return torch.empty((int(batch_size),), device=device, dtype=dtype).uniform_(lo, hi).exp_()

    ld2.sample_low_dose_factors = log_uniform_dose
    ct_cfg = CTMotionConfig()

    def ct_default(dense_vol, cfg=None, preserve_center_pct=0.07):
        return ct_raw(dense_vol, cfg=ct_cfg, preserve_center_pct=preserve_center_pct)

    rt.build_ct_motion_observation_batch = ct_default
    if set_metal_variant:
        cur = os.environ.get("METAL_VARIANT", "clinical")
        pinned = os.environ.get("CUBE_METAL_VARIANT_PINNED") == "1"   # run_jepa_v4.sh: set explicitly
        if cur == "clinical" and not pinned:   # the default -> the strong variant
            os.environ["METAL_VARIANT"] = "clinical_strong"
        elif cur != "clinical_strong" and verbose:
            print(f"[strong-synth] keeping the explicit METAL_VARIANT={cur!r}", flush=True)
    _INSTALLED = True
    desc = (f"low dose log-uniform {LOW_DOSE_RANGE}, CT motion {ct_cfg}, "
            f"metal METAL_VARIANT={os.environ.get('METAL_VARIANT')}")
    _DESC = desc
    if verbose:
        print(f"[strong-synth] {desc}", flush=True)
    return desc


def installed() -> bool:
    return _INSTALLED


__all__ = ["LOW_DOSE_RANGE", "install_strong_synthesis", "installed"]


# ---------------------------------------------------------------------------------------------
# Strong MRI synthesis (2026-10-21, user: "mri에는 추가제안2만 반영, motion 적용, 촬영범위는 적용x,
# bias 적용, b0 & gibbs 적용"). Live tasks (no cache). Opt-in: CUBE_STRONG_MR=1 (run_jepa_v4.sh
# STRONG_MR=1). Each wrapper draws per ITEM, so one batch mixes severities.
#
#   motion   per item: directional_soft 40% (the base) / rough 30% / discrete shots 30% -- the v2
#            builder with NO smooth trajectory and 2-5 step events (event translation std 5-10 vox,
#            rotation std 1.5-3 deg): piecewise-constant poses, the family TorchIO RandomMotion and
#            Cornucopia IntraScanMotion belong to. (First version used the v1 segmented NUFFT, whose
#            CPU float64 pose arrays cost ~3 s / volume; the v2 path keeps the GPU pose broadcast.)
#   B1       transmit 0.4-1.6 (base 0.7-1.3) x receive 0.7-1.3 (base 0.85-1.15); field coarseness drawn
#            per item: transmit divisor 16 / 32 / 48 (base 16), receive 32 / 48 (base 32)
#   B0       structural scans get 30-100% of the field (base 15%); EPI / DWI unchanged
#   Gibbs    retained 0.35-0.84 of the acquired matrix (base 0.55-0.75), axes (1,) / (2,) / (1, 2):
#            a third of the draws truncate both in-plane phase axes
#   slice    MR thick slices: half of them get a 1-voxel gap between slices (spacing = k + 1);
#            CT unchanged
# ---------------------------------------------------------------------------------------------
MR_MOTION_MIX: tuple[tuple[str, float], ...] = (("directional_soft", 0.4), ("rough", 0.3), ("shots", 0.3))
SHOTS_EVENTS: tuple[int, int] = (2, 5)
SHOTS_EVENT_TRANSLATION_STD: tuple[float, float] = (5.0, 10.0)
SHOTS_EVENT_ROTATION_STD_DEG: tuple[float, float] = (1.5, 3.0)
B1_TRANSMIT_RANGE: tuple[float, float] = (0.4, 1.6)
B1_RECEIVE_RANGE: tuple[float, float] = (0.7, 1.3)
B1_TRANSMIT_DIVISORS: tuple[int, ...] = (16, 32, 48)
B1_RECEIVE_DIVISORS: tuple[int, ...] = (32, 48)
B0_STRUCTURAL_SCALE_RANGE: tuple[float, float] = (0.30, 1.00)
GIBBS_RETAINED_RANGE: tuple[float, float] = (0.35, 0.84)
GIBBS_AXES: tuple[tuple[int, ...], ...] = ((1,), (2,), (1, 2))
MR_SLICE_GAP_PROB: float = 0.5
MR_SLICE_GAP_VOX: int = 1
_MR_INSTALLED = False
_MR_DESC = ""
STATS: dict = {"motion": {}, "slice_gap": [0, 0]}   # counters, for tests / logging


def _cat(outs):
    return tuple(torch.cat([o[j] for o in outs], dim=0) for j in range(len(outs[0])))


def install_strong_mr(*, verbose: bool = True) -> str:
    """Wrap the live MRI builders in cube.data.reconstruction_tasks (after v2.jepa's patches)."""
    global _MR_INSTALLED, _MR_DESC
    if _MR_INSTALLED:   # idempotent: never wrap the wrappers
        return _MR_DESC
    from dataclasses import replace
    import random
    import numpy as np
    import cube.data.reconstruction_tasks as rt
    import cube.training.v2.motion as mot
    from cube.data.motion_artifact_v2 import MotionV2Config, build_motion_artifact_observation_batch_v2 as v2_motion
    from cube.data.b0_inhomogeneity_v2 import B0AnatomyConfig
    from cube.data.b1_inhomogeneity_v2 import B1FlipAngleConfig
    from cube.data.slice_thickness_v2 import build_profiled_slice_observation_batch, sample_profiled_slice_pattern

    names = [n for n, _ in MR_MOTION_MIX]
    probs = np.array([w for _, w in MR_MOTION_MIX], dtype=np.float64)
    probs = probs / probs.sum()

    def shots_cfg() -> MotionV2Config:
        return MotionV2Config(translation_std=0.0, rotation_std_deg=0.0,
                              n_events=int(np.random.randint(SHOTS_EVENTS[0], SHOTS_EVENTS[1] + 1)),
                              event_translation_std=float(np.random.uniform(*SHOTS_EVENT_TRANSLATION_STD)),
                              event_rotation_std_deg=float(np.random.uniform(*SHOTS_EVENT_ROTATION_STD_DEG)),
                              motion_onset_frac=float(np.random.uniform(0.0, 0.3)),
                              ordering=str(np.random.choice(["linear", "centric"])))

    def motion_mix(dense_vol, *args, **kwargs):
        if mot._CFG_OVERRIDE is not None:   # a pinned severity (set_motion_v2_cfg) wins, as in motion.py
            return v2_motion(dense_vol, mot._CFG_OVERRIDE)
        outs = []
        for i in range(int(dense_vol.shape[0])):
            name = names[int(np.random.choice(len(names), p=probs))]
            STATS["motion"][name] = STATS["motion"].get(name, 0) + 1
            cfg = shots_cfg() if name == "shots" else mot._sample_cfg(name)
            outs.append(v2_motion(dense_vol[i:i + 1], cfg))
        return _cat(outs)

    orig_b0 = rt.build_b0_inhomogeneity_observation_batch_v2

    def b0_strong(dense_vol, shift_range, phase_encoding_dims, *, sequence_types=None, cfg=None, **kw):
        seqs = list(sequence_types or ("structural",) * int(dense_vol.shape[0]))
        base = cfg if cfg is not None else B0AnatomyConfig()
        outs = []
        for i in range(int(dense_vol.shape[0])):
            c = replace(base, structural_shift_scale=float(np.random.uniform(*B0_STRUCTURAL_SCALE_RANGE)))
            outs.append(orig_b0(dense_vol[i:i + 1], shift_range, phase_encoding_dims,
                                sequence_types=[seqs[i]], cfg=c, **kw))
        return _cat(outs)

    orig_b1 = rt.build_b1_inhomogeneity_observation_batch_v2

    def b1_strong(dense_vol, bias_range=None, *, sequence_types=None, cfg=None, **kw):
        seqs = list(sequence_types or ("spgr_t1w",) * int(dense_vol.shape[0]))
        base = cfg if cfg is not None else B1FlipAngleConfig()
        outs = []
        for i in range(int(dense_vol.shape[0])):
            c = replace(base, receive_bias_range=B1_RECEIVE_RANGE,
                        field_coarse_divisor=int(random.choice(B1_TRANSMIT_DIVISORS)),
                        receive_field_coarse_divisor=int(random.choice(B1_RECEIVE_DIVISORS)))
            outs.append(orig_b1(dense_vol[i:i + 1], B1_TRANSMIT_RANGE, sequence_types=[seqs[i]], cfg=c, **kw))
        return _cat(outs)

    orig_gibbs = rt.build_gibbs_ringing_observation_batch

    def gibbs_strong(dense_vol, retained_fraction_range=None, acquisition_axes=None, **kw):
        return orig_gibbs(dense_vol, GIBBS_RETAINED_RANGE, GIBBS_AXES, **kw)

    def slice_strong(dense_vol, *, thickness_levels, modalities, thickness_weights=None,
                     gap_vox_range=(0.0, 0.0), densify=True, densify_mode="nearest",
                     ct_plateau_fraction=0.60, mr_truncate_sigma=3.0):
        thicknesses, spacings, offsets = sample_profiled_slice_pattern(
            dense_vol.shape[0], thickness_levels, dense_vol.device,
            thickness_weights=thickness_weights, gap_vox_range=gap_vox_range)
        for i, m in enumerate(modalities):
            if str(m).lower().startswith("mr") and np.random.random() < MR_SLICE_GAP_PROB:
                spacings[i] = spacings[i] + MR_SLICE_GAP_VOX
                offsets[i] = int(np.random.randint(0, int(spacings[i].item())))
                STATS["slice_gap"][0] += 1
            STATS["slice_gap"][1] += 1
        observed, mask = build_profiled_slice_observation_batch(
            dense_vol, thicknesses, spacings, offsets, modalities=modalities, densify=densify,
            densify_mode=densify_mode, ct_plateau_fraction=ct_plateau_fraction,
            mr_truncate_sigma=mr_truncate_sigma)
        return observed, mask, thicknesses, spacings, offsets

    rt.build_motion_artifact_observation_batch = motion_mix
    rt.build_b0_inhomogeneity_observation_batch_v2 = b0_strong
    rt.build_b1_inhomogeneity_observation_batch_v2 = b1_strong
    rt.build_gibbs_ringing_observation_batch = gibbs_strong
    rt.build_random_profiled_slice_observation = slice_strong
    _MR_INSTALLED = True
    desc = (f"motion mix {MR_MOTION_MIX} (shots: {SHOTS_EVENTS[0]}-{SHOTS_EVENTS[1]} steps, event translation "
            f"{SHOTS_EVENT_TRANSLATION_STD} vox, rotation {SHOTS_EVENT_ROTATION_STD_DEG} deg, no smooth drift), "
            f"B1 transmit {B1_TRANSMIT_RANGE} "
            f"x receive {B1_RECEIVE_RANGE}, B0 structural {B0_STRUCTURAL_SCALE_RANGE}, Gibbs {GIBBS_RETAINED_RANGE} "
            f"axes {GIBBS_AXES}, MR slice gap +{MR_SLICE_GAP_VOX} vox p={MR_SLICE_GAP_PROB}")
    _MR_DESC = desc
    if verbose:
        print(f"[strong-mr] {desc}", flush=True)
    return desc


__all__ += ["install_strong_mr", "STATS"]
