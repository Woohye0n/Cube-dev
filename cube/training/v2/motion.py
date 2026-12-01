"""v2 motion synthesis patch (coherent-trajectory, MR-ART-calibrated) for the JEPA trainer and the evals.

Importing this module swaps ``reconstruction_tasks.build_motion_artifact_observation_batch`` to the v2 builder
(variant from MOTION_VARIANT) and installs the step-checkpoint hook below. It used to also be the entry point of the
pixel-level flow-matching fine-tune; that trainer was deleted on 2026-10-26. v1 (``motion_artifact.py``) is untouched.
"""

from __future__ import annotations

import dataclasses
import os
import numpy as np
import torch

import cube.data.reconstruction_tasks as rt
from cube.data.motion_artifact_v2 import build_motion_artifact_observation_batch_v2, MotionV2Config

_VARIANT = os.environ.get("MOTION_VARIANT", "v2")


def _U(a, b):
    return float(np.random.uniform(a, b))


# --- 1) patch motion synthesis -> v2/variant (randomized config per chosen variant) ----------
def _sample_cfg(variant: str | None = None) -> MotionV2Config:
    # variant: draw from a NAMED variant instead of MOTION_VARIANT (the strong-MR motion mix,
    # cube/training/v2/strong_profile.py); None = MOTION_VARIANT as before.
    v = _VARIANT if variant is None else str(variant)
    if v == "v2":  # original calibrated band (baseline)
        return MotionV2Config(translation_std=_U(6, 12), rotation_std_deg=_U(1.0, 2.5),
                              n_traj_components=int(np.random.randint(3, 9)), motion_onset_frac=_U(0.10, 0.40),
                              n_events=int(np.random.randint(0, 3)), event_translation_std=_U(1.5, 3.5),
                              event_rotation_std_deg=_U(0.6, 1.4),
                              ordering=str(np.random.choice(["centric", "centric", "linear"])))
    if v == "strong":  # much larger amplitude + dense onset (strength hypothesis)
        return MotionV2Config(translation_std=_U(14, 26), rotation_std_deg=_U(2.5, 5.0),
                              n_traj_components=int(np.random.randint(5, 10)), motion_onset_frac=_U(0.0, 0.15),
                              n_events=int(np.random.randint(2, 5)), event_translation_std=_U(4, 8),
                              event_rotation_std_deg=_U(1.5, 3.0),
                              ordering=str(np.random.choice(["centric", "linear", "random"])))
    if v == "rough":  # jerky high-frequency trajectory + many events (signature hypothesis)
        return MotionV2Config(translation_std=_U(8, 16), rotation_std_deg=_U(1.5, 3.0),
                              n_traj_components=int(np.random.randint(10, 20)), motion_onset_frac=_U(0.0, 0.2),
                              n_events=int(np.random.randint(3, 6)), event_translation_std=_U(3, 7),
                              event_rotation_std_deg=_U(1.0, 2.5),
                              ordering=str(np.random.choice(["random", "linear"])))
    if v == "mild_dense":  # mild but motion throughout acquisition, matching real spectral mildness
        return MotionV2Config(translation_std=_U(4, 9), rotation_std_deg=_U(0.8, 1.8),
                              n_traj_components=int(np.random.randint(4, 10)), motion_onset_frac=_U(0.0, 0.1),
                              n_events=int(np.random.randint(0, 2)), event_translation_std=_U(1.0, 2.5),
                              event_rotation_std_deg=_U(0.5, 1.2),
                              ordering=str(np.random.choice(["linear", "centric"])))
    if v == "rough2":  # push the wave-1 winner: even jerkier + more events
        return MotionV2Config(translation_std=_U(10, 18), rotation_std_deg=_U(2.0, 4.0),
                              n_traj_components=int(np.random.randint(18, 32)), motion_onset_frac=_U(0.0, 0.12),
                              n_events=int(np.random.randint(5, 9)), event_translation_std=_U(4, 8),
                              event_rotation_std_deg=_U(1.5, 3.0),
                              ordering=str(np.random.choice(["random", "linear"])))
    if v == "rough_strong":  # rough jerkiness + large amplitude
        return MotionV2Config(translation_std=_U(16, 28), rotation_std_deg=_U(3.0, 5.5),
                              n_traj_components=int(np.random.randint(12, 24)), motion_onset_frac=_U(0.0, 0.1),
                              n_events=int(np.random.randint(4, 8)), event_translation_std=_U(6, 11),
                              event_rotation_std_deg=_U(2.0, 4.0),
                              ordering=str(np.random.choice(["random", "linear"])))
    if v == "rough_dense":  # rough + motion throughout the whole acquisition (no still period)
        return MotionV2Config(translation_std=_U(8, 16), rotation_std_deg=_U(1.5, 3.5),
                              n_traj_components=int(np.random.randint(12, 24)), motion_onset_frac=0.0,
                              n_events=int(np.random.randint(3, 7)), event_translation_std=_U(3, 7),
                              event_rotation_std_deg=_U(1.2, 2.8),
                              ordering=str(np.random.choice(["random", "linear", "centric"])))
    if v == "directional":  # rough base + anisotropic ghosting (one phase axis dominant, ~real PE ghosting)
        ax = [0.3, 0.3, 0.3]; ax[np.random.randint(3)] = float(np.random.uniform(1.5, 2.5))
        return MotionV2Config(translation_std=_U(8, 16), rotation_std_deg=_U(1.5, 3.0),
                              n_traj_components=int(np.random.randint(10, 20)), motion_onset_frac=_U(0.0, 0.2),
                              n_events=int(np.random.randint(3, 6)), event_translation_std=_U(3, 7),
                              event_rotation_std_deg=_U(1.0, 2.5),
                              ordering=str(np.random.choice(["random", "linear"])),
                              axis_amp_scale=tuple(ax))
    if v == "directional_soft":  # milder amplitude/jerkiness, keeps anisotropic PE ghosting (raise restorable SSIM)
        ax = [0.4, 0.4, 0.4]; ax[np.random.randint(3)] = float(np.random.uniform(1.3, 1.9))
        return MotionV2Config(translation_std=_U(3, 8), rotation_std_deg=_U(0.6, 1.6),
                              n_traj_components=int(np.random.randint(4, 10)), motion_onset_frac=_U(0.15, 0.45),
                              n_events=int(np.random.randint(0, 3)), event_translation_std=_U(1.0, 3.0),
                              event_rotation_std_deg=_U(0.5, 1.2),
                              ordering=str(np.random.choice(["centric", "linear"])),
                              axis_amp_scale=tuple(ax))
    if v == "mrart_calibrated":
        # Draws that span the REAL MR-ART mid-band range (0.006-0.074), not just its bottom fifth.
        # directional_soft -- what training ran until now -- pins motion_onset_frac to 0.15-0.45,
        # and onset is the dominant lever, so every draw kept the centre of k-space clean and the
        # model never saw a scan a radiologist would call badly moved. This keeps the anisotropic
        # phase-encode ghosting that made directional_soft useful and lets the onset reach 0.
        ax = [0.4, 0.4, 0.4]; ax[np.random.randint(3)] = float(_U(1.3, 1.9))
        # ordering and preserve_center_pct have to be drawn TOGETHER. Under centric ordering the
        # k-space centre is sampled at t~0, where the trajectory is zero by construction, so
        # preserve_center_pct does nothing and 0.07 is fine. Under linear ordering the centre is
        # sampled mid-scan and preserve_center_pct becomes the dominant term: leaving it at 0.07
        # gives a mid-band loss of 0.58, which is 4.5x the worst registered MR-ART scan (0.128).
        # Drawing them independently -- which this variant did at first, and directional_soft still
        # does -- therefore put half of every training batch far outside anything a scanner
        # produces. Paired, the linear branch spans 0.076-0.165, i.e. the real hm2 range and a
        # little past it.
        linear = bool(np.random.rand() < 0.5)
        preserve = float(_U(0.22, 0.32)) if linear else 0.07
        return MotionV2Config(translation_std=_U(6, 15), rotation_std_deg=_U(1.2, 3.2),
                              n_traj_components=int(np.random.randint(4, 20)),
                              motion_onset_frac=_U(0.0, 0.30),
                              n_events=int(np.random.randint(0, 7)),
                              event_translation_std=_U(1.5, 6.0),
                              event_rotation_std_deg=_U(0.6, 2.5),
                              ordering="linear" if linear else "centric",
                              preserve_center_pct=preserve,
                              axis_amp_scale=tuple(ax))
    if v == "rough_directional":  # combine wave-1 winner (rough) with anisotropic PE ghosting
        ax = [0.4, 0.4, 0.4]; ax[np.random.randint(3)] = float(np.random.uniform(1.6, 2.2))
        return MotionV2Config(translation_std=_U(8, 16), rotation_std_deg=_U(1.5, 3.0),
                              n_traj_components=int(np.random.randint(10, 20)), motion_onset_frac=_U(0.05, 0.2),
                              n_events=int(np.random.randint(3, 6)), event_translation_std=_U(3, 7),
                              event_rotation_std_deg=_U(1.0, 2.5),
                              ordering=str(np.random.choice(["random", "linear"])),
                              axis_amp_scale=tuple(ax))
    if v == "directional_strong":  # push wave-3 winner: stronger anisotropy (dominant PE axis)
        ax = [0.2, 0.2, 0.2]; ax[np.random.randint(3)] = float(np.random.uniform(2.5, 3.8))
        return MotionV2Config(translation_std=_U(9, 18), rotation_std_deg=_U(1.5, 3.0),
                              n_traj_components=int(np.random.randint(10, 20)), motion_onset_frac=_U(0.0, 0.2),
                              n_events=int(np.random.randint(3, 6)), event_translation_std=_U(4, 8),
                              event_rotation_std_deg=_U(1.0, 2.5),
                              ordering=str(np.random.choice(["random", "linear"])),
                              axis_amp_scale=tuple(ax))
    if v == "directional_centric":  # directional + centric ordering
        ax = [0.3, 0.3, 0.3]; ax[np.random.randint(3)] = float(np.random.uniform(1.8, 2.8))
        return MotionV2Config(translation_std=_U(8, 16), rotation_std_deg=_U(1.5, 3.0),
                              n_traj_components=int(np.random.randint(8, 18)), motion_onset_frac=_U(0.05, 0.2),
                              n_events=int(np.random.randint(2, 5)), event_translation_std=_U(3, 7),
                              event_rotation_std_deg=_U(1.0, 2.5),
                              ordering="centric", axis_amp_scale=tuple(ax))
    if v == "wide":  # full-range curriculum: span mild..severe each sample
        return MotionV2Config(translation_std=_U(3, 24), rotation_std_deg=_U(0.6, 4.5),
                              n_traj_components=int(np.random.randint(3, 18)), motion_onset_frac=_U(0.0, 0.45),
                              n_events=int(np.random.randint(0, 5)), event_translation_std=_U(1, 8),
                              event_rotation_std_deg=_U(0.5, 3.0),
                              ordering=str(np.random.choice(["centric", "linear", "random"])))
    raise ValueError(f"unknown MOTION_VARIANT={v!r}")


# Pinned config, for callers that need a NAMED severity rather than a draw from the training
# distribution. Training wants the draw; a figure or a validation sweep wants "this is HM2, and the
# filename says HM2". Without this the v1-style motion_* kwargs a caller passes are discarded in
# silence — which is how samples/motion_mri ended up with corrupt_10pct/20pct/30pct filenames whose
# actual severities ran 0.0765 / 0.0757 / 0.0378 MAD, i.e. in no order at all.
_CFG_OVERRIDE: MotionV2Config | None = None


def set_motion_v2_cfg(cfg: MotionV2Config | None) -> None:
    """Pin the v2 motion config (None restores the per-call MOTION_VARIANT draw)."""
    global _CFG_OVERRIDE
    _CFG_OVERRIDE = cfg


_WARNED = False
# v1 knobs with no v2 equivalent. Silently dropping these is how samples/motion_mri came to carry
# corrupt_10pct / 20pct / 30pct filenames over three severities that were never requested.
_DEAD_V1_KWARGS = ("corruption_pct_range", "motion_corruption_pct_range", "n_seg_min", "n_seg_max",
                   "sampling_scheme")


def _v2_motion(dense_vol, *args, **kwargs):
    # v1 motion_* kwargs cannot be honoured: v2's severity lives in MotionV2Config, which has no
    # corruption-percentage or segment-count knob. Use set_motion_v2_cfg() to pin a severity, or
    # MOTION_VARIANT to choose the distribution it is drawn from.
    # Returns the same (observed, central_cube_mask, guidance_spectrum) contract as v1.
    global _WARNED
    if not _WARNED and _CFG_OVERRIDE is None:
        dead = [k for k in _DEAD_V1_KWARGS if k in kwargs]
        if dead:
            print(f"[motion-v2] ignoring v1 kwargs {dead} — v2 severity comes from "
                  f"MOTION_VARIANT={_VARIANT!r} or set_motion_v2_cfg(); a caller that needs a "
                  f"NAMED severity must use the latter", flush=True)
        _WARNED = True
    cfg = _CFG_OVERRIDE or _sample_cfg()
    if _CFG_OVERRIDE is None and _TRANSLATION_SCALE != 1.0:
        cfg = dataclasses.replace(cfg, translation_std=cfg.translation_std * _TRANSLATION_SCALE,
                                  event_translation_std=cfg.event_translation_std * _TRANSLATION_SCALE)
    return build_motion_artifact_observation_batch_v2(dense_vol, cfg)


# 2026-10-23: the drawn translations are in VOXELS of whatever grid the volume is on. A run on a coarser
# physical grid (jepa_train --reformat-spacing-mm: 2 mm vs the loader's ~0.9 mm MRI grid) keeps the
# millimetres of the training distribution with CUBE_MR_VOXEL_SCALE = old voxel / new voxel (0.45).
# Rotation is in degrees and does not scale. Unset / 1 = every run so far.
_TRANSLATION_SCALE = float(os.environ.get("CUBE_MR_VOXEL_SCALE", "1") or 1.0)
if _TRANSLATION_SCALE != 1.0:
    print(f"[motion-v2] translations x{_TRANSLATION_SCALE:g} (CUBE_MR_VOXEL_SCALE)", flush=True)


rt.build_motion_artifact_observation_batch = _v2_motion
print("[motion-v2] patched reconstruction_tasks.build_motion_artifact_observation_batch -> v2", flush=True)


# --- 2) persist EVERY step-based checkpoint (the trainer otherwise overwrites latest.pt) -------
# Each time latest.pt is written (every --save-every-steps), also copy it to step{global_step}.pt
# so the periodic checkpoints are kept individually.
_orig_save = torch.save


def _save(obj, f, *a, **k):
    fs = str(f) if isinstance(f, (str, os.PathLike)) else ""
    if not fs.endswith("latest.pt"):
        return _orig_save(obj, f, *a, **k)
    # 2026-10-21: write latest.pt (the --resume target) and its step copy atomically -- a kill mid-write
    # used to leave a truncated file that run_with_restarts.sh would then try to resume from.
    _orig_save(obj, fs + ".tmp", *a, **k)
    os.replace(fs + ".tmp", fs)
    try:
        if isinstance(obj, dict) and "global_step" in obj:
            gs = int(obj["global_step"])
            tagged = fs[: -len("latest.pt")] + f"step{gs}.pt"
            _orig_save(obj, tagged + ".tmp", *a, **k)
            os.replace(tagged + ".tmp", tagged)
            print(f"[motion-v2] kept checkpoint -> {tagged}", flush=True)
    except Exception as e:  # never let the snapshot break training
        print(f"[motion-v2] snapshot warning: {e}", flush=True)


# Installed once: metal.py and motion.py both carry this hook, and when both were imported (jepa_clinical)
# the second wrapped the first, so every stepN.pt was written twice (four times at a val step).
_save._cube_keep_steps = True


# Training-only: also snapshot every step checkpoint. Eval imports this module purely for the
# degradation patch, so it sets CUBE_STEP_CKPT_HOOK=0 to keep torch.save untouched.
if os.environ.get("CUBE_STEP_CKPT_HOOK", "1") != "0" and not getattr(torch.save, "_cube_keep_steps", False):
    torch.save = _save
