"""Metal-only finetune entry point that swaps the metal-artifact synthesis for the
physics-based sinogram-domain v2 (beam hardening + photon starvation).

Mirrors train_motion_v2.py:
  1. monkeypatch reconstruction_tasks.build_metal_artifact_observation_batch -> v2
  2. keep every step-based checkpoint (latest.pt -> step{N}.pt)

Run via run_metal_ft_singlenode.sh (CT-only data, --task-sampling-weights metal=1).
"""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import torch

import cube.data.reconstruction_tasks as rt
from cube.data.metal_artifact_v2 import build_metal_artifact_observation_batch_v2, MetalV2Config

# Read at CALL time, not at import. As a module-level constant this silently froze to the
# default whenever `cube.training.v2.metal` happened to be imported before the synthesis
# profile was selected -- and the banner still printed the variant the profile had asked for, so
# the run looked right while sampling a different physics. It cost a measurement in the v4 reality
# check (reported 6-8x streak saturation where the real figure was 20-76x) and there is nothing
# stopping a training entrypoint from having the same import order.
_DEFAULT_VARIANT = "clinical"


def _variant() -> str:
    return os.environ.get("METAL_VARIANT", _DEFAULT_VARIANT)
_U = np.random.uniform
_LU = lambda a, b: float(np.exp(_U(np.log(a), np.log(b))))  # log-uniform


def _sample_cfg() -> MetalV2Config:
    """Return a (possibly per-call randomized) MetalV2Config for the variant."""
    v = _variant().lower()
    if v == "clinical":
        # v4 DEFAULT. One physically calibrated amplitude, used by training and by the review
        # sheets alike.
        #
        # What it replaces: `combo`, which amplified the reconstruction residual by a factor drawn
        # from U(3, 6) to raise artifact coverage for the restoration objective. Measured on
        # random CT volumes, that saturated 20-76x the implant volume (median 34x) -- against ~4x
        # here. The v3 radiology review rejected the appearance at 19x ("중심 음영이 실제와는
        # 다르게 어두워 보입니다": the implant vanishing inside a white halo), so training was
        # running on artifacts more unrealistic than the ones the reviewer refused.
        #
        # Real streaks swing tissue by a few hundred HU and do not clip the display window; only
        # the metal itself does. Amplification is a training convenience, not physics, and with no
        # checkpoint-comparability constraint left there is no reason to keep the two paths apart.
        return MetalV2Config(
            residual_gain=1.0,
            photon_count=_LU(3.0e5, 9.0e5),   # clinical tube-current range -> photon starvation
            beam_hardening=float(_U(0.8, 1.3)),
            mu_metal=float(_U(0.16, 0.26)),   # titanium .. cobalt-chrome
            metal_brightness=1.0,             # metal saturates the CT scale
            n_objects_range=(1, 1),           # device count comes from the implant spec
        )
    if v == "clinical_strong":
        # 2026-10-21 strong training severity (opt-in; the base cache and every run so far use
        # "clinical"): the same physics, plus 1-3 devices per volume (distinct named devices where the
        # anatomy record allows, 1-3 abstract shapes elsewhere), the lead-type catheter drawn 2.5x as
        # often, rods 2x among the abstract shapes, and the streak residual scaled by U(1.0, 1.5).
        return MetalV2Config(
            residual_gain=float(_U(1.0, 1.5)),
            photon_count=_LU(3.0e5, 9.0e5),
            beam_hardening=float(_U(0.8, 1.3)),
            mu_metal=float(_U(0.16, 0.26)),
            metal_brightness=1.0,
            n_objects_range=(1, 3),
            n_devices_range=(1, 3),
            implant_weights=(1.0, 1.0, 1.0, 1.0, 2.5),      # AUTO_DEVICES order: clip, screw, stem, valve, catheter
            geometry_weights=(1.0, 2.0, 1.0, 1.0, 1.0),     # sphere, rod, disk, screw, blob
        )
    if v == "v2":                                    # calibrated config A (fixed)
        return MetalV2Config()
    if v == "strong":                                # severe artifacts
        return MetalV2Config(photon_count=4.0e5, beam_hardening=1.1, mu_metal=0.22)
    if v == "mild":                                  # gentle artifacts
        return MetalV2Config(photon_count=2.0e6, beam_hardening=0.6, mu_metal=0.15)
    if v == "varied":                                # wide per-sample physics (robustness)
        return MetalV2Config(
            n_angles=int(np.random.choice([180, 360])),
            photon_count=_LU(3.0e5, 2.0e6), beam_hardening=float(_U(0.5, 1.3)),
            mu_metal=float(_U(0.12, 0.26)), residual_gain=float(_U(0.85, 1.15)))
    if v == "multi":                                 # 1-3 implants (inter-metal dark bands) + varied
        return MetalV2Config(
            n_objects_range=(1, 3),
            n_angles=int(np.random.choice([180, 360])),
            photon_count=_LU(3.0e5, 2.0e6), beam_hardening=float(_U(0.6, 1.3)),
            mu_metal=float(_U(0.12, 0.26)))
    if v == "bh_heavy":                              # emphasize beam-hardening dark bands
        return MetalV2Config(
            n_objects_range=(2, 3), beam_hardening=float(_U(1.0, 1.6)),
            photon_count=_LU(5.0e5, 1.5e6), mu_metal=float(_U(0.16, 0.26)))
    if v == "gain":                                  # amplify artifact residual (stronger training signal)
        return MetalV2Config(
            n_objects_range=(1, 3),
            residual_gain=float(_U(2.0, 3.5)), photon_count=_LU(3.0e5, 1.0e6),
            beam_hardening=float(_U(0.8, 1.3)), mu_metal=float(_U(0.16, 0.26)))
    if v == "gain_hi":                               # push amplification harder
        return MetalV2Config(
            n_objects_range=(1, 3),
            residual_gain=float(_U(4.0, 6.0)), photon_count=_LU(3.0e5, 9.0e5),
            beam_hardening=float(_U(0.9, 1.4)), mu_metal=float(_U(0.18, 0.28)))
    if v == "gain_xl":                               # maximal amplification + severe physics
        return MetalV2Config(
            n_objects_range=(1, 4),
            residual_gain=float(_U(6.0, 9.0)), photon_count=_LU(2.0e5, 6.0e5),
            beam_hardening=float(_U(1.0, 1.6)), mu_metal=float(_U(0.20, 0.30)))
    if v == "gain_xxl":                              # push amplification ceiling
        return MetalV2Config(
            n_objects_range=(1, 4),
            residual_gain=float(_U(10.0, 16.0)), photon_count=_LU(2.0e5, 6.0e5),
            beam_hardening=float(_U(1.0, 1.6)), mu_metal=float(_U(0.20, 0.30)))
    if v == "gain_xxxl":                             # extreme amplification (find where it breaks)
        return MetalV2Config(
            n_objects_range=(1, 4),
            residual_gain=float(_U(18.0, 28.0)), photon_count=_LU(1.5e5, 5.0e5),
            beam_hardening=float(_U(1.1, 1.7)), mu_metal=float(_U(0.22, 0.32)))
    if v == "realstrong":     # amplitude sweet-spot + multi-object + multi-material realism
        return MetalV2Config(
            n_objects_range=(1, 4), material_mu_range=(0.10, 0.30),
            residual_gain=float(_U(6.0, 10.0)), photon_count=_LU(2.5e5, 8.0e5),
            beam_hardening=float(_U(0.9, 1.5)))
    if v == "realxl":         # higher amplitude + multi-object + multi-material realism
        return MetalV2Config(
            n_objects_range=(1, 4), material_mu_range=(0.10, 0.32),
            residual_gain=float(_U(10.0, 16.0)), photon_count=_LU(2.0e5, 6.0e5),
            beam_hardening=float(_U(1.0, 1.6)))
    if v == "realsmall":      # AAPM-faithful: realistic amplitude + AAPM-like multi-object/material
        return MetalV2Config(
            n_objects_range=(1, 4), material_mu_range=(0.10, 0.30),
            residual_gain=1.0, photon_count=_LU(4.0e5, 1.2e6),
            beam_hardening=float(_U(0.7, 1.2)), mu_metal=float(_U(0.14, 0.26)))
    if v == "dense":          # PURE coverage: many realistic streaks, ~no amplification
        # isolates the coverage lever (does raising artifact voxel-fraction alone,
        # at realistic per-voxel amplitude, escape the identity collapse?)
        return MetalV2Config(
            n_objects_range=(5, 12), material_mu_range=(0.10, 0.30),
            residual_gain=float(_U(1.0, 2.0)), photon_count=_LU(3.0e5, 9.0e5),
            beam_hardening=float(_U(0.8, 1.4)), mu_metal=float(_U(0.16, 0.28)))
    if v == "combo":          # MY direction: moderate amplitude + HIGH coverage + multi-material
        # coverage (many small realistic streaks) raises the artifact loss-fraction
        # without amplitude-driven hallucination; mild gain adds just enough signal.
        return MetalV2Config(
            n_objects_range=(3, 8), material_mu_range=(0.10, 0.30),
            residual_gain=float(_U(3.0, 6.0)), photon_count=_LU(3.0e5, 9.0e5),
            beam_hardening=float(_U(0.8, 1.4)), mu_metal=float(_U(0.16, 0.28)))
    if v == "combo_hi":       # combo with HIGHER coverage (push the winning lever)
        return MetalV2Config(
            n_objects_range=(6, 14), material_mu_range=(0.10, 0.30),
            residual_gain=float(_U(3.0, 6.0)), photon_count=_LU(3.0e5, 9.0e5),
            beam_hardening=float(_U(0.8, 1.4)), mu_metal=float(_U(0.16, 0.28)))
    if v == "combo_lo_amp":   # coverage-dominant, lower amplitude (less hallucination)
        return MetalV2Config(
            n_objects_range=(8, 16), material_mu_range=(0.10, 0.30),
            residual_gain=float(_U(2.0, 3.5)), photon_count=_LU(3.0e5, 9.0e5),
            beam_hardening=float(_U(0.8, 1.4)), mu_metal=float(_U(0.16, 0.28)))
    if v == "gain_div":       # SCALE-DIVERSE amplitude (realistic-small .. moderate-large)
        # covers AAPM's small artifacts AND amplified ones -> scale-invariant restore,
        # less hallucination than fixed-extreme; safer for unified training.
        return MetalV2Config(
            n_objects_range=(1, 4), material_mu_range=(0.10, 0.30),
            residual_gain=_LU(1.0, 12.0), photon_count=_LU(2.5e5, 1.0e6),
            beam_hardening=float(_U(0.7, 1.4)))
    raise ValueError(f"unknown METAL_VARIANT={v!r}")


_CFG_OVERRIDE: MetalV2Config | None = None


def set_metal_v2_cfg(cfg: MetalV2Config | None) -> None:
    """Pin the v2 metal config (None restores the per-call METAL_VARIANT draw).

    Mirrors motion.set_motion_v2_cfg. Needed because METAL_VARIANT draws a fresh config on every
    call, so a caller that wants a controlled severity sweep -- the sample sheets, an ablation --
    has no other way to hold the physics fixed across samples.
    """
    global _CFG_OVERRIDE
    _CFG_OVERRIDE = cfg


def _v2_metal(dense_vol, metal_diameter_range=(5.0, 20.0), metal_intensity_range=(0.5, 1.0),
              position_jitter=10.0, **kwargs):
    # diameter/jitter must be folded INTO the config. build_metal_artifact_observation_batch_v2
    # reads metal_diameter_range only on the `cfg is None` branch, and this wrapper always supplies
    # a cfg, so before this replace() the caller's diameter and jitter were silently discarded:
    # sweeping diameter 8 -> 26 produced byte-identical output, differing only by seed. That made
    # the metal rows of the review sheet three random draws wearing severity labels, the same
    # defect the v1 motion labels had. metal_intensity_range has no v2 counterpart at all -- the
    # physical brightness knob is cfg.metal_brightness -- so it is mapped onto that.
    cfg = _CFG_OVERRIDE if _CFG_OVERRIDE is not None else _sample_cfg()
    # v4: metal_brightness is NOT sampled any more. The v3 review read the implant core as too
    # dark ("금속이라면 더 밝아야 합니다"), and the cause was here: brightness was drawn from
    # U(0.5, 1.0) and the reviewed sheet happened to get 0.712, against surrounding tissue at
    # 0.661 -- while the streaks around it clipped to 1.0 over 9-95x the implant volume, so the
    # metal read as a dark centre inside a white halo. Physically there is nothing to sample:
    # titanium is 3,000-8,000 HU and amalgam over 10,000, and normalize_volume_01 maps p99.5 to
    # 1.0, so metal always saturates. metal_intensity_range is kept in the signature (callers
    # still pass it) but no longer drives brightness.
    cfg = replace(cfg, diameter_range=tuple(metal_diameter_range), position_jitter=position_jitter,
                  metal_brightness=1.0)
    implant_types = kwargs.pop("implant_types", None)
    implant_size_scale = float(kwargs.pop("implant_size_scale", 1.0))
    anatomies = kwargs.pop("anatomies", None)   # v4.1: per-item anatomy records (ct_anatomy.py)
    if implant_types:
        cfg = replace(cfg, implant_types=tuple(implant_types),
                      implant_size_scale=implant_size_scale)
    return build_metal_artifact_observation_batch_v2(
        dense_vol,
        metal_diameter_range=metal_diameter_range,
        metal_intensity_range=metal_intensity_range,
        position_jitter=position_jitter,
        cfg=cfg,
        anatomies=anatomies,
        **{k: v for k, v in kwargs.items()
           if k in ("geometry_types", "geometry_weights",
                    "boundary_blur_sigma_range", "boundary_threshold_drift")},
    )


rt.build_metal_artifact_observation_batch = _v2_metal
print(f"[metal-v2] patched build_metal_artifact_observation_batch -> v2 (variant={_variant()})", flush=True)


# --- keep every step-based checkpoint ---------------------------------------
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
            print(f"[metal-v2] kept checkpoint -> {tagged}", flush=True)
    except Exception as e:  # never let the snapshot break training
        print(f"[metal-v2] snapshot warning: {e}", flush=True)


# Installed once: metal.py and motion.py both carry this hook, and when both were imported (jepa_clinical)
# the second wrapped the first, so every stepN.pt was written twice (four times at a val step).
_save._cube_keep_steps = True


# Training-only: also snapshot every step checkpoint. Eval imports this module purely for the
# degradation patch, so it sets CUBE_STEP_CKPT_HOOK=0 to keep torch.save untouched.
if os.environ.get("CUBE_STEP_CKPT_HOOK", "1") != "0" and not getattr(torch.save, "_cube_keep_steps", False):
    torch.save = _save
