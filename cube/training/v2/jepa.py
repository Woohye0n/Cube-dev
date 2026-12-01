"""JEPA training entry with the improved degradation syntheses applied (same set as the
unified-v2 reconstruction model):
  - metal_artifact   -> combo (physics sinogram + multi-material + 3-8 object coverage + mild gain)
  - motion_artifact  -> v2 'directional' (coherent trajectory + anisotropic PE ghosting)
  - motion_ct        -> sinogram/FBP projection-inconsistency physics, SOFT config (7th task, CT)
  - b1_inhomogeneity -> bias range 0.7-1.3 (set via CLI in the launcher)
  - b0 / slice / low_dose -> unchanged

Importing the per-task wrappers applies their reconstruction_tasks monkeypatches
(rt.build_metal_artifact_observation_batch -> combo, rt.build_motion_artifact_observation_batch
-> directional). JEPA degrades via prepare_reconstruction_task_batch, so the patches take effect
for the context encoder's degraded inputs. Variant selection is via env (set before import).
The env is set in-process here so it holds on every node regardless of launcher env forwarding."""
import os

os.environ.setdefault("METAL_VARIANT", "clinical")  # v4: calibrated physics. `combo`
# amplified the residual by U(3,6) for artifact coverage and saturated 20-76x the implant
# volume on random CT (median 34x) -- worse than the 19x the v3 radiology review rejected.
# Measured against real MR-ART on the acq-standard scans, radial mid-band loss (bins r30..80,
# logs/variant_test.json):
#     real hm1  +0.017    real hm2  +0.041
#     directional_soft  +0.020      <- the only variant that lands in the real range
#     v2                +0.526
#     directional       +0.572      <- 14x real; was the default here until 2026-08-24
# `directional` corrupts the k-space CENTRE (ordering random/linear) and runs a jerkier trajectory
# (n_traj_components 10-20 vs 4-10), which is exactly the v1 failure v2 was written to avoid. Any
# claim of robustness to REAL motion needs a variant that reproduces real motion's spectrum, so the
# default is directional_soft.
os.environ.setdefault("MOTION_VARIANT", "directional_soft")

import cube.data.reconstruction_tasks as rt  # noqa: F401
from cube.training.v2 import metal as _metal_patch  # noqa: F401  metal->combo patch
from cube.training.v2 import motion as _motion_patch  # noqa: F401  motion->v2 patch (variant from MOTION_VARIANT)
from cube.data.ct_motion_artifact import build_ct_motion_observation_batch as _ct_raw, CTMotionConfig

# CT motion at the softened amplitude used by jepa_final/weak_ft/bigbackbone. Without this patch
# this entry point was the only one still running raw-amplitude CT motion.
_CT_SOFT = CTMotionConfig(rotation_std_deg=1.2, translation_frac_std=0.008, n_traj_components=4,
                          n_events=0, event_rotation_std_deg=1.5, event_translation_frac_std=0.012,
                          motion_onset_frac=0.4)


def _ct_soft(dense_vol, cfg=None, preserve_center_pct=0.07):
    return _ct_raw(dense_vol, cfg=_CT_SOFT, preserve_center_pct=preserve_center_pct)


rt.build_ct_motion_observation_batch = _ct_soft

print(f"[jepa-v2] metal={os.environ['METAL_VARIANT']} motion={os.environ['MOTION_VARIANT']} ct_motion=soft "
      f"| rt.metal={rt.build_metal_artifact_observation_batch.__name__} "
      f"rt.motion={rt.build_motion_artifact_observation_batch.__name__} "
      f"rt.ct_motion={rt.build_ct_motion_observation_batch.__name__}", flush=True)

from cube.training.jepa_train import train, parse_jepa_args  # noqa: E402

if __name__ == "__main__":
    train(parse_jepa_args())
