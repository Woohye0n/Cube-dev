"""JEPA training with the LATEST synthesis for every task (the `clinical_v2` profile).

``cube.training.v2.jepa`` upgrades only metal / MRI-motion / CT-motion by monkeypatch; slice,
B0, B1 and low-dose still run their v1 modules there. The clinical review that produced the
``*_v2`` rewrites is not reflected in that entry point, so a run launched through it is NOT
"latest code" for those four tasks.

This entry point adds the missing half:

  metal          combo (physics sinogram, multi-material)          <- from v2.jepa
  motion (MRI)   directional_soft coherent trajectory              <- from v2.jepa
  motion (CT)    sinogram/FBP inconsistency, soft amplitude        <- from v2.jepa
  slice          slice_thickness_v2   z-profile integration (CT trapezoid / MR Gaussian)
  B0             b0_inhomogeneity_v2  anatomy-conditioned susceptibility sources, EPI-gated
  B1             b1_inhomogeneity_v2  flip-angle -> SPGR signal equation
  low-dose       low_dose_v2          Radon -> sinogram Poisson -> FBP
  Gibbs          gibbs_ringing        finite Cartesian k-space truncation (new task, MRI only)

The last five come from ``set_synthesis_profile("clinical_v2")``, which switches the four
branches inside build_reconstruction_task_batch; Gibbs is unconditional and only needs its task id
to be sampled (pass 8 task-sampling weights).

COST WARNING. These modules are far more expensive than the ones they replace — measured per
volume at 256^3 on one B200: low-dose 6.7 s, metal 2.9 s, CT-motion 2.2 s, MRI-motion 1.4 s,
B0 1.0 s, against slice/B1/Gibbs at 0.006-0.032 s. Degradation happens inline in the training
step, so it is added to every step rather than overlapped. Expect roughly 0.5 s/volume on MRI and
3 s/volume on CT, against a model step of about 1.1 s/volume. Budget accordingly, or pre-generate
a cache and feed it instead.
"""
import os

# Same variant selection as v2.jepa; set before that import so its setdefault calls agree.
os.environ.setdefault("METAL_VARIANT", "clinical")  # v4: calibrated physics. `combo`
# amplified the residual by U(3,6) for artifact coverage and saturated 20-76x the implant
# volume on random CT (median 34x) -- worse than the 19x the v3 radiology review rejected.
os.environ.setdefault("MOTION_VARIANT", "directional_soft")

import cube.data.reconstruction_tasks as rt  # noqa: E402
from cube.training.v2 import jepa as _v2_jepa  # noqa: F401,E402  metal/motion/ct-motion patches

# slice / B0 / B1 / low-dose -> the *_v2 modules.
_profile = rt.set_synthesis_profile("clinical_v2")
print(f"[jepa-clinical] synthesis profile = {_profile} "
      f"(slice/B0/B1/low_dose -> *_v2; metal/motion via v2.jepa patches; Gibbs = task 8)",
      flush=True)

# 2026-10-21 strong CT synthesis (opt-in, run_jepa_v4.sh STRONG_SYNTH=1): live low dose / CT motion / metal
# at the strength of the /tmp/cube_degcache_s2 cache, so a cache miss is not drawn at the base strength.
# After the v2.jepa import above: it replaces that module's soft CT-motion patch.
if os.environ.get("CUBE_STRONG_SYNTH", "0") == "1":
    from cube.training.v2.strong_profile import install_strong_synthesis  # noqa: E402
    install_strong_synthesis()
# 2026-10-21 strong MRI synthesis (opt-in, run_jepa_v4.sh STRONG_MR=1): motion mix (soft / rough / v1 shots),
# B1 0.4-1.6 x receive 0.7-1.3, B0 structural 30-100%, Gibbs 0.35-0.84 + two-axis, MR slice gaps.
if os.environ.get("CUBE_STRONG_MR", "0") == "1":
    from cube.training.v2.strong_profile import install_strong_mr  # noqa: E402
    install_strong_mr()

from cube.training.jepa_train import train, parse_jepa_args  # noqa: E402

if __name__ == "__main__":
    train(parse_jepa_args())
