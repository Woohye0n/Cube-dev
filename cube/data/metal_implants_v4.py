"""Named clinical implant geometries for CT metal-artifact synthesis (v4, placement v4.1).

PLACEMENT (v4.1, 2026-10-06). Devices are now placed from each volume's ANATOMY RECORD -- see the
v4.1 section at the bottom (``generate_implant_v41``) and ``cube/data/ct_anatomy.py``. The
density anchors further down (``_anchor_position`` / ``generate_implant_mask_v4``) are what the v4
review rejected (screws in the heart, a hip stem in the neck, clips in subcutaneous fat): no
training or review path calls them any more, and they are kept only so the v4 sheets stay
reproducible. The device SIZES below are unchanged and still used.

Why this exists. The v3 review found that metal artifacts appeared on far too few axial slices:
"종축 방향에서는 인공물이 너무 적은 슬라이스에만 보여서, 실제 임플란트들의 종류를 가정하고
해당 모양을 모사하는 것이 좋아 보입니다." Measured on v3, a diameter-10 implant occupied 8-11
axial slices whatever the geometry tag, because

  * ``generate_metal_mask_v2`` sizes every shape off one ``radius`` and draws the long axis from
    ``_random_unit_vector_3d()``. A "rod" or "screw" therefore lands in a random direction, and in
    the sampled sheet it lay in-plane: 43 voxels across x, 9 along z.
  * Real hardware is not isotropic and not randomly oriented. A femoral stem runs down the femur,
    i.e. along the patient axis, for 120-150 mm.

So this module sizes implants in MILLIMETRES from the published device ranges, fixes the long axis
to the anatomically correct direction, and converts to voxels with the corpus spacing. At the
1.31 mm/voxel this corpus actually resolves to (CT-RATE n=47,146, z-FOV median 336 mm over 256
voxels), a femoral stem spans ~100 slices instead of 9.

AXES. Array layout is [D, H, W] with D the axial stack, i.e. the patient superior-inferior axis;
that is the axis the loader puts z on, and it is the one the review calls 종축. In-plane axes are
not distinguished into AP/LR: the corpus carries no consistent orientation convention (the same
limitation ``susceptibility.py`` documents), so anything that is merely "in-plane, off to one
side" is placed by a random in-plane direction rather than a named side.

Sizes are the device ranges, not a guess:
  dental_filling   amalgam/crown, 4-10 mm, roughly isotropic
  surgical_clip    aneurysm/haemostatic clip, 2-5 mm, several of them
  pedicle_screw    5-7 mm shank, 35-50 mm long, placed as a left/right pair, axis mostly in-plane
                   (postero-lateral to antero-medial) with a small cranio-caudal tilt
  spinal_rod       5-6 mm, 50-120 mm, axis = D (it follows the spine)
  hip_stem         12-20 mm proximal taper, 120-150 mm, axis = D (it follows the femur)
  knee_prosthesis  femoral + tibial components, 60-80 mm total along D
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

import torch

from .metal_artifact import (
    _coord_offsets_torch,
    _generate_blob_mask_torch,
    _generate_rod_mask_torch,
    _generate_screw_mask_torch,
    _generate_sphere_mask_torch,
    _resolve_center,
)

# Corpus voxel size along D. Measured, not assumed: CT-RATE train metadata (n=47,146) has
# ZSpacing median 1.25 mm over a median 260 slices -> z FOV 336 mm, resampled to 256 voxels
# -> 1.31 mm/voxel (p5 1.05, p95 1.53).
DEFAULT_MM_PER_VOXEL: float = 1.31


@dataclass(frozen=True)
class ImplantSpec:
    """One clinical device, in millimetres."""

    name: str
    diameter_mm: tuple[float, float]
    length_mm: tuple[float, float]      # along its own long axis; == diameter for compact devices
    n_objects: tuple[int, int] = (1, 1)
    axis: str = "random"                # "D" (patient axis) | "inplane" | "random"
    axis_tilt_deg: float = 0.0          # max tilt away from the nominal axis
    kind: str = "rod"                   # rod | screw | blob | sphere | stem | pair
    pair_separation_mm: float = 0.0     # centre-to-centre for bilateral hardware
    # Where the device is anchored. Placing everything at the volume centre put a dental filling
    # in the liver on an abdominal substrate -- the same class of error the v3 review caught on
    # susceptibility ("공동 두 개가 소뇌 영역 안에 있습니다"). Orientation conventions are not
    # available in this corpus, so anatomy is found by DENSITY rather than by named direction:
    #   "bone"        centroid of the densest structure -- the spine on an abdominal CT
    #   "bone_lateral" bone, displaced off the midline -- a femoral stem is not central
    #   "soft_tissue" anywhere with tissue (clips scatter through the operative field)
    anchor: str = "soft_tissue"


IMPLANTS: dict[str, ImplantSpec] = {
    # Dental hardware needs a head/neck substrate. The CT corpus here is abdomen and chest, so
    # this entry exists for when such a volume is available and is NOT on the review ladder --
    # rendering it on an abdominal scan puts an amalgam in the liver.
    "dental_filling": ImplantSpec(
        "dental_filling", diameter_mm=(4.0, 10.0), length_mm=(4.0, 10.0),
        n_objects=(1, 3), axis="random", kind="blob", anchor="soft_tissue"),
    # Cholecystectomy / vascular clips: the commonest metal on an abdominal CT, and they sit in
    # the soft-tissue operative field rather than on bone.
    "surgical_clip": ImplantSpec(
        "surgical_clip", diameter_mm=(2.0, 5.0), length_mm=(6.0, 14.0),
        n_objects=(2, 5), axis="random", kind="rod", anchor="soft_tissue"),
    "pedicle_screw": ImplantSpec(
        "pedicle_screw", diameter_mm=(5.0, 7.0), length_mm=(35.0, 50.0),
        n_objects=(2, 2), axis="inplane", axis_tilt_deg=20.0, kind="screw",
        pair_separation_mm=28.0, anchor="bone"),
    "spinal_rod": ImplantSpec(
        "spinal_rod", diameter_mm=(5.0, 6.0), length_mm=(50.0, 120.0),
        n_objects=(2, 2), axis="D", axis_tilt_deg=8.0, kind="rod",
        pair_separation_mm=32.0, anchor="bone"),
    "hip_stem": ImplantSpec(
        "hip_stem", diameter_mm=(12.0, 20.0), length_mm=(120.0, 150.0),
        n_objects=(1, 1), axis="D", axis_tilt_deg=12.0, kind="stem",
        anchor="bone_lateral"),
    "knee_prosthesis": ImplantSpec(
        "knee_prosthesis", diameter_mm=(25.0, 35.0), length_mm=(60.0, 80.0),
        n_objects=(1, 1), axis="D", axis_tilt_deg=6.0, kind="stem",
        anchor="bone_lateral"),
}

#: Devices worth putting in front of a radiologist, ordered small -> large artifact burden.
#: Restricted to hardware that can actually appear on the CT substrate this repo has (abdomen and
#: chest): clips, lumbar instrumentation, hip arthroplasty. dental_filling is deliberately absent.
REVIEW_LADDER: tuple[str, ...] = ("surgical_clip", "pedicle_screw", "hip_stem")


def _axis_vector(spec: ImplantSpec) -> tuple[float, float, float]:
    """Unit vector in [D, H, W] for this device's long axis, with its tilt applied."""
    tilt = math.radians(spec.axis_tilt_deg) * random.uniform(-1.0, 1.0)
    phi = random.uniform(0.0, 2.0 * math.pi)
    if spec.axis == "D":
        # Mostly along the patient axis, tilted by at most axis_tilt_deg.
        return (math.cos(tilt), math.sin(tilt) * math.cos(phi), math.sin(tilt) * math.sin(phi))
    if spec.axis == "inplane":
        # Mostly in the axial plane, in a random in-plane direction (AP/LR not distinguished).
        return (math.sin(tilt), math.cos(tilt) * math.cos(phi), math.cos(tilt) * math.sin(phi))
    v = torch.randn(3).tolist()
    n = max(sum(c * c for c in v) ** 0.5, 1e-6)
    return (v[0] / n, v[1] / n, v[2] / n)


def _stem_mask(
    shape: tuple[int, int, int],
    radius_vox: float,
    length_vox: float,
    axis: Sequence[float],
    position,
    jitter: float,
    device: torch.device,
) -> torch.Tensor:
    """Tapered stem: a cylinder whose radius shrinks from the proximal to the distal end.

    A femoral stem is not a constant cylinder -- it is widest where it meets the neck and narrows
    distally, which is also where its streak burden is worst. Modelling the taper keeps the
    artifact strongest in the proximal slices, as it is on a real hip series.
    """
    center = _resolve_center(shape, position, jitter)
    a0, a1, a2 = (float(c) for c in axis)
    n = max((a0 * a0 + a1 * a1 + a2 * a2) ** 0.5, 1e-6)
    a0, a1, a2 = a0 / n, a1 / n, a2 / n
    half = float(length_vox) / 2.0

    od, oh, ow = _coord_offsets_torch(shape, center, device)
    t = od * a0 + oh * a1 + ow * a2
    perp_sq = (od * od + oh * oh + ow * ow - t * t).clamp_min(0.0)
    # radius: full at t=-half (proximal), 40% at t=+half (distal)
    frac = ((t + half) / max(2.0 * half, 1e-6)).clamp(0.0, 1.0)
    r_t = float(radius_vox) * (1.0 - 0.6 * frac)
    return (perp_sq <= r_t * r_t) & (t.abs() <= half)


def _interior_tissue(v: torch.Tensor, lo: float = 0.25, hi: float = 0.80,
                     max_margin_vox: int = 12) -> torch.Tensor:
    """Soft tissue that is genuinely INSIDE the patient, by absolute intensity + erosion.

    Absolute thresholds, not percentiles. A percentile returns a fixed fraction of the voxels
    whatever the image contains: on a chest CT where only 36% of voxels are above 0.10, the 55th
    percentile is ~0.05 -- air -- so the old band [q0.55, q0.98] admitted air and lung and
    scattered surgical clips outside the body (reality_check seed 0, AC42400cc: 53% of the clip
    voxels sat in air). This is the same fallacy that made the first _body_mask call lung
    "outside the body"; the corpus is normalised identically everywhere (floor -1024 HU,
    p99.5 -> 1.0), so soft tissue is 0.25-0.80 in absolute terms and that is what we select.

    The band is then eroded so the anchor sits deep enough that the per-object jitter applied
    downstream cannot push a device through the skin line. The margin ladder degrades gracefully:
    a thin body part where a 12-voxel erosion empties the mask still gets a valid, if shallower,
    anchor rather than falling back to the volume centre.
    """
    sel = (v >= float(lo)) & (v <= float(hi))
    if int(sel.sum()) < 32:
        return sel
    # Deepest erosion that still leaves somewhere to put the device. Erode one voxel at a time and
    # keep the last populated result rather than trying candidate depths in decreasing order: a
    # 3^3 min-pool can only take depth away, so a ladder that erodes to 12 first and then "falls
    # back" to 8 is testing the same 12-deep mask again -- the shallower rungs are unreachable and
    # the real fallback becomes the un-eroded band, which is the case this helper exists to avoid.
    x = sel.float()[None, None]
    best = sel
    for _ in range(int(max_margin_vox)):
        x = -torch.nn.functional.max_pool3d(-x, kernel_size=3, stride=1, padding=1)
        cand = x[0, 0] > 0.5
        if int(cand.sum()) < 32:
            break
        best = cand
    return best


def _anchor_position(
    anchor: str,
    vol: torch.Tensor | None,
    shape: tuple[int, int, int],
    offset_vox: float,
    device: torch.device,
):
    """Where to put the device, found by DENSITY rather than by a named direction.

    Returns a (d, h, w) centre or None (= volume centre, the old behaviour) when no volume is
    available. Bone is the brightest sustained structure on a CT, so its centroid is the spine on
    an abdominal scan and the pelvis/femur low in the volume -- good enough to keep spinal
    instrumentation on the spine without needing an orientation convention the corpus lacks.
    """
    if vol is None or anchor == "center":
        return None
    v = vol.detach()
    if v.ndim > 3:
        v = v.reshape(-1, *v.shape[-3:])[0]
    if anchor.startswith("bone"):
        # Bone on a [0,1] CT normalised with floor -1024 and p99.5 -> 1.0 sits near the top of the
        # range; p99.5 of the whole volume is dominated by it.
        thr = torch.quantile(v.reshape(-1).float(), 0.995)
        sel = v >= thr
        if int(sel.sum()) < 32:
            return None
        idx = sel.nonzero(as_tuple=False).float()
        centre = idx.mean(dim=0)
        if anchor == "bone_lateral":
            # A femoral stem is not on the midline. Displace in-plane, away from the bone centroid,
            # and drop inferiorly -- the hip is at the caudal end of an abdominal series.
            sign = 1.0 if random.random() < 0.5 else -1.0
            centre = centre.clone()
            centre[1] = centre[1] + sign * offset_vox
            centre[0] = min(float(shape[0]) * 0.80, centre[0] + float(shape[0]) * 0.15)
        return (float(centre[0]), float(centre[1]), float(centre[2]))
    if anchor == "soft_tissue":
        # Clips sit in the operative field: tissue, but not bone, and not air.
        sel = _interior_tissue(v)
        if int(sel.sum()) < 32:
            return None
        idx = sel.nonzero(as_tuple=False)
        pick = idx[int(torch.randint(idx.shape[0], (1,)).item())].float()
        return (float(pick[0]), float(pick[1]), float(pick[2]))
    return None


def generate_implant_mask_v4(
    shape: tuple[int, int, int],
    implant: str,
    *,
    volume: torch.Tensor | None = None,   # clean volume, used to find anatomy by density
    mm_per_voxel: float = DEFAULT_MM_PER_VOXEL,
    size_scale: float = 1.0,
    jitter: float = 12.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, dict]:
    """Build a clinical implant mask.

    ``size_scale`` multiplies the sampled device size; it is the knob the review asked to sweep
    ("implant-size sweep만 따로 검증"), and it is deliberately the ONLY knob that changes between
    the rungs of a size ladder.

    Returns ``([1, D, H, W] mask, info)`` where info records the realised millimetre sizes, so the
    sheet can state them instead of quoting voxels.
    """
    if device is None:
        device = torch.device("cpu")
    if implant not in IMPLANTS:
        raise KeyError(f"unknown implant {implant!r}; choose from {sorted(IMPLANTS)}")
    spec = IMPLANTS[implant]

    dia_mm = random.uniform(*spec.diameter_mm) * size_scale
    len_mm = random.uniform(*spec.length_mm) * size_scale
    radius_vox = max(dia_mm / mm_per_voxel * 0.5, 0.75)
    length_vox = max(len_mm / mm_per_voxel, 2.0 * radius_vox)
    n_obj = random.randint(*spec.n_objects)
    sep_vox = spec.pair_separation_mm / mm_per_voxel

    D, H, W = shape
    mask = torch.zeros((D, H, W), dtype=torch.bool, device=device)
    # ONE anchor for the whole device group, drawn before the loop. It used to be re-drawn inside
    # it, which for the only randomly-anchored device (surgical_clip, n_objects 2-5, anchor
    # "soft_tissue") meant every clip landed at an independent random site: reality_check seed 0
    # produced a 196-voxel "clip cluster" whose bounding box spanned D 30-202 and W 18-178, with
    # empty slices between the pieces. Clips mark ONE operative field. The per-object scatter that
    # makes a cluster look like a cluster is the jitter applied downstream in _resolve_center
    # (+-12 voxels ~ +-16 mm per axis), which is the right order for a real clip run.
    base = _anchor_position(spec.anchor, volume, shape,
                            offset_vox=max(radius_vox * 2.5, 18.0), device=device)
    for k in range(n_obj):
        axis = _axis_vector(spec)
        # Bilateral hardware (rods, pedicle screws) sits symmetrically about the midline; the
        # offset is applied in-plane, perpendicular to nothing in particular since AP/LR is not
        # resolved -- what matters is that the two pieces are separated by a device-realistic gap.
        if sep_vox > 0 and n_obj == 2:
            side = (-0.5 if k == 0 else 0.5) * sep_vox
            if base is None:
                pos = (D * 0.5, H * 0.5 + side, W * 0.5)
            else:
                pos = (base[0], base[1] + side, base[2])
        else:
            pos = base

        if spec.kind == "stem":
            m = _stem_mask(shape, radius_vox, length_vox, axis, pos, jitter, device)
        elif spec.kind == "screw":
            m = _generate_screw_mask_torch(
                shape, shaft_radius=radius_vox, length=length_vox,
                thread_pitch=max(2.0, radius_vox * 1.2), head_radius_scale=1.6,
                head_height=max(radius_vox * 0.8, 1.0), axis=axis,
                position=pos, jitter=jitter, device=device)
        elif spec.kind == "rod":
            m = _generate_rod_mask_torch(
                shape, length=length_vox, radius=radius_vox, axis=axis,
                position=pos, jitter=jitter, device=device)
        elif spec.kind == "blob":
            m = _generate_blob_mask_torch(
                shape, radius=radius_vox, irregularity=random.uniform(0.15, 0.45),
                position=pos, jitter=jitter, device=device)
        else:
            m = _generate_sphere_mask_torch(shape, radius_vox, pos, jitter, device)
        mask |= m.bool()

    info = {
        "implant": implant,
        "diameter_mm": round(dia_mm, 2),
        "length_mm": round(len_mm, 2),
        "n_objects": n_obj,
        "axis": spec.axis,
        "mm_per_voxel": mm_per_voxel,
        "size_scale": size_scale,
        "anchor": spec.anchor,
    }
    return mask.to(dtype).unsqueeze(0), info


# =========================================================================== v4.1
# Devices placed from per-volume ANATOMY (cube/data/ct_anatomy.py) instead of density guesses.
#
# Everything above this line found anatomy by density in an array whose orientation it did not
# know, and the v4 review rejected exactly the positions that produced: pedicle screws in the heart
# (centroid of ALL bone, ribs included), a hip stem in the neck (+D assumed inferior; it is
# superior on every review volume) and clips in subcutaneous fat. The functions below take the
# anatomy record of the volume -- vertebrae with pedicles, femurs with their shaft axis, pelvic
# cavity sites, aortic root, vein centrelines, all in patient millimetres -- and build each device
# where it is actually implanted:
#
#   surgical_clip     pelvic cavity beside bladder / rectum / prostate ("이번 예시에서는 가능하면
#                     골반강 안"); right upper quadrant cystic-duct clips where the gallbladder is gone
#   pedicle_screw     through each pedicle into the anterior vertebral body, converging medially;
#                     head (tulip) behind the entry point ("척추경 나사는 척추체 후방")
#   hip_stem          in the femoral canal along the shaft axis, only when the femur is in view
#   valve_prosthesis  ring (+ three stent posts for a bioprosthesis) at the aortic root -- the review's
#                     own alternative for metal at that position ("인공 승모판이나 대동맥판막")
#   catheter_line     2-3 mm line, brachiocephalic vein -> SVC -> cavoatrial junction, a far weaker
#                     attenuator than metal ("catheter에 의한 가느다란 artifact")
#
# Geometry is in mm and rasterised with each volume's own spacing, so a 135 mm stem is 135 mm on a
# 3.3 mm-slice whole-body scan and on a 1.2 mm chest CT alike (v4 assumed 1.31 mm everywhere).

MATERIAL_METAL, MATERIAL_CATHETER = 1, 2
#: extra attenuation and displayed value of a central line carrying iodinated contrast -- the case
#: the review describes ("조영제나 catheter에 의한 가느다란 artifact"). Undiluted contrast is ~7-8x
#: water, i.e. 0.04-0.05 here, against 0.16-0.26 for titanium..CoCr. Swept through the physics on
#: CT-RATE: 0.012-0.03 (a bare polymer line) leaves no visible streak at all (p99.9 off-device
#: change 0.02 of full scale); 0.04-0.09 gives the thin, faint streaks asked for (0.03-0.05), an
#: order of magnitude below a valve ring (0.47) or a pedicle screw (0.62).
CATHETER_MU_RANGE: tuple[float, float] = (0.04, 0.09)
CATHETER_BRIGHTNESS_RANGE: tuple[float, float] = (0.90, 1.00)

#: what the most recent generate_implant_v41 call built (device, side/level/region, sizes) -- read
#: by the review-sample generator so the sheet can state it
LAST_INFO: list[dict] = []


@dataclass
class _Prim:
    kind: str                              # "cyl" (tapered, flat-ended) | "sph" | "torus"
    p0: "np.ndarray"                       # patient mm (L, P, S)
    p1: "np.ndarray | None" = None
    r0: float = 1.0                        # cyl radius at p0 / sphere radius / torus tube radius
    r1: float | None = None                # cyl radius at p1
    normal: "np.ndarray | None" = None     # torus axis
    ring: float = 0.0                      # torus major radius
    material: int = MATERIAL_METAL
    part: str = ""                         # shaft / head / rod / stem / clip / ring / post / line


def _np():
    import numpy as np
    return np


def _unit(v):
    np = _np()
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _rand_unit():
    v = [random.gauss(0.0, 1.0) for _ in range(3)]
    return _unit(v)


def _rasterize(prims, frame, shape, device):
    """Union of primitives -> (bool mask [D,H,W], uint8 material [D,H,W]) on ``device``.

    Each primitive is evaluated only inside its own bounding box, so a device costs a few
    thousand voxel tests rather than a pass over all 16.7M. Radii below 0.75 voxel are raised to
    it: a 2 mm catheter on a 1.6 mm grid would otherwise break into disconnected voxels.
    """
    np = _np()
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    mat = torch.zeros(shape, dtype=torch.uint8, device=device)
    sp = frame.spacing
    min_r = 0.75 * max(sp)
    ax = [frame.axis_sign(letter) for letter in "LPS"]
    shp = np.array(shape)
    for p in prims:
        ra = max(float(p.r0), min_r)
        rb = max(float(p.r1 if p.r1 is not None else p.r0), min_r)
        p0 = np.asarray(p.p0, dtype=np.float64)
        if p.kind == "cyl":
            p1 = np.asarray(p.p1, dtype=np.float64)
            pad = max(ra, rb) + 1.0
            lo, hi = np.minimum(p0, p1) - pad, np.maximum(p0, p1) + pad
        elif p.kind == "sph":
            lo, hi = p0 - ra - 1.0, p0 + ra + 1.0
        else:
            ext = float(p.ring) + ra + 1.0
            lo, hi = p0 - ext, p0 + ext
        corners = np.array(np.meshgrid(*[[lo[i], hi[i]] for i in range(3)], indexing="ij")).reshape(3, -1).T
        ci = frame.index(corners)
        i0 = np.clip(np.floor(ci.min(0)).astype(int), 0, shp)
        i1 = np.clip(np.ceil(ci.max(0)).astype(int) + 1, 0, shp)
        if np.any(i1 <= i0):
            continue
        q = []
        for n in range(3):                                   # patient axis n varies along npy axis a
            a, s = ax[n]
            v = torch.arange(int(i0[a]), int(i1[a]), device=device, dtype=torch.float32) * float(s * sp[a])
            view = [1, 1, 1]
            view[a] = -1
            q.append(v.view(view))
        vL, vP, vS = q[0] - float(p0[0]), q[1] - float(p0[1]), q[2] - float(p0[2])
        if p.kind == "cyl":
            d = p1 - p0
            l2 = max(float(d @ d), 1e-9)
            t = (vL * float(d[0]) + vP * float(d[1]) + vS * float(d[2])) / l2
            perp2 = ((vL - t * float(d[0])) ** 2 + (vP - t * float(d[1])) ** 2
                     + (vS - t * float(d[2])) ** 2)
            rr = ra + (rb - ra) * t.clamp(0.0, 1.0)
            inside = (t >= 0.0) & (t <= 1.0) & (perp2 <= rr * rr)
        elif p.kind == "sph":
            inside = (vL * vL + vP * vP + vS * vS) <= ra * ra
        else:
            n_ = _unit(p.normal)
            h = vL * float(n_[0]) + vP * float(n_[1]) + vS * float(n_[2])
            rho = (vL * vL + vP * vP + vS * vS - h * h).clamp_min(0.0).sqrt()
            inside = (rho - float(p.ring)) ** 2 + h * h <= ra * ra
        sl = tuple(slice(int(i0[a]), int(i1[a])) for a in range(3))
        inside = inside.expand(*[int(i1[a] - i0[a]) for a in range(3)])
        mask[sl] |= inside
        mat[sl] = torch.where(inside, torch.full_like(mat[sl], int(p.material)), mat[sl])
    return mask, mat


def _clip_cluster(anat: dict, scale: float, opt: str) -> tuple[list, dict]:
    np = _np()
    pelvic, ruq = anat.get("pelvic_sites") or [], anat.get("ruq_sites") or []
    if opt in ("pelvis", "ruq"):
        region = opt
    else:
        region = "pelvis" if pelvic and (not ruq or random.random() < 0.75) else "ruq"
    sites = np.asarray(pelvic if region == "pelvis" else ruq, dtype=np.float64)
    if len(sites) == 0:
        raise ValueError(f"surgical_clip: no {region} sites in this anatomy record")
    if opt == "pelvis":
        # The review sheet asks for clips plainly INSIDE the pelvic cavity. Sites in front of the
        # bladder (the prevesical space, just under the anterior abdominal wall) are anatomically
        # pelvic but read as abdominal wall on an axial slice, so the pinned review option keeps
        # the sidewall / perirectal / presacral sites only. Training still draws from all of them.
        keep = sites[sites[:, 1] >= sites[:, 1].mean() - 15.0]
        if len(keep) >= 8:
            sites = keep
    centre = sites[random.randrange(len(sites))]
    near = [i for i in range(len(sites)) if 0.0 < np.linalg.norm(sites[i] - centre) <= 22.0]
    n = random.randint(2, 5)
    picks = [centre] + [sites[i] for i in random.sample(near, min(n - 1, len(near)))]
    prims, lens = [], []
    for c in picks:
        axis = _rand_unit()
        length = random.uniform(*IMPLANTS["surgical_clip"].length_mm) * scale
        dia = random.uniform(*IMPLANTS["surgical_clip"].diameter_mm) * scale
        prims.append(_Prim("cyl", c - axis * length / 2, c + axis * length / 2, dia / 2, dia / 2,
                           part="clip"))
        lens.append(round(length, 1))
    return prims, {"region": region, "n_objects": len(picks), "length_mm": lens,
                   "centre": [round(float(v), 1) for v in centre]}


def _pedicle_construct(anat: dict, scale: float, opt: str) -> tuple[list, dict]:
    np = _np()
    levels = sorted(anat.get("vertebrae") or [], key=lambda v: v["canal"][2])
    if not levels:
        raise ValueError("pedicle_screw: no vertebra levels in this anatomy record")
    n_levels = 1 if opt == "1level" else 2 if opt == "2level" else random.choice((1, 2))
    pairs = [(i, i + 1) for i in range(len(levels) - 1)
             if 15.0 <= levels[i + 1]["canal"][2] - levels[i]["canal"][2] <= 45.0]
    if n_levels == 2 and pairs:
        chosen = [levels[i] for i in random.choice(pairs)]
    else:
        chosen = [levels[random.randrange(len(levels))]]
    lumbar = chosen[0]["level"].startswith(("L", "lumbar"))      # sizes follow the chosen level
    dia = random.uniform(*((5.5, 7.0) if lumbar else (4.5, 6.0))) * scale
    length = random.uniform(*((40.0, 50.0) if lumbar else (30.0, 42.0))) * scale
    r = dia / 2
    prims, heads = [], {"L": [], "R": []}
    for lv in chosen:
        body, depth = np.asarray(lv["body"], dtype=np.float64), float(lv["depth_mm"])
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            ped = np.asarray(lv[f"ped_{side}"], dtype=np.float64)
            # tip in the anterior third of the body, just off the midline: the screws converge
            target = body + np.array([sgn * random.uniform(2.0, 6.0), -0.25 * depth, 0.0])
            d = _unit(target - ped)
            entry = ped - d * random.uniform(10.0, 16.0)        # back to the posterior cortex
            span = min(length, float(np.linalg.norm(target - entry)) + 4.0)
            prims.append(_Prim("cyl", entry, entry + d * span, r, 0.85 * r, part="shaft"))
            prims.append(_Prim("cyl", entry - d * 12.0, entry - d * 1.0, 1.7 * r, 1.7 * r,
                               part="head"))                 # tulip head, outside the bone
            heads[side].append(entry - d * 6.0)
    if len(chosen) == 2:                                     # a two-level construct carries rods
        for side in ("L", "R"):
            a, b = heads[side]
            u = _unit(b - a)
            prims.append(_Prim("cyl", a - u * 6.0, b + u * 6.0, 2.75, 2.75, part="rod"))
    return prims, {"levels": [lv["level"] for lv in chosen], "diameter_mm": round(dia, 2),
                   "length_mm": round(length, 1), "rods": len(chosen) == 2}


def _hip_stem(anat: dict, scale: float, opt: str) -> tuple[list, dict]:
    np = _np()
    fem = {k: v for k, v in (anat.get("femur") or {}).items() if _stem_ok(v)}
    if not fem:
        raise ValueError("hip_stem: no femur with a measured shaft in this anatomy record")
    side = opt if opt in fem else random.choice(sorted(fem))
    f = fem[side]
    p0 = np.asarray(f["p0"], dtype=np.float64)
    axis = _unit(np.asarray(f["axis"], dtype=np.float64) + np.array([random.gauss(0, 0.03) for _ in range(3)]))
    dia = random.uniform(*IMPLANTS["hip_stem"].diameter_mm) * scale
    length = random.uniform(*IMPLANTS["hip_stem"].length_mm) * scale
    # widest at the neck cut, narrowing distally -- where the streak burden of a real stem is worst
    return ([_Prim("cyl", p0, p0 + axis * length, dia / 2, 0.4 * dia / 2, part="stem")],
            {"side": side, "diameter_mm": round(dia, 2), "length_mm": round(length, 1),
             "shaft_axis_from_mask": bool(f.get("shaft"))})


def _valve(anat: dict, scale: float, opt: str) -> tuple[list, dict]:
    np = _np()
    ar = anat["aortic_root"]
    n = _unit(ar["normal"])
    # prosthesis labelled sizes 19-27 mm; the slab estimate in the record reads the sinus, not the
    # annulus, and saturates, so it is not used for sizing
    dia = random.uniform(19.0, 27.0) * scale
    tube = random.uniform(1.0, 1.6)
    c = np.asarray(ar["root"], dtype=np.float64) + n * random.uniform(-2.0, 2.0)
    prims = [_Prim("torus", c, normal=n, r0=tube, ring=dia / 2, part="ring")]
    kind = opt if opt in ("bioprosthetic", "mechanical") else (
        "bioprosthetic" if random.random() < 0.6 else "mechanical")
    if kind == "bioprosthetic":                               # three stent posts toward the aorta
        u = _unit(np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0.0, 0.0]))
        v = np.cross(n, u)
        th0 = random.uniform(0.0, 2 * math.pi)
        for k in range(3):
            th = th0 + k * 2 * math.pi / 3
            base = c + (dia / 2) * (math.cos(th) * u + math.sin(th) * v)
            top = base + n * random.uniform(12.0, 16.0) - (base - c) * 0.12
            prims.append(_Prim("cyl", base, top, 0.9, 0.7, part="post"))
    return prims, {"type": kind, "diameter_mm": round(dia, 1)}


def _catheter(anat: dict, scale: float, opt: str) -> tuple[list, dict]:
    np = _np()
    paths = anat.get("vein_paths") or {}
    if not paths:
        raise ValueError("catheter_line: no vein path in this anatomy record")
    if opt in paths:
        side = opt
    else:
        side = "R" if "R" in paths and ("L" not in paths or random.random() < 0.7) else "L"
    pts = np.asarray(paths[side], dtype=np.float64)
    cut = random.randint(0, max(0, min(5, len(pts) - 8)))   # tip 0-15 mm short of the junction
    if cut:
        pts = pts[:-cut]
    r = random.uniform(1.0, 1.5) * scale                     # 6-9 Fr
    prims = [_Prim("cyl", a, b, r, r, material=MATERIAL_CATHETER, part="line")
             for a, b in zip(pts[:-1], pts[1:])]
    prims += [_Prim("sph", q, r0=r, material=MATERIAL_CATHETER, part="line") for q in pts]
    return prims, {"side": side, "diameter_mm": round(2 * r, 2),
                   "length_mm": round(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), 1)}


def _stem_ok(f: dict) -> bool:
    # a measured shaft, and enough of it in view: with only the head and neck visible the canal
    # direction is a guess and most of a 130 mm stem would fall outside the field anyway
    return bool(f.get("shaft")) and f.get("visible_mm", 0) >= 60.0


_BUILDERS = {"surgical_clip": _clip_cluster, "pedicle_screw": _pedicle_construct,
             "hip_stem": _hip_stem, "valve_prosthesis": _valve, "catheter_line": _catheter}

#: what each device needs from the anatomy record before it may be drawn on a volume
DEVICE_REQUIREMENTS = {
    "surgical_clip": lambda a: bool(a.get("pelvic_sites") or a.get("ruq_sites")),
    "pedicle_screw": lambda a: len(a.get("vertebrae") or []) >= 1,
    "hip_stem": lambda a: any(_stem_ok(f) for f in (a.get("femur") or {}).values()),
    "valve_prosthesis": lambda a: "aortic_root" in a,
    "catheter_line": lambda a: bool(a.get("vein_paths")),
}
AUTO_DEVICES: tuple[str, ...] = tuple(DEVICE_REQUIREMENTS)


def eligible_devices(anat: dict | None, candidates=AUTO_DEVICES) -> list[str]:
    # a record whose liver is not on the patient's right has an affine that does not describe the
    # array (or situs inversus): every placement rule below would be mirrored, so place nothing
    if not anat or anat.get("orientation_ok") is False:
        return []
    out = []
    for name in candidates:
        base = name.partition("@")[0]
        if base in DEVICE_REQUIREMENTS and DEVICE_REQUIREMENTS[base](anat):
            out.append(name)
    return out


def choose_device(types, weights, anat: dict | None) -> str | None:
    """One device for this volume: ``("auto",)`` = any device its anatomy supports."""
    cand = AUTO_DEVICES if (not types or tuple(types) == ("auto",)) else tuple(types)
    ok = eligible_devices(anat, cand)
    if not ok:
        return None
    w = [1.0] * len(ok)
    if weights and len(weights) == len(cand):
        wmap = dict(zip(cand, weights))
        w = [float(wmap[n]) for n in ok]
    return random.choices(ok, weights=w, k=1)[0]


def choose_devices(types, weights, anat: dict | None, n: int) -> list[str]:
    """Up to ``n`` DISTINCT devices for this volume, weighted, without replacement ([] when none fits).

    Only the multi-device path (MetalV2Config.n_devices_range != (1, 1), the 2026-10-21 strong profile)
    calls this; the one-device path keeps choose_device and its exact random stream."""
    cand = AUTO_DEVICES if (not types or tuple(types) == ("auto",)) else tuple(types)
    pool = eligible_devices(anat, cand)
    if not pool or int(n) <= 0:
        return []
    wmap = dict(zip(cand, weights)) if (weights and len(weights) == len(cand)) else {}
    w = [float(wmap.get(x, 1.0)) for x in pool]
    out = []
    for _ in range(min(int(n), len(pool))):
        i = random.choices(range(len(pool)), weights=w, k=1)[0]
        out.append(pool.pop(i))
        w.pop(i)
    return out


def generate_implant_v41(shape, implant: str, anatomy: dict, *, size_scale: float = 1.0,
                         device: torch.device | None = None):
    """Build one anatomically placed device.

    ``implant`` is a device name, optionally with an option after '@' that pins a choice the
    review sheet needs held fixed (``surgical_clip@pelvis``, ``pedicle_screw@1level``,
    ``hip_stem@L``, ``valve_prosthesis@bioprosthetic``, ``catheter_line@R``).

    Returns ``(mask [1,D,H,W] float, material [D,H,W] uint8, info)``.
    """
    from .ct_anatomy import PatientFrame

    if device is None:
        device = torch.device("cpu")
    base, _, opt = implant.partition("@")
    if base not in _BUILDERS:
        raise KeyError(f"unknown v4.1 implant {implant!r}; choose from {sorted(_BUILDERS)}")
    prims, info = _BUILDERS[base](anatomy, float(size_scale), opt)
    frame = PatientFrame.of(anatomy)
    mask, mat = _rasterize(prims, frame, tuple(int(v) for v in shape), device)
    info = {"implant": base, "size_scale": size_scale, "source": anatomy.get("source"), **info,
            "n_voxels": int(mask.sum())}
    LAST_INFO.clear()
    LAST_INFO.append(info)
    return mask.float().unsqueeze(0), mat, info


__all__ = ["IMPLANTS", "ImplantSpec", "REVIEW_LADDER", "DEFAULT_MM_PER_VOXEL",
           "generate_implant_mask_v4",
           "AUTO_DEVICES", "CATHETER_BRIGHTNESS_RANGE", "CATHETER_MU_RANGE", "DEVICE_REQUIREMENTS",
           "LAST_INFO", "MATERIAL_CATHETER", "MATERIAL_METAL", "choose_device", "eligible_devices",
           "generate_implant_v41"]
