"""Named clinical implant geometries (sizes in mm) for CT metal-artifact synthesis, placed from anatomy records."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ImplantSpec:
    """One clinical device, in millimetres."""

    name: str
    diameter_mm: tuple[float, float]
    length_mm: tuple[float, float]
    n_objects: tuple[int, int] = (1, 1)
    axis: str = "random"
    axis_tilt_deg: float = 0.0
    kind: str = "rod"
    pair_separation_mm: float = 0.0
    anchor: str = "soft_tissue"


IMPLANTS: dict[str, ImplantSpec] = {
    "dental_filling": ImplantSpec(
        "dental_filling", diameter_mm=(4.0, 10.0), length_mm=(4.0, 10.0),
        n_objects=(1, 3), axis="random", kind="blob", anchor="soft_tissue"),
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


MATERIAL_METAL, MATERIAL_CATHETER = 1, 2
CATHETER_MU_RANGE: tuple[float, float] = (0.04, 0.09)
CATHETER_BRIGHTNESS_RANGE: tuple[float, float] = (0.90, 1.00)


@dataclass
class _Prim:
    kind: str
    p0: "np.ndarray"
    p1: "np.ndarray | None" = None
    r0: float = 1.0
    r1: float | None = None
    normal: "np.ndarray | None" = None
    ring: float = 0.0
    material: int = MATERIAL_METAL
    part: str = ""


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
    """Union of primitives -> (bool mask [D,H,W], uint8 material [D,H,W]) on ``device``."""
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
        for n in range(3):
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
    lumbar = chosen[0]["level"].startswith(("L", "lumbar"))
    dia = random.uniform(*((5.5, 7.0) if lumbar else (4.5, 6.0))) * scale
    length = random.uniform(*((40.0, 50.0) if lumbar else (30.0, 42.0))) * scale
    r = dia / 2
    prims, heads = [], {"L": [], "R": []}
    for lv in chosen:
        body, depth = np.asarray(lv["body"], dtype=np.float64), float(lv["depth_mm"])
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            ped = np.asarray(lv[f"ped_{side}"], dtype=np.float64)
            target = body + np.array([sgn * random.uniform(2.0, 6.0), -0.25 * depth, 0.0])
            d = _unit(target - ped)
            entry = ped - d * random.uniform(10.0, 16.0)
            span = min(length, float(np.linalg.norm(target - entry)) + 4.0)
            prims.append(_Prim("cyl", entry, entry + d * span, r, 0.85 * r, part="shaft"))
            prims.append(_Prim("cyl", entry - d * 12.0, entry - d * 1.0, 1.7 * r, 1.7 * r,
                               part="head"))
            heads[side].append(entry - d * 6.0)
    if len(chosen) == 2:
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
    return ([_Prim("cyl", p0, p0 + axis * length, dia / 2, 0.4 * dia / 2, part="stem")],
            {"side": side, "diameter_mm": round(dia, 2), "length_mm": round(length, 1),
             "shaft_axis_from_mask": bool(f.get("shaft"))})


def _valve(anat: dict, scale: float, opt: str) -> tuple[list, dict]:
    np = _np()
    ar = anat["aortic_root"]
    n = _unit(ar["normal"])
    dia = random.uniform(19.0, 27.0) * scale
    tube = random.uniform(1.0, 1.6)
    c = np.asarray(ar["root"], dtype=np.float64) + n * random.uniform(-2.0, 2.0)
    prims = [_Prim("torus", c, normal=n, r0=tube, ring=dia / 2, part="ring")]
    kind = opt if opt in ("bioprosthetic", "mechanical") else (
        "bioprosthetic" if random.random() < 0.6 else "mechanical")
    if kind == "bioprosthetic":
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
    cut = random.randint(0, max(0, min(5, len(pts) - 8)))
    if cut:
        pts = pts[:-cut]
    r = random.uniform(1.0, 1.5) * scale
    prims = [_Prim("cyl", a, b, r, r, material=MATERIAL_CATHETER, part="line")
             for a, b in zip(pts[:-1], pts[1:])]
    prims += [_Prim("sph", q, r0=r, material=MATERIAL_CATHETER, part="line") for q in pts]
    return prims, {"side": side, "diameter_mm": round(2 * r, 2),
                   "length_mm": round(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), 1)}


def _stem_ok(f: dict) -> bool:
    return bool(f.get("shaft")) and f.get("visible_mm", 0) >= 60.0


_BUILDERS = {"surgical_clip": _clip_cluster, "pedicle_screw": _pedicle_construct,
             "hip_stem": _hip_stem, "valve_prosthesis": _valve, "catheter_line": _catheter}

DEVICE_REQUIREMENTS = {
    "surgical_clip": lambda a: bool(a.get("pelvic_sites") or a.get("ruq_sites")),
    "pedicle_screw": lambda a: len(a.get("vertebrae") or []) >= 1,
    "hip_stem": lambda a: any(_stem_ok(f) for f in (a.get("femur") or {}).values()),
    "valve_prosthesis": lambda a: "aortic_root" in a,
    "catheter_line": lambda a: bool(a.get("vein_paths")),
}
AUTO_DEVICES: tuple[str, ...] = tuple(DEVICE_REQUIREMENTS)


def eligible_devices(anat: dict | None, candidates=AUTO_DEVICES) -> list[str]:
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


def generate_implant(shape, implant: str, anatomy: dict, *, size_scale: float = 1.0,
                     device: torch.device | None = None):
    """Build one anatomically placed device -> (mask [1,D,H,W] float, material [D,H,W] uint8, info)."""
    from ._ct_anatomy import PatientFrame

    if device is None:
        device = torch.device("cpu")
    base, _, opt = implant.partition("@")
    if base not in _BUILDERS:
        raise KeyError(f"unknown implant {implant!r}; choose from {sorted(_BUILDERS)}")
    prims, info = _BUILDERS[base](anatomy, float(size_scale), opt)
    frame = PatientFrame.of(anatomy)
    mask, mat = _rasterize(prims, frame, tuple(int(v) for v in shape), device)
    info = {"implant": base, "size_scale": size_scale, "source": anatomy.get("source"), **info,
            "n_voxels": int(mask.sum())}
    return mask.float().unsqueeze(0), mat, info
