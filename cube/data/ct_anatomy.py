"""Per-volume CT anatomy, so metal implants are placed where the device actually lives (v4.1).

Why this exists. The v4 review rejected the device positions, and every rejected position traces to
one cause: ``metal_implants_v4`` found anatomy by DENSITY in an array whose orientation it did not
know. On the first review volume (a chest-to-pelvis scan) that put

  * the pedicle screws at the centroid of all bone -- ribs + sternum + spine -- which is in front of
    the spine, i.e. in the heart ("현재처럼 심장 안에 위치한다면 ... 인공 승모판이나 대동맥판막"),
  * the hip stem 15% "inferior" of that centroid, where inferior was assumed to be +D. On all five
    review volumes +D is SUPERIOR (affine checked), so the stem ran up into the neck
    ("좌측 내경정맥 부근으로 보이는 위치에 고관절 스템을 두는 것은 맞지 않습니다"),
  * the clips at a random soft-tissue voxel -- subcutaneous fat at the hip on that volume.

And the five review volumes are not even oriented alike: LAS, RAS, RAS, RAS, LPS. One global flip
cannot fix the display either ("샘플 CT의 좌우 표시가 반대로 보입니다").

What replaces the guessing. Two corpora in this repo carry ground-truth anatomy with an affine:

  CT-RATE        TotalSegmentator v2.7 ``ts_total`` label maps, one per training volume: vertebrae
                 by level, spinal cord, heart, aorta, SVC, brachiocephalic veins.
  AbdomenAtlas3  per-organ masks (the CTs themselves were pruned after conversion, the masks were
                 not): femurs, bladder, rectum, prostate, liver, gallbladder, CBD, aorta, IVC, ...

The npy256 loader only moves the NIfTI z-axis to the front and resizes the whole array to 256^3 --
no crop, no flip -- so source voxel (i, j, k) maps exactly onto npy (d, h, w); the overlays were
checked on all five review volumes and on CT-RATE. ``scripts/data/build_ct_anatomy.py`` turns the masks
into one compact JSON record per volume; this module holds the geometry both that script and the
device placement use, so the two can never disagree about a coordinate.

COORDINATES. A record stores points in PATIENT millimetres (L, P, S): the coordinate grows toward
the patient's left, posterior and superior. ``PatientFrame`` maps between those and npy indices
using the per-volume axis codes and spacing, so no code downstream ever has to know which array
axis happens to be left-right on a given scan.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ANATOMY_DIR = REPO / "datasets" / "anatomy"
DEFAULT_ANATOMY_FILES: tuple[Path, ...] = (ANATOMY_DIR / "ctrate_train.jsonl",
                                           ANATOMY_DIR / "abdomenatlas3.jsonl")
GRID = 256
_OPPOSITE = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}

# TotalSegmentator v2 'total' label ids (verified on CT-RATE: 30..46 ascend monotonically in S,
# ~25-30 mm apart, and 79 runs through the canal; 51/52/116 checked visually against the image).
TS_VERTEBRAE = {27: "L5", 28: "L4", 29: "L3", 30: "L2", 31: "L1", 32: "T12", 33: "T11", 34: "T10",
                35: "T9", 36: "T8", 37: "T7", 38: "T6", 39: "T5", 40: "T4", 41: "T3", 42: "T2",
                43: "T1"}
TS_SPINAL_CORD, TS_HEART, TS_AORTA = 79, 51, 52
TS_SVC, TS_BCV_LEFT, TS_BCV_RIGHT = 62, 59, 60


# --------------------------------------------------------------------------- keys and frames
def anatomy_key(path) -> str:
    """Canonical key of a corpus volume: its path from ``datasets/`` on, as ``.npy``.

    Manifests name volumes both repo-relative and absolute, and compression rewrites ``x.npy`` as
    ``x.npy.zst``; all of those must find the same record.
    """
    p = str(path)
    i = p.find("datasets/")
    if i >= 0:
        p = p[i:]
    if p.endswith(".npy.zst"):
        p = p[: -len(".zst")]
    return p


def frame_from_affine(affine: np.ndarray, shape_src: Sequence[int], grid: int = GRID):
    """(axis codes of npy D,H,W ; mm per npy voxel along D,H,W) for a source NIfTI.

    npy [D,H,W] is the source [x,y,z] with z moved to the front and resized to grid^3, so D is
    the source k axis, H the i axis and W the j axis.
    """
    import nibabel as nib

    ci, cj, ck = nib.aff2axcodes(np.asarray(affine))
    sx, sy, sz = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))
    nx, ny, nz = (int(v) for v in shape_src)
    return ck + ci + cj, (float(sz * nz / grid), float(sx * nx / grid), float(sy * ny / grid))


def src_to_npy(ijk: np.ndarray, shape_src: Sequence[int], grid: int = GRID) -> np.ndarray:
    """Source voxel (i, j, k) -> npy (d, h, w), matching F.interpolate(align_corners=False)."""
    ijk = np.asarray(ijk, dtype=np.float64)
    nx, ny, nz = (int(v) for v in shape_src)
    return np.stack([(ijk[..., 2] + 0.5) * grid / nz - 0.5,
                     (ijk[..., 0] + 0.5) * grid / nx - 0.5,
                     (ijk[..., 1] + 0.5) * grid / ny - 0.5], axis=-1)


def npy_affine(affine_src: np.ndarray, shape_src: Sequence[int], grid: int = GRID) -> np.ndarray:
    """Affine of the grid^3 resample, for an array laid out like the SOURCE (x, y, z).

    That is the layout the review-sample NIfTIs are written in (z moved back to the end), so this
    is what lets a sheet put the patient's left on the screen's right for an npy-derived sample.
    """
    a = np.asarray(affine_src, dtype=np.float64)
    scale = np.array([int(n) / grid for n in shape_src], dtype=np.float64)
    shift = 0.5 * scale - 0.5                                 # new voxel 0 sits here in old indices
    out = a.copy()
    out[:3, :3] = a[:3, :3] * scale
    out[:3, 3] = a[:3, :3] @ shift + a[:3, 3]
    return out


@dataclass(frozen=True)
class PatientFrame:
    """Maps npy indices <-> patient millimetres (L, P, S) for one volume."""

    codes: str                       # direction each npy axis (D,H,W) increases toward, e.g. "SLA"
    spacing: tuple[float, float, float]

    @classmethod
    def of(cls, record: dict) -> "PatientFrame":
        return cls(str(record["orient"]), tuple(float(v) for v in record["spacing"]))

    def axis_sign(self, letter: str) -> tuple[int, float]:
        for a, c in enumerate(self.codes):
            if c == letter:
                return a, 1.0
            if c == _OPPOSITE[letter]:
                return a, -1.0
        raise ValueError(f"orientation {self.codes!r} has no {letter}/{_OPPOSITE[letter]} axis")

    def patient(self, idx) -> np.ndarray:
        """[..., 3] npy (d, h, w) -> [..., 3] patient mm (L, P, S)."""
        idx = np.asarray(idx, dtype=np.float64)
        out = np.empty_like(idx)
        for n, letter in enumerate("LPS"):
            a, s = self.axis_sign(letter)
            out[..., n] = s * idx[..., a] * self.spacing[a]
        return out

    def index(self, q) -> np.ndarray:
        """[..., 3] patient mm (L, P, S) -> [..., 3] npy (d, h, w)."""
        q = np.asarray(q, dtype=np.float64)
        out = np.empty_like(q)
        for n, letter in enumerate("LPS"):
            a, s = self.axis_sign(letter)
            out[..., a] = s * q[..., n] / self.spacing[a]
        return out

    def voxel_mm3(self) -> float:
        return float(np.prod(self.spacing))


# --------------------------------------------------------------------------- record I/O
class AnatomyIndex:
    """Volume key -> anatomy record, read lazily from JSONL files by byte offset.

    Loaded once per DataLoader worker. Holding 56k parsed records in each of 112 worker processes
    would cost ~10 GB of RAM for data that a given worker touches a few hundred times an epoch, so
    only the offsets are kept and a record is parsed when a metal sample actually needs it.
    """

    def __init__(self, files: Iterable[str | Path] = DEFAULT_ANATOMY_FILES) -> None:
        self.files = [Path(f) for f in files if str(f).strip() and Path(f).is_file()]
        self._where: dict[str, tuple[int, int, int]] = {}
        for fi, f in enumerate(self.files):
            with f.open("rb") as h:
                off = 0
                for line in h:
                    n = len(line)
                    if n > 2:
                        try:
                            key = json.loads(line)["key"]
                        except Exception:                    # noqa: BLE001  a torn final line
                            key = None
                        if key:
                            self._where[str(key)] = (fi, off, n)
                    off += n

    def __len__(self) -> int:
        return len(self._where)

    def __contains__(self, path) -> bool:
        return anatomy_key(path) in self._where

    def raw(self, path) -> str:
        """The record as its JSON line ('' when absent): cheap to pass through a collate."""
        loc = self._where.get(anatomy_key(path))
        if loc is None:
            return ""
        fi, off, n = loc
        with self.files[fi].open("rb") as h:
            h.seek(off)
            return h.read(n).decode().strip()

    def get(self, path) -> dict | None:
        s = self.raw(path)
        return json.loads(s) if s else None

    def keys(self):
        return self._where.keys()


def parse_record(rec) -> dict | None:
    if rec is None or isinstance(rec, dict):
        return rec
    s = str(rec).strip()
    return json.loads(s) if s else None


# --------------------------------------------------------------------------- shared geometry
def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _r(v, nd: int = 1) -> list[float]:                       # 0.1 mm is far below a voxel
    return [round(float(x), nd) for x in np.asarray(v).ravel()]


def vertebra_level(q_vert: np.ndarray, q_canal: np.ndarray, name: str,
                   max_lateral_mm: float = 26.0) -> dict | None:
    """Body centre, canal centre and both pedicle centres of one vertebra (patient mm).

    The pedicles are the bone beside the canal at the canal's own depth: that is where a pedicle
    screw has to pass, and it is the point the review's "척추체 후방" refers to.
    """
    if len(q_vert) < 150 or len(q_canal) < 10:
        return None
    c = q_canal.mean(0)
    body = q_vert[q_vert[:, 1] < c[1] - 4.0]                  # anterior to the canal
    if len(body) < 80:
        return None
    b = body.mean(0)
    if not (8.0 <= c[1] - b[1] <= 45.0):                      # canal must sit behind the body
        return None
    near = q_vert[(np.abs(q_vert[:, 1] - c[1]) <= 6.0) & (np.abs(q_vert[:, 2] - c[2]) <= 14.0)]
    lat = near[:, 0] - c[0]
    # capped short of the transverse processes, which sit at the same depth further out and would
    # drag the centroid laterally (thoracic pedicles are ~12-17 mm off the midline, lumbar 15-22)
    ped_l = near[(lat >= 5.0) & (lat <= max_lateral_mm)]
    ped_r = near[(lat <= -5.0) & (lat >= -max_lateral_mm)]
    if len(ped_l) < 10 or len(ped_r) < 10:
        return None
    # A vertebra is left-right symmetric about the canal. Two checks catch a wrong "canal" (a hole
    # found beside the arch when the ring is cut open): the canal must sit on the body's midline,
    # and the two pedicles must be about equally far from it. Without them, on density-detected
    # lumbar levels, both screws of a pair were drawn on the same side of the spine.
    pl, pr = ped_l.mean(0), ped_r.mean(0)
    if abs(b[0] - c[0]) > 6.0 or abs((pl[0] - c[0]) - (c[0] - pr[0])) > 7.0:
        return None
    return {"level": name, "body": _r(b), "canal": _r(c),
            "ped_L": _r(ped_l.mean(0)), "ped_R": _r(ped_r.mean(0)),
            "depth_mm": round(float(np.percentile(body[:, 1], 95) - np.percentile(body[:, 1], 5)), 1),
            "width_mm": round(float(np.percentile(body[:, 0], 95) - np.percentile(body[:, 0], 5)), 1)}


def aortic_root(q_heart: np.ndarray, q_aorta: np.ndarray, voxel_mm3_src: float) -> dict | None:
    """Where the aorta leaves the heart, the local aortic axis, and the annulus size."""
    from scipy.spatial import cKDTree

    if len(q_heart) < 2000 or len(q_aorta) < 800:
        return None
    step = max(1, len(q_heart) // 150000)
    d, _ = cKDTree(q_heart[::step]).query(q_aorta, k=1, distance_upper_bound=4.0)
    touch = q_aorta[np.isfinite(d)]
    # The ascending aorta runs up alongside the heart and the descending aorta lies against the
    # left atrium, so "aorta touching heart" is a long strip, not the root. The root is the LOWEST
    # part of the strip that is in front of the heart's centre (the descending limb is behind it).
    hc = q_heart.mean(0)
    ant = touch[touch[:, 1] < hc[1] + 5.0]
    if len(ant) < 15:
        return None
    root = ant[ant[:, 2] <= ant[:, 2].min() + 12.0]
    if len(root) < 8:
        return None
    r = root.mean(0)
    dist = np.linalg.norm(q_aorta - r, axis=1)
    up = q_aorta[(dist > 12.0) & (dist < 35.0)]
    if len(up) < 50:
        return None
    n = _unit(up.mean(0) - r)                                 # up the ascending aorta
    if n[2] < 0.0:                                            # the root lies below the arch
        return None
    slab = q_aorta[np.abs((q_aorta - r) @ n) < 2.5]
    area = len(slab) * voxel_mm3_src / 5.0
    dia = 2.0 * math.sqrt(max(area, 1e-6) / math.pi)
    dia = dia if 15.0 <= dia <= 40.0 else 23.0
    return {"root": _r(r), "normal": _r(n, 4), "annulus_mm": round(float(np.clip(dia, 19.0, 29.0)), 1)}


def vein_path(q_bcv: np.ndarray, q_svc: np.ndarray, q_heart: np.ndarray,
              frame: PatientFrame, step_mm: float = 3.0) -> list[list[float]] | None:
    """Ordered centreline brachiocephalic vein -> SVC -> cavoatrial junction (patient mm).

    The path a central line takes from the neck into the right atrium. Routed through the union of
    the vein masks on a voxel grid (minimum-cost path), so the horizontal left brachiocephalic vein
    is followed across the midline instead of being cut short by a per-slice centroid.
    """
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from skimage.graph import route_through_array

    if len(q_bcv) < 60 or len(q_svc) < 150 or len(q_heart) < 2000:
        return None
    step = max(1, len(q_heart) // 150000)
    d, _ = cKDTree(q_heart[::step]).query(q_svc, k=1, distance_upper_bound=6.0)
    junction = q_svc[np.isfinite(d)]
    if len(junction) < 5:
        low = q_svc[:, 2] <= np.percentile(q_svc[:, 2], 5)
        junction = q_svc[low]
    tip = junction.mean(0)
    far = np.linalg.norm(q_bcv - tip, axis=1)
    start = q_bcv[far >= np.percentile(far, 92)].mean(0)

    pts = np.concatenate([q_bcv, q_svc])
    idx = frame.index(pts)
    lo = np.floor(idx.min(0)).astype(int) - 3
    hi = np.ceil(idx.max(0)).astype(int) + 4
    occ = np.zeros(tuple(hi - lo), dtype=bool)
    ii = np.clip(np.rint(idx - lo).astype(int), 0, np.array(occ.shape) - 1)
    occ[ii[:, 0], ii[:, 1], ii[:, 2]] = True
    occ = ndi.binary_dilation(ndi.binary_closing(occ, iterations=1), iterations=1)
    cost = np.where(occ, 1.0, 400.0)
    s_i = tuple(np.clip(np.rint(frame.index(start) - lo).astype(int), 0, np.array(occ.shape) - 1))
    t_i = tuple(np.clip(np.rint(frame.index(tip) - lo).astype(int), 0, np.array(occ.shape) - 1))
    try:
        route, _ = route_through_array(cost, s_i, t_i, fully_connected=True, geometric=True)
    except Exception:                                         # noqa: BLE001
        return None
    route = np.asarray(route, dtype=np.float64)
    inside = occ[tuple(route.astype(int).T)].mean()
    if inside < 0.9:
        return None
    q = frame.patient(route + lo)
    if len(q) >= 5:                                           # light smoothing of the staircase
        k = np.ones(5) / 5.0
        q = np.stack([np.convolve(np.pad(q[:, c], 2, mode="edge"), k, mode="valid")
                      for c in range(3)], axis=1)
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if not (35.0 <= total <= 260.0):
        return None
    s = np.arange(0.0, total + 1e-6, step_mm)
    out = np.stack([np.interp(s, arc, q[:, c]) for c in range(3)], axis=1)
    return [_r(p) for p in out]


# --------------------------------------------------------------------------- CT-RATE (TotalSegmentator)
def ctrate_record(labelmap: np.ndarray, affine: np.ndarray) -> dict:
    """Anatomy record from one CT-RATE ``ts_total`` label map."""
    from scipy import ndimage as ndi

    lab = np.asarray(labelmap)
    codes, spacing = frame_from_affine(affine, lab.shape)
    fr = PatientFrame(codes, spacing)
    vox_src = float(np.prod(np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))))
    objs = ndi.find_objects(lab)

    def q_of(k: int) -> np.ndarray:
        if k - 1 >= len(objs) or objs[k - 1] is None:
            return np.zeros((0, 3))
        sl = objs[k - 1]
        ijk = np.argwhere(lab[sl] == k) + np.array([s.start for s in sl])
        return fr.patient(src_to_npy(ijk, lab.shape))

    rec: dict = {"source": "ctrate_ts_total", "orient": codes, "spacing": _r(spacing, 4),
                 "shape_src": [int(v) for v in lab.shape],
                 "affine_src": np.round(np.asarray(affine, dtype=np.float64), 5).tolist()}
    spleen, liver = q_of(1), q_of(5)
    if len(spleen) > 500 and len(liver) > 500:                # liver right of spleen, as in the atlas
        rec["orientation_ok"] = bool(liver[:, 0].mean() < spleen[:, 0].mean())
    cord = q_of(TS_SPINAL_CORD)
    levels = []
    for k, name in TS_VERTEBRAE.items():
        qv = q_of(k)
        if len(qv) < 150:
            continue
        s_lo, s_hi = qv[:, 2].min(), qv[:, 2].max()
        qc = cord[(cord[:, 2] >= s_lo) & (cord[:, 2] <= s_hi)] if len(cord) else cord
        lv = vertebra_level(qv, qc, name, max_lateral_mm=24.0 if name.startswith("T") else 28.0)
        if lv:
            levels.append(lv)
    rec["vertebrae"] = levels
    heart, aorta = q_of(TS_HEART), q_of(TS_AORTA)
    root = aortic_root(heart, aorta, vox_src)
    if root:
        rec["aortic_root"] = root
    svc = q_of(TS_SVC)
    paths = {}
    for side, k in (("R", TS_BCV_RIGHT), ("L", TS_BCV_LEFT)):
        p = vein_path(q_of(k), svc, heart, fr)
        if p:
            paths[side] = p
    if paths:
        rec["vein_paths"] = paths
    return rec


# --------------------------------------------------------------------------- AbdomenAtlas3 (organ masks)
ATLAS_MASKS = ("femur_left", "femur_right", "bladder", "rectum", "prostate", "colon", "intestine",
               "aorta", "postcava", "liver", "gall_bladder", "common_bile_duct", "lung_left",
               "lung_right", "kidney_left", "kidney_right", "spleen", "stomach", "duodenum",
               "pancreas")


def _to_grid(mask: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Source mask [x,y,z] -> npy grid [D,H,W], nearest, exactly as the loader resamples."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.moveaxis(np.asarray(mask, dtype=np.uint8), 2, 0).astype(np.float32))
    return F.interpolate(t[None, None], size=(grid,) * 3, mode="nearest")[0, 0].numpy() > 0.5


def _largest_cc(m: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    if not m.any():
        return m
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(sizes.argmax())


def _sample_points(mask: np.ndarray, fr: PatientFrame, n: int, seed: int) -> list[list[float]]:
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return []
    rs = np.random.RandomState(seed)
    pick = idx[rs.choice(len(idx), size=min(n, len(idx)), replace=False)]
    return [_r(p) for p in fr.patient(pick.astype(np.float64))]


def atlas_record(masks: dict[str, np.ndarray], affine: np.ndarray, vol256: np.ndarray,
                 seed: int = 0) -> dict:
    """Anatomy record from AbdomenAtlas3 organ masks plus the npy256 intensities."""
    from scipy import ndimage as ndi

    shape_src = next(iter(masks.values())).shape
    codes, spacing = frame_from_affine(affine, shape_src)
    fr = PatientFrame(codes, spacing)
    vol = np.asarray(vol256, dtype=np.float32)
    g = {k: _to_grid(m) for k, m in masks.items() if m is not None and np.asarray(m).any()}
    rec: dict = {"source": "abdomenatlas3_masks", "orient": codes, "spacing": _r(spacing, 4),
                 "shape_src": [int(v) for v in shape_src],
                 "affine_src": np.round(np.asarray(affine, dtype=np.float64), 5).tolist()}
    vmm3 = fr.voxel_mm3()
    a_s, s_s = fr.axis_sign("S")

    # intensity references from the masks: the corpus is percentile-normalised per volume, so a
    # fixed threshold means a different HU on every scan
    soft_src = [k for k in ("liver", "spleen", "kidney_left", "kidney_right") if k in g]
    soft = float(np.median(vol[g[soft_src[0]]])) if soft_src else float(np.percentile(vol, 60))
    fem = (g.get("femur_left", np.zeros_like(vol, bool)) | g.get("femur_right", np.zeros_like(vol, bool)))
    bone = float(np.percentile(vol[fem], 75)) if fem.sum() > 500 else float(np.percentile(vol, 99.5))
    bone = max(bone, soft + 0.08)
    rec["refs"] = {"soft": round(soft, 4), "bone": round(bone, 4)}
    # orientation sanity: the liver is on the patient's right of the spleen. A failure means the
    # affine does not describe this array (or situs inversus) -- either way no device is placed.
    if "liver" in g and "spleen" in g:
        rec["orientation_ok"] = bool(fr.patient(np.argwhere(g["liver"])[::40].astype(np.float64))[:, 0].mean()
                                     < fr.patient(np.argwhere(g["spleen"])[::40].astype(np.float64))[:, 0].mean())
    air_thr = 0.5 * soft
    body = np.zeros_like(vol, dtype=bool)
    for s in range(vol.shape[a_s]):                            # per axial slice, holes filled
        sl = [slice(None)] * 3
        sl[a_s] = s
        body[tuple(sl)] = ndi.binary_fill_holes(vol[tuple(sl)] > air_thr)
    deep = ndi.distance_transform_edt(body, sampling=fr.spacing) >= 15.0

    def patient_of(m):
        return fr.patient(np.argwhere(m).astype(np.float64))

    # ---- femurs: head centre, shaft axis, top of the canal
    # Sides are assigned from POSITION, not from the mask name: on one review volume (stored RAS)
    # the atlas's femur_left mask lies on the patient's right while its kidney and liver labels
    # are correct, i.e. the femur labels follow the array, not the patient.
    femur = {}
    fq = []
    for key in ("femur_left", "femur_right"):
        if key in g and g[key].sum() * vmm3 >= 3000.0:
            fq.append(patient_of(_largest_cc(g[key])))
    if len(fq) == 2:
        fq.sort(key=lambda q: q[:, 0].mean())                 # larger L coordinate = patient left
        sides = (("R", fq[0]), ("L", fq[1]))
    elif len(fq) == 1:
        body_mid = float(patient_of(body)[::50, 0].mean()) if body.any() else 0.0
        sides = ((("L" if fq[0][:, 0].mean() > body_mid else "R"), fq[0]),)
    else:
        sides = ()
    for side, q in sides:
        top = q[:, 2].max()
        head = q[q[:, 2] >= top - 20.0].mean(0)              # upper head, clear of the trochanter
        visible = float(top - q[:, 2].min())
        # Shaft axis = the centre line of the SUBTROCHANTERIC cross-sections (>= 50 mm below the
        # head top), fitted slab by slab. A PCA of the voxels was tried first and failed on short
        # shafts: with ~36 mm of femur below the trochanters the bone is about as wide as it is
        # long, the principal axis came out transverse, and the stem was drawn lying across the
        # pelvis. Tilt limits are per plane: within 20 degrees of the body axis in the coronal
        # plane, but up to 45 in the sagittal, because patients are scanned with a cushion under
        # the knees -- measured on the atlas, the shaft runs 27-33 degrees ANTERIOR going down on
        # most volumes, and a single 20-degree cone rejected them all.
        shaft = q[q[:, 2] <= top - 50.0]
        lateral = 1.0 if side == "L" else -1.0                 # toward the patient's own side
        axis, p0, has_shaft = None, None, False
        if len(shaft) >= 200 and float(np.ptp(shaft[:, 2])) >= 15.0:
            bins = np.floor((shaft[:, 2] - shaft[:, 2].min()) / 3.0).astype(int)
            cents = np.array([shaft[bins == k].mean(0) for k in np.unique(bins)
                              if (bins == k).sum() >= 20])
            if len(cents) >= 4:
                k_l, b_l = np.polyfit(cents[:, 2], cents[:, 0], 1)
                k_p, b_p = np.polyfit(cents[:, 2], cents[:, 1], 1)
                cand = _unit(np.array([-k_l, -k_p, -1.0]))      # toward decreasing S
                coronal = math.degrees(math.atan2(abs(float(cand[0])), abs(float(cand[2]))))
                sagittal = math.degrees(math.atan2(abs(float(cand[1])), abs(float(cand[2]))))
                if coronal <= 20.0 and sagittal <= 45.0:
                    s0 = top - 30.0
                    axis, has_shaft = cand, True
                    p0 = np.array([k_l * s0 + b_l, k_p * s0 + b_p, s0])
        if axis is None:
            # too little shaft in the field: anatomical default, down and slightly medial
            axis = _unit(np.array([-0.14 * lateral, 0.0, -1.0]))
            if len(shaft) >= 50:
                c = shaft.mean(0)
                p0 = c + axis * ((top - 30.0 - c[2]) / axis[2])
            else:
                p0 = head + np.array([12.0 * lateral, 0.0, -30.0])
        femur[side] = {"head": _r(head), "p0": _r(p0), "axis": _r(axis, 4),
                       "visible_mm": round(visible, 1), "shaft": has_shaft}
    if femur:
        rec["femur"] = femur

    excl_keys = ("bladder", "rectum", "prostate", "colon", "intestine", "femur_left", "femur_right",
                 "kidney_left", "kidney_right", "liver", "gall_bladder", "common_bile_duct",
                 "stomach", "duodenum", "pancreas", "spleen", "aorta", "postcava")
    excl = np.zeros_like(vol, dtype=bool)
    for k in excl_keys:
        if k in g:
            excl |= g[k]
    excl = ndi.binary_dilation(excl, iterations=1)
    # clips sit in fat / connective tissue: not air, not inside an organ, and clear of bone by 5 mm
    # (a 6-14 mm clip at a random angle otherwise pokes into the pelvic sidewall)
    bonemask = (vol >= soft + 0.5 * (bone - soft)) | fem
    clear_of_bone = ndi.distance_transform_edt(~bonemask, sampling=fr.spacing) >= 5.0
    tissue = (vol > air_thr) & ~bonemask & clear_of_bone & deep & ~excl

    # ---- pelvic cavity: soft tissue beside the bladder / rectum / prostate, inside the bony pelvis
    # Only with a segmented bladder AND both femurs: the femurs pin the level to the true pelvis, and
    # without a bladder mask an unsegmented bladder is indistinguishable from "soft tissue" -- on
    # one review volume that put candidate clip sites inside the bladder lumen.
    organs = np.zeros_like(vol, dtype=bool)
    for k in ("bladder", "rectum", "prostate"):
        if k in g:
            organs |= _largest_cc(g[k])
    bladder_ml = _largest_cc(g["bladder"]).sum() * vmm3 / 1000.0 if "bladder" in g else 0.0
    if bladder_ml >= 10.0 and len(femur) == 2:
        dist = ndi.distance_transform_edt(~organs, sampling=fr.spacing)
        shell = (dist >= 6.0) & (dist <= 25.0)
        cand = shell & tissue
        qd = None
        if len(femur) == 2:
            hl, hr = np.array(femur["L"]["head"]), np.array(femur["R"]["head"])
            top_s = max(hl[2], hr[2])
            mid_l, half = 0.5 * (hl[0] + hr[0]), 0.5 * abs(hl[0] - hr[0]) - 15.0
            qd = (top_s - 15.0, top_s + 70.0, mid_l, half)
        idx = np.argwhere(cand)
        if len(idx):
            q = fr.patient(idx.astype(np.float64))
            ok = ((q[:, 2] >= qd[0]) & (q[:, 2] <= qd[1]) & (np.abs(q[:, 0] - qd[2]) <= qd[3]))
            sel = np.zeros_like(cand)
            sel[tuple(idx[ok].T)] = True
            pts = _sample_points(sel, fr, 96, seed)
            if len(pts) >= 12:
                rec["pelvic_sites"] = pts

    # ---- right upper quadrant: cystic-duct clips, only where the gallbladder is gone
    gb_ml = g["gall_bladder"].sum() * vmm3 / 1000.0 if "gall_bladder" in g else 0.0
    if gb_ml < 1.5 and "liver" in g and "common_bile_duct" in g:
        cbd = _largest_cc(g["common_bile_duct"])
        qc = patient_of(cbd)
        if len(qc) >= 30:
            idx = np.argwhere(cbd)
            hi = qc[:, 2] >= np.median(qc[:, 2])
            upper = np.zeros_like(cbd)
            upper[tuple(idx[hi].T)] = True
            d_cbd = ndi.distance_transform_edt(~upper, sampling=fr.spacing)
            d_liv = ndi.distance_transform_edt(~g["liver"], sampling=fr.spacing)
            cand = tissue & (d_cbd >= 3.0) & (d_cbd <= 15.0) & (d_liv <= 12.0)
            pts = _sample_points(cand, fr, 96, seed + 1)
            if len(pts) >= 12:
                rec["ruq_sites"] = pts

    # ---- lumbar vertebrae from density, behind the aorta (no vertebra masks in this atlas)
    if "aorta" in g:
        aorta = _largest_cc(g["aorta"])
        vessels = ndi.binary_dilation(aorta | g.get("postcava", np.zeros_like(aorta)), iterations=2)
        lungs = g.get("lung_left", np.zeros_like(aorta)) | g.get("lung_right", np.zeros_like(aorta))
        lung_floor = patient_of(lungs)[:, 2].min() if lungs.any() else -1e9
        hip_top = max((f["head"][2] for f in femur.values()), default=-1e9)
        bone_thr = soft + 0.35 * (bone - soft)
        levels, last_s = [], None
        n_s = vol.shape[a_s]
        order = range(n_s) if s_s > 0 else range(n_s - 1, -1, -1)    # superior -> inferior scan
        for s in reversed(list(order)):
            sl = [slice(None)] * 3
            sl[a_s] = s
            sl = tuple(sl)
            a2 = aorta[sl]
            if a2.sum() < 8:
                continue
            idx2 = np.argwhere(a2)
            full = np.zeros((len(idx2), 3))
            full[:, [i for i in range(3) if i != a_s]] = idx2
            full[:, a_s] = s
            qa = fr.patient(full)
            s_mm = float(qa[0, 2])
            if s_mm > lung_floor - 10.0 or s_mm < hip_top + 40.0:
                continue
            if last_s is not None and abs(s_mm - last_s) < 18.0:
                continue
            ac = qa.mean(0)
            plane = vol[sl]
            ii = np.argwhere(np.ones_like(plane, dtype=bool))
            fullp = np.zeros((len(ii), 3))
            fullp[:, [i for i in range(3) if i != a_s]] = ii
            fullp[:, a_s] = s
            qp = fr.patient(fullp).reshape(*plane.shape, 3)
            # wide enough to hold the WHOLE arch: the aorta sits left of the midline, and a window
            # ending 20 mm to its left cut the left lamina, opened the canal ring, and made the
            # detector take some other hole for the canal
            region = ((qp[..., 1] >= ac[1] + 5.0) & (qp[..., 1] <= ac[1] + 100.0)
                      & (qp[..., 0] >= ac[0] - 65.0) & (qp[..., 0] <= ac[0] + 45.0))
            bone2 = (plane >= bone_thr) & region & ~vessels[sl]
            lab2, n2 = ndi.label(bone2)
            if n2 == 0:
                continue
            sizes = np.bincount(lab2.ravel())
            sizes[0] = 0
            vert = lab2 == int(sizes.argmax())
            px_mm2 = float(np.prod([fr.spacing[i] for i in range(3) if i != a_s]))
            if vert.sum() * px_mm2 < 400.0:
                continue
            holes = ndi.binary_fill_holes(vert) & ~vert
            hl, nh = ndi.label(holes)
            canal = None
            for h in range(1, nh + 1):
                hm = hl == h
                area = hm.sum() * px_mm2
                if 60.0 <= area <= 500.0:
                    qh = qp[hm].mean(0)
                    if canal is None or qh[1] > canal[1]:
                        canal = qh
            if canal is None:
                continue
            qv = qp[vert]
            lv = vertebra_level(qv, qp[(hl > 0) & (np.linalg.norm(qp - canal, axis=-1) < 12.0)],
                                f"lumbar@{s_mm:.0f}", max_lateral_mm=28.0)
            if lv:
                levels.append(lv)
                last_s = s_mm
            if len(levels) >= 6:
                break
        if levels:
            rec["vertebrae"] = levels
    return rec


__all__ = ["ANATOMY_DIR", "ATLAS_MASKS", "AnatomyIndex", "DEFAULT_ANATOMY_FILES", "GRID",
           "PatientFrame", "anatomy_key", "aortic_root", "atlas_record", "ctrate_record",
           "frame_from_affine", "npy_affine", "parse_record", "src_to_npy", "vein_path",
           "vertebra_level"]
