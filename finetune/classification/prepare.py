"""Build the cache of a classification task (CPU only, resumable per scan; finetune/classification/tasks.py).

    python -m finetune.classification.prepare --task adni --adni-root <ADNI_Nifti_QC_N4> [--workers 48]
    python -m finetune.classification.prepare --task adni_cn_ad                 (from the adni cache)
    python -m finetune.classification.prepare --task ccii --ccii-splits <dir of the HKBU Clean-CC-CCII split files>
    python -m finetune.classification.prepare --task inspect | lidc
    python -m finetune.classification.prepare --adni-manifest --adni-root <...> --image-table <csv> --split-csv <csv>

Every cache: (1, S^3) volumes at 2 mm in RAS order, 0 = background / air, stored with per-scan p0.5 / p99.5 (the
trainer scales them to [0, 1] as in Cube's pretraining).
  adni     N4-corrected T1 (ADNI_Nifti_QC_N4), canonical RAS, 2 mm by area averaging, head mask (Otsu of the Gaussian-
           smoothed volume, closing, largest component, holes filled, dilated 2 voxels), the head box in 128^3 (centred
           along R / A; along S the top of the head kept when taller), float16 / p99.95. Split and labels:
           finetune/data/adni3_manifest_{train,val,test}.json (one baseline scan per subject; --adni-manifest).
  ccii     axial 8-bit lung-window slices without geometry: ASSUMED field of view 350 mm in-plane, 300 mm stack,
           radiological display (R = column reversed, A = row reversed), slice order as stored; 2 mm by area
           averaging, body mask (Otsu, opening, largest component, holes filled, dilated), the body box centred in 160^3.
  inspect  datasets/npy256/ct/INSPECT/CTPA (256^3, per-scan [-1024 HU, p99.5] -> [0, 1]); orientation assumed LAS,
           in-plane spacing from the series whose slice count matches, z from its slice thickness (stack clamped to
           200-450 mm); then as ccii.
  lidc     XML reads grouped into nodules (outline distance <= max(pixel, 1 mm) or one centroid inside the other's box,
           re-split while a reader appears twice); HU floored at -1024, whole-scan p0.5 / p99.5 -> [0, 1], Gaussian
           anti-aliasing then trilinear sampling of a 64^3 RAS box (128 mm) on the nodule centre; >= 3 readers, median
           rating < 3 benign / > 3 malignant (3 left out); patient-level seeded split 70 / 10 / 20.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
from scipy import ndimage

from finetune.common import REPO, atomic_json, atomic_npy, object_sha256
from cube.data.inspect_geometry import MATRIX, META as INSPECT_META, ZDEPTH as INSPECT_ZDEPTH, geometry

from .tasks import TASKS, Task, cache_dir

SPACING = 2.0
ADNI_MANIFEST = REPO / "finetune/data/adni3_manifest"


def run_cases(fn, jobs, workers, label):
    out, done = {}, 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, *job): i for i, job in enumerate(jobs)}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
            done += 1
            if done % 200 == 0 or done == len(jobs):
                print(f"[prepare] {label} {done}/{len(jobs)}", flush=True)
    return [out[i] for i in range(len(jobs))]


def write_dataset(task: Task, out: Path, splits: dict, labels: dict, **info) -> None:
    ids = sum(splits.values(), [])
    if len(ids) != len(set(ids)):
        raise ValueError("cases repeat across splits")
    d = {"task": task.name, "splits": splits, "labels": labels, "classes": list(task.classes), "spacing_mm": SPACING,
         "size": task.size, "flip_axes": list(task.flip_axes), "modality": task.modality, "version": 1, **info}
    d["fingerprint"] = object_sha256({k: v for k, v in d.items() if k not in ("notes", "summary")})
    atomic_json(out / "dataset.json", d)
    atomic_json(out / "READY.json", {"fingerprint": d["fingerprint"], "cases": len(ids)})
    print(f"[prepare] READY {out}: " + ", ".join(f"{s} {len(v)}" for s, v in splits.items()), flush=True)


def area_resample(a: np.ndarray, zooms) -> np.ndarray:
    """Area averaging (box filter over the source voxels) to 2 mm: size round(n x zoom / 2)."""
    import torch
    import torch.nn.functional as F
    size = [max(1, int(round(n * z / SPACING))) for n, z in zip(a.shape, zooms)]
    with torch.no_grad():
        t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
        return F.interpolate(t, size=size, mode="area")[0, 0].numpy()


def otsu(v: np.ndarray) -> float:
    hist, edges = np.histogram(v, bins=256)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1)
    m1 = ((hist * mids).sum() - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    return float(mids[int(np.argmax(w0 * w1 * (m0 - m1) ** 2))])


def body_mask(a: np.ndarray) -> np.ndarray:
    s = ndimage.gaussian_filter(a, 1.0)
    m = ndimage.binary_opening(s > otsu(s), iterations=1)
    lab, n = ndimage.label(m)
    if n == 0:
        raise ValueError("empty body mask")
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = np.stack([ndimage.binary_fill_holes(m[:, :, k]) for k in range(m.shape[2])], axis=2)
    return ndimage.binary_dilation(m, iterations=2)


def place_centred(a: np.ndarray, mask: np.ndarray, size: int):
    """The mask's box centred in a size^3 grid (cut symmetrically where larger) -> volume, body mask, box, cut axes."""
    nz = np.argwhere(mask)
    lo, hi = nz.min(0), nz.max(0) + 1
    out = np.zeros((size,) * 3, dtype=np.float32)
    src, dst = [], []
    for ax in range(3):
        n = int(hi[ax] - lo[ax])
        if n > size:
            s0 = int(lo[ax]) + (n - size) // 2
            src.append(slice(s0, s0 + size))
            dst.append(slice(0, size))
        else:
            d0 = (size - n) // 2
            src.append(slice(int(lo[ax]), int(hi[ax])))
            dst.append(slice(d0, d0 + n))
    out[tuple(dst)] = a[tuple(src)]
    body = np.zeros((size,) * 3, dtype=bool)
    body[tuple(dst)] = mask[tuple(src)]
    return out, body, lo, hi, [ax for ax in range(3) if hi[ax] - lo[ax] > size]


def percentiles(vol: np.ndarray) -> list:
    return [[float(np.percentile(vol, 0.5)), float(np.percentile(vol, 99.5))]]


# ---------------------------------------------------------------------------------------------------- ADNI
GROUP_TO_CLS = {"CN": "CN", "MCI": "MCI", "EMCI": "MCI", "LMCI": "MCI", "AD": "AD"}
ADNI_LABELS = {"CN": 0, "MCI": 1, "AD": 2}


def baseline_visits(ptid: str) -> set[str]:
    """Visit codes of the baseline MRI of the phase the subject enrolled in (RID = last field of the PTID)."""
    rid = int(ptid.split("_")[-1])
    if rid < 2000:
        return {"sc", "bl"}                     # ADNI1
    if rid < 4000:
        return {"scmri", "bl"}                  # ADNI-GO
    if rid < 6000:
        return {"v02", "v03", "bl"}             # ADNI2 (v02 = screening MRI)
    return {"init", "sc", "bl"}                 # ADNI3


def adni_manifest(root: Path, image_table: Path, split_csv: Path, out_prefix: Path, val_frac=0.1, seed=42) -> None:
    """One baseline scan per subject (the table's Group is the enrollment group, valid at baseline only): the
    subject's baseline-visit scans, earliest acquisition date, ties -> lower ImageID; subjects without one are left
    out. Labels CN 0, MCI / EMCI / LMCI 1, AD 2 (SMC left out). Split by subject: test = the split file's test
    subjects (+ a seeded 20 % per class of unlisted ones), val = val_frac of the rest per class, seeded."""
    imgs = {}
    for sub in ("train", "test"):
        for p in sorted((root / sub).glob("I*_T1_N4.nii.gz")):
            iid = re.match(r"(I\d+)_", p.name).group(1)
            if iid in imgs:
                raise SystemExit(f"ImageID {iid} appears twice ({imgs[iid]} and {p})")
            imgs[iid] = p
    table = {r["Image Data ID"].strip(): r for r in csv.DictReader(open(image_table, newline=""))}
    split_of = {}
    for r in csv.DictReader(open(split_csv, newline="")):
        if split_of.setdefault(r["PTID"], r["split"].strip()) != r["split"].strip():
            raise SystemExit(f"subject {r['PTID']} is in two splits of {split_csv}")
    recs, dropped = [], Counter()
    for iid, p in sorted(imgs.items(), key=lambda kv: int(kv[0][1:])):
        r = table.get(iid)
        if r is None or r["Group"].strip() not in GROUP_TO_CLS:
            dropped["no table row" if r is None else f"group {r['Group'].strip()}"] += 1
            continue
        cls = GROUP_TO_CLS[r["Group"].strip()]
        recs.append({"image": str(p), "label": ADNI_LABELS[cls], "cls": cls, "group": r["Group"].strip(),
                     "ptid": r["PTID"].strip(), "image_id": iid, "visit": r["Visit"].strip(), "sex": r["Sex"].strip(),
                     "age": r["Age"].strip(), "acq_date": r["Acq Date"].strip(), "modality": "mr"})
    by_subj = defaultdict(list)
    for r in recs:
        by_subj[r["ptid"]].append(r)
    if any(len({r["cls"] for r in rs}) > 1 for rs in by_subj.values()):
        raise SystemExit("a subject changes class between visits: the Group column is not the enrollment group")
    acq = lambda s: date(int(s.split("/")[2]), int(s.split("/")[0]), int(s.split("/")[1]))
    picked = {}
    for s, rs in by_subj.items():
        cand = [r for r in rs if r["visit"].lower() in baseline_visits(s)]
        if cand:
            picked[s] = [min(cand, key=lambda r: (acq(r["acq_date"]), int(r["image_id"][1:])))]
    cls_of = {s: rs[0]["cls"] for s, rs in picked.items()}
    rng = random.Random(seed)
    test_s = {s for s in picked if split_of.get(s) == "test"}
    unknown = sorted(s for s in picked if s not in split_of)
    for c in ADNI_LABELS:
        pool = [s for s in unknown if cls_of[s] == c]
        rng.shuffle(pool)
        test_s |= set(pool[: round(0.2 * len(pool))])
    rest = sorted(set(picked) - test_s)
    val_s = set()
    for c in ADNI_LABELS:
        pool = sorted(s for s in rest if cls_of[s] == c)
        rng.shuffle(pool)
        val_s |= set(pool[: round(val_frac * len(pool))])
    meta = {"num_classes": 3, "task": "adni3", "visits": "baseline", "label_map": ADNI_LABELS, "source_root": str(root),
            "dropped": dict(dropped)}
    for name, ss in (("train", set(rest) - val_s), ("val", val_s), ("test", test_s)):
        rows = [r for s in sorted(ss) for r in picked[s]]
        atomic_json(Path(f"{out_prefix}_{name}.json"), dict(meta, split=name, n=len(rows), records=rows))
        print(f"[adni] {name}: {len(rows)} scans {dict(Counter(r['cls'] for r in rows))}", flush=True)


def head_mask(a: np.ndarray) -> np.ndarray:
    s = ndimage.gaussian_filter(a, 1.0)
    m = s > otsu(s[s > np.percentile(s, 1)])
    m = ndimage.binary_closing(m, iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        raise ValueError("empty head mask")
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    m = np.stack([ndimage.binary_fill_holes(m[:, :, k]) for k in range(m.shape[2])], axis=2)
    m = ndimage.binary_fill_holes(m)
    return ndimage.binary_dilation(m, iterations=2)


def place_head(a: np.ndarray, mask: np.ndarray, size: int):
    """The head box in a size^3 grid: centred along R and A; along S the top of the head kept when it is taller."""
    nz = np.argwhere(mask)
    lo, hi = nz.min(0), nz.max(0) + 1
    out = np.zeros((size,) * 3, dtype=np.float32)
    src, dst = [], []
    for ax in range(3):
        n = int(hi[ax] - lo[ax])
        if n > size:
            s0 = int(hi[ax]) - size if ax == 2 else int(lo[ax]) + (n - size) // 2
            src.append(slice(s0, s0 + size))
            dst.append(slice(0, size))
        else:
            d0 = (size - n) // 2
            src.append(slice(int(lo[ax]), int(hi[ax])))
            dst.append(slice(d0, d0 + n))
    out[tuple(dst)] = (a * mask)[tuple(src)]
    return out, lo, hi


def adni_case(rec: dict, image: str, out_root: str, size: int) -> dict:
    import nibabel as nib
    cid = rec["image_id"]
    folder = Path(out_root) / "cases" / cid
    if (folder / "meta.json").exists():
        return json.loads((folder / "meta.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    img = nib.as_closest_canonical(nib.load(image))
    if nib.aff2axcodes(img.affine) != ("R", "A", "S"):
        raise ValueError(f"{cid}: not RAS after canonicalisation")
    zooms = [float(z) for z in img.header.get_zooms()[:3]]
    raw = np.asarray(img.dataobj, dtype=np.float32)
    if raw.ndim != 3 or not np.isfinite(raw).all():
        raise ValueError(f"{cid}: shape {raw.shape} / non-finite values")
    a = np.maximum(area_resample(raw, zooms), 0.0)
    mask = head_mask(a)
    vol, lo, hi = place_head(a, mask, size)
    scale = max(float(np.percentile(vol, 99.95)), 1.0)
    atomic_npy(folder / "image.npy", (vol / scale)[None].astype(np.float16))
    meta = {"case": cid, "label": int(rec["label"]), "ptid": rec["ptid"], "native_shape": list(raw.shape),
            "native_zooms": zooms, "head_box_lo": lo.tolist(), "head_box_hi": hi.tolist(),
            "cropped_axes": [ax for ax in range(3) if hi[ax] - lo[ax] > size], "head_voxels": int(mask.sum()),
            "percentiles": percentiles(vol), "image_scale": [scale], "shape": [size] * 3}
    atomic_json(folder / "meta.json", meta)
    return meta


def adni(task: Task, out: Path, workers: int, limit: int, adni_root: Path | None = None, **_):
    if adni_root is None:
        raise SystemExit("--adni-root: the ADNI_Nifti_QC_N4 folder")
    splits, records, images = {}, {}, {}
    for s in ("train", "val", "test"):
        d = json.loads(Path(f"{ADNI_MANIFEST}_{s}.json").read_text())
        recs = d["records"][:limit] if limit else d["records"]
        splits[s] = [r["image_id"] for r in recs]
        for r in recs:
            records[r["image_id"]] = r
            images[r["image_id"]] = str(adni_root / Path(r["image"]).relative_to(d["source_root"]))
    subj = {s: {records[c]["ptid"] for c in v} for s, v in splits.items()}
    if subj["train"] & subj["test"] or subj["train"] & subj["val"] or subj["val"] & subj["test"]:
        raise ValueError("subjects overlap across splits")
    ids = sum(splits.values(), [])
    metas = run_cases(adni_case, [(records[c], images[c], str(out), task.size) for c in ids], workers, task.name)
    write_dataset(task, out, splits, {c: int(records[c]["label"]) for c in ids},
                  summary={"scans_with_cropped_axis": sum(bool(m["cropped_axes"]) for m in metas)},
                  notes="finetune/data/adni3_manifest_{train,val,test}.json")


def adni_cn_ad(task: Task, out: Path, workers: int, limit: int, **_):
    src = cache_dir(TASKS["adni"])
    d = json.loads((src / "dataset.json").read_text())
    old = {name: i for i, name in enumerate(d["classes"])}
    remap = {old[name]: i for i, name in enumerate(task.classes)}
    labels = {c: remap[v] for c, v in d["labels"].items() if v in remap}
    splits = {s: [c for c in cases if c in labels] for s, cases in d["splits"].items()}
    if not (out / "cases").exists():
        os.symlink(os.path.relpath(src.resolve() / "cases", out.resolve()), out / "cases")
    used = sum(splits.values(), [])
    write_dataset(task, out, splits, {c: labels[c] for c in used}, subset_of={"cache": src.name,
                                                                               "fingerprint": d["fingerprint"]})


# ---------------------------------------------------------------------------------------------------- CC-CCII
CCII_LABELS = {"Normal": 0, "CP": 1, "NCP": 2}
CCII_SPLIT_FILES = {"train": ("ct_train_minus_val.json", "ct_train_part.json"),
                    "val": ("ct_val_from_train.json", "ct_val_part.json"), "test": ("ct_test.json",)}
FOV_MM, Z_MM = 350.0, 300.0


def ccii_case(item, raw_root: str, out_root: str, size: int) -> dict:
    import torch
    import torch.nn.functional as F
    from PIL import Image
    cls, pid, sid, slices = item
    cid = f"p{pid}-s{sid}"
    folder = Path(out_root) / "cases" / cid
    if (folder / "meta.json").exists():
        return json.loads((folder / "meta.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    src = Path(raw_root) / cls / pid / sid
    by_stem = {}                # the release stores some listed .png slices as .jpg / .bmp / ...
    for f in os.listdir(src):
        if Path(f).suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            by_stem.setdefault(Path(f).stem, f)
    resolved = {s: s if (src / s).exists() else by_stem.get(Path(s).stem) for s in slices}
    present = [resolved[s] for s in slices if resolved[s]]
    if len(present) < 2:
        raise ValueError(f"{cid}: only {len(present)} of {len(slices)} listed slices exist")
    imgs = [np.asarray(Image.open(src / s).convert("L"), dtype=np.uint8) for s in present]
    if len({im.shape for im in imgs}) != 1:
        raise ValueError(f"{cid}: slice shapes differ")
    h, w = imgs[0].shape
    ras = np.ascontiguousarray(np.stack(imgs).transpose(2, 1, 0)[::-1, ::-1, :])   # (R, A, S as stored)
    zooms = (FOV_MM / w, FOV_MM / h, Z_MM / len(present))
    size2 = [max(1, int(round(n * z / SPACING))) for n, z in zip(ras.shape, zooms)]
    with torch.no_grad():
        a = F.interpolate(torch.from_numpy(ras.astype(np.float32))[None, None], size=size2, mode="area")[0, 0].numpy()
    vol, _, lo, hi, cut = place_centred(a, body_mask(a), size)
    vol8 = np.clip(np.rint(vol), 0, 255).astype(np.uint8)
    atomic_npy(folder / "image.npy", vol8[None])
    meta = {"case": cid, "cls": cls, "label": CCII_LABELS[cls], "pid": pid, "scan": sid, "n_slices": len(present),
            "missing_slices": [s for s in slices if not resolved[s]], "assumed_zooms_mm": list(zooms),
            "body_box_lo": lo.tolist(), "body_box_hi": hi.tolist(), "cropped_axes": cut,
            "percentiles": percentiles(vol8), "image_scale": [1.0], "shape": [size] * 3}
    atomic_json(folder / "meta.json", meta)
    return meta


def ccii(task: Task, out: Path, workers: int, limit: int, ccii_splits: Path | None = None, **_):
    if ccii_splits is None:
        raise SystemExit("--ccii-splits: the folder of the HKBU Clean-CC-CCII split files (github.com/arthursdays/"
                         "HKBU_HPML_COVID-19, covid19_pipeline/data/ccccii)")
    splits, items = {}, {}
    for s, names in CCII_SPLIT_FILES.items():
        f = next((ccii_splits / n for n in names if (ccii_splits / n).exists()), None)
        if f is None:
            raise FileNotFoundError(f"{ccii_splits}: none of {names}")
        recs = [(cls, str(pid), str(sid), list(sl)) for cls, pats in json.loads(f.read_text()).items()
                for pid, scans in pats.items() for sid, sl in scans.items()]
        recs = recs[:limit] if limit else recs
        splits[s] = sorted(f"p{p}-s{q}" for _, p, q, _ in recs)
        items.update({f"p{p}-s{q}": (c, p, q, sl) for c, p, q, sl in recs})
    pids = {s: {items[c][1] for c in v} for s, v in splits.items()}
    if pids["train"] & pids["val"] or pids["train"] & pids["test"] or pids["val"] & pids["test"]:
        raise ValueError("patients overlap across splits")
    ids = sum(splits.values(), [])
    raw = str(REPO / "datasets/CC-CCII_original/raw")
    run_cases(ccii_case, [(items[c], raw, str(out), task.size) for c in ids], workers, task.name)
    write_dataset(task, out, splits, {c: CCII_LABELS[items[c][0]] for c in ids},
                  notes=f"ASSUMED geometry: in-plane field of view {FOV_MM} mm, stack {Z_MM} mm, radiological display; "
                        "split = HKBU Clean-CC-CCII train / val parts and test")


# ---------------------------------------------------------------------------------------------------- INSPECT
INSPECT_NPY = REPO / "datasets/npy256/ct/INSPECT/CTPA"


def inspect_case(item, out_root: str, size: int) -> dict:
    import torch
    import torch.nn.functional as F
    from cube.data.volume_preprocessing import load_bfloat16_npy
    cid, label, ps, zext, gsrc = item
    folder = Path(out_root) / "cases" / cid
    if (folder / "meta.json").exists():
        return json.loads((folder / "meta.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    v = load_bfloat16_npy(INSPECT_NPY / f"{cid}.npy.zst").float().squeeze()     # (Z, X = L, Y = A) in [0, 1]
    if tuple(v.shape) != (256, 256, 256):
        raise ValueError(f"{cid}: shape {tuple(v.shape)}")
    ras = v.permute(1, 2, 0).flip(0)                                           # (R, A, S)
    zooms = (MATRIX * ps / 256, MATRIX * ps / 256, zext / 256)
    size2 = [max(1, int(round(256 * z / SPACING))) for z in zooms]
    with torch.no_grad():
        a = F.interpolate(ras[None, None].contiguous(), size=size2, mode="area")[0, 0].numpy()
    vol, body, lo, hi, cut = place_centred(a, body_mask(a), size)
    vol8 = np.clip(np.rint(vol * 255), 0, 255).astype(np.uint8)
    lung = (vol8 < 90) & body                     # the right lung is the larger: a correct L / R gives > 0.5 here
    atomic_npy(folder / "image.npy", vol8[None])
    meta = {"case": cid, "label": label, "zooms_mm": list(zooms), "geometry_source": gsrc,
            "body_box_lo": lo.tolist(), "body_box_hi": hi.tolist(), "cropped_axes": cut,
            "percentiles": percentiles(vol8), "image_scale": [1.0],
            "lung_right_share": float(lung[size // 2:].sum() / max(1, lung.sum())), "shape": [size] * 3}
    atomic_json(folder / "meta.json", meta)
    return meta


def inspect(task: Task, out: Path, workers: int, limit: int, **_):
    labels_tsv = {r["impression_id"]: r for r in csv.DictReader(open(INSPECT_META / "labels_20250611.tsv"),
                                                                 delimiter="\t")}
    image_of = {r["impression_id"]: r["image_id"]
                for r in csv.DictReader(open(INSPECT_META / "study_mapping_20250611.tsv"), delimiter="\t")}
    rows = defaultdict(list)
    for r in csv.DictReader(open(INSPECT_META / "series_metadata_20250611.tsv"), delimiter="\t"):
        rows[r["image_id"]].append(r)
    zdepth = json.loads(INSPECT_ZDEPTH.read_text())
    splits, items, person, skipped = {"train": [], "val": [], "test": []}, {}, {}, Counter()
    for r in csv.DictReader(open(INSPECT_META / "splits_20250611.tsv"), delimiter="\t"):
        imp, s = r["impression_id"], {"valid": "val"}.get(r["split"], r["split"])
        cid, lab = image_of.get(imp), labels_tsv.get(imp, {}).get("pe_positive")
        if lab not in ("0", "1"):
            skipped["no_label"] += 1
            continue
        if not cid or not (INSPECT_NPY / f"{cid}.npy.zst").exists():
            skipped["no_volume"] += 1
            continue
        if limit and len(splits[s]) >= limit:
            continue
        ps, zext, gsrc = geometry(rows.get(cid, []), zdepth.get(cid))
        splits[s].append(cid)
        items[cid] = (cid, int(lab), ps, zext, gsrc)
        person[cid] = (r["person_id"], s)
    splits = {s: sorted(v) for s, v in splits.items()}
    by_split = defaultdict(set)
    for pid, s in person.values():
        by_split[s].add(pid)
    if by_split["train"] & by_split["val"] or by_split["train"] & by_split["test"] or by_split["val"] & by_split["test"]:
        raise ValueError("patients overlap across splits")
    ids = sum(splits.values(), [])
    metas = run_cases(inspect_case, [(items[c], str(out), task.size) for c in ids], workers, task.name)
    write_dataset(task, out, splits, {c: items[c][1] for c in ids},
                  summary={"skipped": dict(skipped), "geometry_source": dict(Counter(m["geometry_source"] for m in metas)),
                           "lung_right_share_median": float(np.median([m["lung_right_share"] for m in metas]))},
                  notes="APPROXIMATE geometry from the 256^3 npy (orientation assumed LAS, in-plane spacing of the "
                        "z-depth-matched series, z = its slice thickness, stack clamped to 200-450 mm); labels "
                        "labels_20250611.tsv pe_positive; split splits_20250611.tsv")


# ---------------------------------------------------------------------------------------------------- LIDC-IDRI
LIDC_ROOT = REPO / "datasets/LIDC-IDRI"
NS = "{http://www.nih.gov}"
MIN_READERS = 3


def parse_xml(raw: bytes):
    """-> (series uid, [annotation]) of a CT read message, else None."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return None
    if not root.tag.endswith("LidcReadMessage"):
        return None
    uid = root.findtext(f"{NS}ResponseHeader/{NS}SeriesInstanceUid")
    if not uid:
        return None
    anns = []
    for s, sess in enumerate(root.findall(f"{NS}readingSession")):
        for nod in sess.findall(f"{NS}unblindedReadNodule"):
            mal = nod.findtext(f"{NS}characteristics/{NS}malignancy")
            if mal is None or not mal.strip().isdigit():
                continue                                    # nodules < 3 mm carry no characteristics
            rois = []
            for roi in nod.findall(f"{NS}roi"):
                if (roi.findtext(f"{NS}inclusion") or "TRUE").strip().upper() != "TRUE":
                    continue
                pts = [(float(e.findtext(f"{NS}xCoord")), float(e.findtext(f"{NS}yCoord")))
                       for e in roi.findall(f"{NS}edgeMap")]
                if pts:
                    rois.append({"z": float(roi.findtext(f"{NS}imageZposition")),
                                 "sop": (roi.findtext(f"{NS}imageSOP_UID") or "").strip(), "pts": pts})
            if rois:
                anns.append({"session": s, "nodule_id": (nod.findtext(f"{NS}noduleID") or "").strip(),
                             "malignancy": int(mal), "rois": rois})
    return uid, anns


def load_annotations():
    """series uid -> annotations; a resubmitted correction replaces the original read of its series."""
    by_uid = {}
    with zipfile.ZipFile(LIDC_ROOT / "meta/tcia/LIDC-XML-only.zip") as z:
        names = sorted(n for n in z.namelist() if n.endswith(".xml"))
        names.sort(key=lambda n: "resubmitted" in n)
        for n in names:
            r = parse_xml(z.read(n))
            if r is not None:
                by_uid[r[0]] = r[1]
    return by_uid


def polygon_voxels(pts, rows, cols):
    from skimage.draw import polygon
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    rr, cc = polygon(ys, xs, shape=(rows, cols))
    if rr.size == 0:                                          # a degenerate outline: its points
        rr, cc = np.clip(ys.astype(int), 0, rows - 1), np.clip(xs.astype(int), 0, cols - 1)
    return rr, cc


def cluster(anns, tol0):
    """Group annotations ('pts' (N, 3) mm, 'cen', 'bbox', 'session') into nodules."""
    from scipy.spatial import cKDTree
    trees = [cKDTree(a["pts"]) for a in anns]

    def inside(c, bb):
        return bool(np.all(c >= bb[0] - 1e-6) and np.all(c <= bb[1] + 1e-6))

    def groups(idx, tol, use_bbox):
        parent = {i: i for i in idx}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a_ in range(len(idx)):
            for b_ in range(a_ + 1, len(idx)):
                i, j = idx[a_], idx[b_]
                join = bool(np.isfinite(trees[i].query(anns[j]["pts"], k=1, distance_upper_bound=tol)[0]).any())
                if not join and use_bbox:
                    join = inside(anns[i]["cen"], anns[j]["bbox"]) or inside(anns[j]["cen"], anns[i]["bbox"])
                if join:
                    parent[find(i)] = find(j)
        out = defaultdict(list)
        for i in idx:
            out[find(i)].append(i)
        return list(out.values())

    def one_per_reader(g):
        s = [anns[i]["session"] for i in g]
        return len(s) == len(set(s))
    result, todo = [], [(g, tol0, True) for g in groups(list(range(len(anns))), tol0, True)]
    while todo:
        g, tol, use_bbox = todo.pop()
        if one_per_reader(g) or len(g) == 1 or tol < 0.1:
            result.append(g)
            continue
        todo.extend((h, tol * 0.9, False) for h in groups(g, tol * 0.9, False))
    return result


def lidc_series(item, out_root: str, size: int) -> list:
    import pydicom
    pid, sdir, uid, anns = item
    done = Path(out_root) / "series" / f"{uid}.json"
    if done.exists():
        return json.loads(done.read_text())
    slices = []
    for f in glob.glob(os.path.join(sdir, "*.dcm")):
        ds = pydicom.dcmread(f)
        if getattr(ds, "Modality", "") == "CT" and "ImagePositionPatient" in ds:
            slices.append(ds)
    if len(slices) < 2:
        raise ValueError(f"{uid}: {len(slices)} CT slices")
    slices.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    iop = np.array([float(v) for v in slices[0].ImageOrientationPatient])
    sx, sy = float(np.sign(iop[0])), float(np.sign(iop[4]))      # axial; in-plane axes may be reversed
    if np.abs(np.abs(iop) - [1, 0, 0, 0, 1, 0]).max() > 1e-3:
        raise ValueError(f"{uid}: non-axial orientation {iop.tolist()}")
    ps_r, ps_c = (float(v) for v in slices[0].PixelSpacing)
    rows, cols = int(slices[0].Rows), int(slices[0].Columns)
    ipp0 = np.array([float(v) for v in slices[0].ImagePositionPatient])
    zs = np.array([float(d.ImagePositionPatient[2]) for d in slices])
    if np.any(np.diff(zs) <= 0):                              # duplicate positions: the first of each
        keep = np.concatenate([[True], np.diff(zs) > 0])
        slices, zs = [d for d, k in zip(slices, keep) if k], zs[keep]
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
                    + float(getattr(d, "RescaleIntercept", 0)) for d in slices])   # (K, rows, cols) HU
    lo, hi = (float(v) for v in np.percentile(np.maximum(vol, -1024.0), [0.5, 99.5]))
    sop_k = {str(d.SOPInstanceUID): k for k, d in enumerate(slices)}
    dz = float(np.median(np.diff(zs)))
    proc = []                         # outlines in LPS mm: x = ipp0_x + sx col ps_c, y = ipp0_y + sy row ps_r
    for a in anns:
        pts, vox = [], []
        for r in a["rois"]:
            k = sop_k.get(r["sop"])
            z = zs[k] if k is not None else r["z"]
            pts += [(ipp0[0] + sx * x * ps_c, ipp0[1] + sy * y * ps_r, z) for x, y in r["pts"]]
            rr, cc = polygon_voxels(r["pts"], rows, cols)
            vox.append(np.stack([ipp0[0] + sx * cc * ps_c, ipp0[1] + sy * rr * ps_r, np.full(rr.size, z)], 1))
        pts, vox = np.asarray(pts, float), np.concatenate(vox)
        proc.append({**{k: a[k] for k in ("session", "nodule_id", "malignancy")}, "pts": pts,
                     "cen": vox.mean(0), "bbox": (pts.min(0), pts.max(0)), "extent_mm": (pts.max(0) - pts.min(0)).tolist()})
    groups = cluster(proc, max(ps_c, 1.0))
    sig = [max(0.0, (SPACING / s - 1.0) / 2.0) for s in (dz, ps_r, ps_c)]
    half = (size / 2) * SPACING
    out = []
    for gi, g in enumerate(sorted(groups, key=lambda g: tuple(np.mean([proc[i]["cen"] for i in g], 0)))):
        members = [proc[i] for i in g]
        cen = np.mean([m["cen"] for m in members], 0)          # LPS mm
        per_reader = defaultdict(list)
        for m in members:
            per_reader[m["session"]].append(m["malignancy"])
        ratings = [float(np.mean(v)) for _, v in sorted(per_reader.items())]
        cid = f"{pid}_{uid[-8:]}_n{gi:02d}"
        folder = Path(out_root) / "cases" / cid
        folder.mkdir(parents=True, exist_ok=True)
        # the native block around the box (+ 3 sigma), anti-aliased, then sampled on the RAS 2 mm grid
        mz = 3 * max(sig) * max(dz, ps_r, ps_c) + 4.0
        k0 = max(0, int(np.searchsorted(zs, cen[2] - half - mz)) - 1)
        k1 = min(len(zs), int(np.searchsorted(zs, cen[2] + half + mz)) + 1)
        rb = sorted(sy * (cen[1] - ipp0[1] + d) / ps_r for d in (-half - mz, half + mz))
        cb = sorted(sx * (cen[0] - ipp0[0] + d) / ps_c for d in (-half - mz, half + mz))
        r0, r1 = max(0, int(np.floor(rb[0])) - 1), min(rows, int(np.ceil(rb[1])) + 2)
        c0, c1 = max(0, int(np.floor(cb[0])) - 1), min(cols, int(np.ceil(cb[1])) + 2)
        blk = vol[k0:k1, r0:r1, c0:c1]
        if blk.size and any(s >= 0.25 for s in sig):
            blk = ndimage.gaussian_filter(blk, sigma=[s if s >= 0.25 else 0 for s in sig], mode="nearest")
        o = (np.arange(size) - (size - 1) / 2.0) * SPACING          # offsets along R, A, S
        ci = sx * ((cen[0] - o) - ipp0[0]) / ps_c - c0                 # R increases -> x (L) decreases
        ri = sy * ((cen[1] - o) - ipp0[1]) / ps_r - r0                 # A increases -> y (P) decreases
        z_s = cen[2] + o
        ki = np.where((z_s >= zs[0]) & (z_s <= zs[-1]), np.interp(z_s, zs, np.arange(len(zs))) - k0, -1e6)
        coords = np.stack(np.broadcast_arrays(ki[None, None, :], ri[None, :, None], ci[:, None, None]))
        hu = ndimage.map_coordinates(blk, coords.reshape(3, -1), order=1, mode="constant", cval=-1024.0)
        img = np.clip((np.maximum(hu, -1024.0) - lo) / max(hi - lo, 1e-6), 0.0, 1.0).reshape((size,) * 3)
        atomic_npy(folder / "image.npy", img.astype(np.float16)[None])
        meta = {"case": cid, "patient": pid, "series_uid": uid, "centre_lps_mm": cen.tolist(),
                "n_readers": len(per_reader), "ratings": ratings, "median": float(np.median(ratings)),
                "annotations": len(members), "native_spacing_mm": [dz, ps_r, ps_c], "hu_p005_p995": [lo, hi],
                "percentiles": [[0.0, 1.0]], "image_scale": [1.0], "shape": [size] * 3}
        atomic_json(folder / "meta.json", meta)
        out.append(meta)
    (Path(out_root) / "series").mkdir(exist_ok=True)
    atomic_json(done, out)
    return out


def lidc(task: Task, out: Path, workers: int, limit: int, **_):
    anns = load_annotations()
    dirs = {Path(d).name[3:]: (Path(d).parts[-3], d) for d in glob.glob(str(LIDC_ROOT / "dicom/*/*/CT_*"))}
    items = [(dirs[u][0], dirs[u][1], u, anns[u]) for u in sorted(dirs) if anns.get(u)]
    items = items[:limit] if limit else items
    metas, failed, done = [], {}, 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(lidc_series, it, str(out), task.size): it for it in items}
        for f in as_completed(futs):
            try:
                metas += f.result()
            except Exception as e:                            # noqa: BLE001 -- the series is left out, listed
                failed[futs[f][2]] = repr(e)
            done += 1
            if done % 100 == 0 or done == len(items):
                print(f"[prepare] lidc {done}/{len(items)} series, {len(metas)} nodules", flush=True)
    label = lambda m: None if m["n_readers"] < MIN_READERS or m["median"] == 3.0 else int(m["median"] > 3.0)
    labelled = {m["case"]: label(m) for m in metas}
    cases = sorted(c for c, v in labelled.items() if v is not None)
    patient = {m["case"]: m["patient"] for m in metas}
    pats = sorted({patient[c] for c in cases})
    perm = [pats[i] for i in np.random.default_rng(42).permutation(len(pats))]
    n_tr, n_va = int(round(0.7 * len(perm))), int(round(0.1 * len(perm)))
    part = {p: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, p in enumerate(perm)}
    splits = {s: sorted(c for c in cases if part[patient[c]] == s) for s in ("train", "val", "test")}
    write_dataset(task, out, splits, {c: labelled[c] for c in cases},
                  summary={"nodules_cached": len(metas), "patients": len(pats), "failed_series": failed},
                  notes=">= 3 readers, median per-reader malignancy < 3 benign / > 3 malignant (3 left out); "
                        "patient-level seeded split 70 / 10 / 20")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS))
    ap.add_argument("--out", type=Path, default=None, help="default finetune/data/cache/<task>_2mm")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N scans of each split (smoke tests)")
    ap.add_argument("--adni-root", type=Path, default=None, help="the ADNI_Nifti_QC_N4 folder ({train,test}/I*_T1_N4)")
    ap.add_argument("--ccii-splits", type=Path, default=None, help="the HKBU Clean-CC-CCII split files")
    ap.add_argument("--adni-manifest", action="store_true", help="(re)build finetune/data/adni3_manifest_*.json")
    ap.add_argument("--image-table", type=Path, help="--adni-manifest: the ADNI image table (Image Data ID, Group)")
    ap.add_argument("--split-csv", type=Path, help="--adni-manifest: subject-level split (PTID, split)")
    a = ap.parse_args()
    if a.adni_manifest:
        if not (a.adni_root and a.image_table and a.split_csv):
            ap.error("--adni-manifest needs --adni-root, --image-table and --split-csv")
        adni_manifest(a.adni_root, a.image_table, a.split_csv, ADNI_MANIFEST)
        return 0
    if not a.task:
        ap.error("--task")
    task = TASKS[a.task]
    out = a.out or cache_dir(task)
    out.mkdir(parents=True, exist_ok=True)
    {"adni": adni, "adni_cn_ad": adni_cn_ad, "ccii": ccii, "inspect": inspect, "lidc": lidc}[task.name](
        task, out, a.workers, a.limit, adni_root=a.adni_root, ccii_splits=a.ccii_splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
