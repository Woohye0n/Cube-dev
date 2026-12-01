"""Build the cache of a segmentation task (CPU only, resumable per case; finetune/segmentation/tasks.py).

    python -m finetune.segmentation.prepare --task brats21 [--spacing 2] [--workers 32] [--out DIR]

mri protocol, per case: nibabel.as_closest_canonical -> RAS, array order (R, A, S)
  brats21   flips only (BraTS is axis-aligned at 1 mm); the box of non-zero voxels over the 4 modalities + 8 voxels;
            2 mm = 2x2x2 mean pooling of the images, regions pooled and thresholded at 0.5 for training, Dice always
            on the 1 mm regions (eval_regions.npy); per channel float16 / p99.95 and the p0.5 / p99.5 of the full volume;
            up to 4,000 WT voxels for foreground-centred crops.
  manifest  (mmwhs, hippocampus, heart, amos, btcv; split = finetune/data/<manifest>_niftimanifest_{train,val,test}.json)
  and rood  resampled to <spacing> mm (image linear with the scan minimum outside, label nearest from the image grid),
            labels remapped to 0..K; float16 / max(|p0.05|, |p99.95|) and the p0.5 / p99.5 of the resampled scan; up to
            4,000 foreground voxels.
ct protocol (lits, lung, hvs; split = finetune/segmentation/splits/<task>.json): foreground statistics of the training
  cases (100,000 voxels each), RAS resampled to <spacing> mm (image linear with -1024 outside, label nearest), clipped
  to the foreground p0.5 / p99.5 and z-scored with its mean / std (float32); the native label for native-grid Dice; up
  to 10,000 voxels per foreground class.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output

from finetune.common import REPO, atomic_json, atomic_npy, object_sha256

from .tasks import TASKS, Task, cache_dir

SPLITS = Path(__file__).parent / "splits"
MANIFESTS = REPO / "finetune/data"
LABEL_FIX = {421: 420}       # MM-WHS mr_1010: a stray label 421 next to the left atrium (420)


def resolve(path: str) -> str:
    """A manifest path, re-rooted at this repository's datasets/ when the recorded location does not exist."""
    p = Path(path)
    if p.exists() or "/datasets/" not in path:
        return path
    return str(REPO / "datasets" / path.split("/datasets/", 1)[1])


def manifest(name: str, split: str) -> dict:
    return json.loads((MANIFESTS / f"{name}_niftimanifest_{split}.json").read_text())


def run_cases(fn, jobs, workers, label):
    out, done = {}, 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, *job): i for i, job in enumerate(jobs)}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(f"[prepare] {label} {done}/{len(jobs)}", flush=True)
    return [out[i] for i in range(len(jobs))]


def write_dataset(out: Path, info: dict, cases: int) -> None:
    info["fingerprint"] = object_sha256({k: v for k, v in info.items() if k != "notes"})
    atomic_json(out / "dataset.json", info)
    atomic_json(out / "READY.json", {"fingerprint": info["fingerprint"], "cases": cases})
    print(f"[prepare] READY {out}", flush=True)


def fg_sample(coords: np.ndarray, cid: str, n: int = 4000) -> np.ndarray:
    rng = np.random.default_rng(int(hashlib.sha1(cid.encode()).hexdigest()[:8], 16))
    if len(coords) > n:
        coords = coords[rng.choice(len(coords), n, replace=False)]
    return coords.astype(np.int16)


# ---------------------------------------------------------------------------------------------------- BraTS 2021
def regions_from_label(lab: np.ndarray) -> np.ndarray:
    return np.stack([np.isin(lab, (1, 4)), np.isin(lab, (1, 2, 4)), lab == 4]).astype(np.uint8)


def pool2(a: np.ndarray) -> np.ndarray:
    """Mean over 2x2x2 blocks of the last three axes, zero-padded to even sizes."""
    pad = [(0, 0)] * (a.ndim - 3) + [(0, s % 2) for s in a.shape[-3:]]
    a = np.pad(a, pad)
    sh = a.shape[:-3] + tuple(v for s in a.shape[-3:] for v in (s // 2, 2))
    return a.reshape(sh).mean(axis=tuple(range(a.ndim - 3 + 1, a.ndim - 3 + 6, 2)))


def brats_case(record: dict, out_root: str, spacing: float) -> dict:
    cid = Path(record["label"]).name.replace("_seg.nii.gz", "")
    folder = Path(out_root) / "cases" / cid
    if (folder / "meta.json").exists():
        return json.loads((folder / "meta.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    chans, pct, top = [], [], []
    for path in record["image"]:
        img = nib.as_closest_canonical(nib.load(resolve(path)))
        a = np.asarray(img.dataobj, dtype=np.float32)
        finite = a[np.isfinite(a)]
        pct.append([float(np.percentile(finite, 0.5)), float(np.percentile(finite, 99.5))])
        top.append(float(np.percentile(finite, 99.95)))
        chans.append(a)
        affine = img.affine
    lab_img = nib.as_closest_canonical(nib.load(resolve(record["label"])))
    if not np.allclose(lab_img.affine, affine, atol=1e-3):
        raise ValueError(f"{cid}: label / image affines differ")
    lab = np.asarray(lab_img.dataobj).astype(np.uint8)
    image = np.stack(chans)                                            # (4, R, A, S)
    if set(np.unique(lab).tolist()) - {0, 1, 2, 4}:
        raise ValueError(f"{cid}: unexpected label values {np.unique(lab)}")
    nz = np.argwhere((image != 0).any(0) | (lab > 0))
    lo = np.maximum(nz.min(0) - 8, 0)
    hi = np.minimum(nz.max(0) + 1 + 8, image.shape[1:])
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    image = image[(slice(None),) + box]
    regions = regions_from_label(lab[box])                             # (3, ...) at 1 mm
    if spacing == 1:
        train_image, train_regions = image, regions
    else:
        train_image = pool2(image)
        train_regions = (pool2(regions.astype(np.float32)) >= 0.5).astype(np.uint8)
    # float16 after a per-channel scale: some BraTS maxima exceed float16's range
    scale = np.asarray([max(t, 1.0) for t in top], dtype=np.float32)
    atomic_npy(folder / "image.npy", (train_image / scale[:, None, None, None]).astype(np.float16))
    atomic_npy(folder / "regions.npy", train_regions)
    atomic_npy(folder / "eval_regions.npy", regions)
    np.save(folder / "foreground.npy", fg_sample(np.argwhere(train_regions[1] > 0), cid))
    meta = {"case": cid, "modality": "mr", "spacing_mm": spacing, "shape": list(train_image.shape[1:]),
            "eval_shape": list(regions.shape[1:]), "crop_lo": lo.tolist(), "crop_hi": hi.tolist(),
            "native_shape": list(lab.shape), "affine_ras": np.asarray(affine).tolist(), "percentiles": pct,
            "image_scale": scale.tolist(), "modalities": [Path(p).name for p in record["image"]]}
    atomic_json(folder / "meta.json", meta)
    return meta


def brats(task: Task, out: Path, spacing: float, workers: int, limit: int, val_cases: int = 100, seed: int = 42):
    spacing = int(spacing)                       # 1 or 2 (tasks.py)
    train_all, test = manifest("brats21", "train")["records"], manifest("brats21", "test")["records"]
    cid = lambda r: Path(r["label"]).name.replace("_seg.nii.gz", "")
    ids = sorted(cid(r) for r in train_all)
    val_ids = set(random.Random(seed).sample(ids, val_cases))
    splits = {"train": sorted(i for i in ids if i not in val_ids), "val": sorted(val_ids),
              "test": sorted(cid(r) for r in test)}
    if set(splits["test"]) & set(ids):
        raise ValueError("test cases overlap the training manifest")
    if limit:
        splits = {k: v[:limit] for k, v in splits.items()}
    records = {cid(r): r for r in train_all + test}
    todo = [records[c] for s in splits.values() for c in s]
    run_cases(brats_case, [(r, str(out), spacing) for r in todo], workers, "brats21")
    write_dataset(out, {"task": task.name, "splits": splits, "spacing_mm": float(spacing), "classes": list(task.classes),
                        "modality": {c: "mr" for c in sum(splits.values(), [])}, "version": 1,
                        "notes": "BraTS 2021 manifests; val = 100 seeded training cases"}, len(todo))


# ---------------------------------------------------------------------------------------------------- MM-WHS family
def mri_case(record: dict, out_root: str, spacing: float, remap: dict) -> dict:
    cid = record["scan"]
    folder = Path(out_root) / "cases" / cid
    if (folder / "meta.json").exists():
        return json.loads((folder / "meta.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    img = nib.as_closest_canonical(nib.load(resolve(record["image"])))
    lab = nib.as_closest_canonical(nib.load(resolve(record["label"])))
    if img.shape[:3] != lab.shape[:3] or not np.allclose(img.affine, lab.affine, atol=1e-2):
        raise ValueError(f"{cid}: image / label grids differ")
    raw_min = float(np.asarray(img.dataobj).min())
    iso = resample_to_output(img, voxel_sizes=(spacing,) * 3, order=1, cval=raw_min)
    iso_lab = resample_from_to(lab, (iso.shape, iso.affine), order=0, cval=0)
    x = np.asarray(iso.dataobj, dtype=np.float32)
    lv = np.rint(np.asarray(iso_lab.dataobj)).astype(np.int64)
    for bad, good in LABEL_FIX.items():
        lv[lv == bad] = good
    unknown = set(np.unique(lv).tolist()) - set(remap)
    if unknown:
        raise ValueError(f"{cid}: unexpected label values {sorted(unknown)}")
    lut = np.zeros(max(remap) + 1, dtype=np.uint8)
    for k, v in remap.items():
        lut[k] = v
    label = lut[lv]
    finite = x[np.isfinite(x)]
    pct = [float(np.percentile(finite, 0.5)), float(np.percentile(finite, 99.5))]
    scale = max(abs(float(np.percentile(finite, 0.05))), abs(float(np.percentile(finite, 99.95))), 1.0)
    atomic_npy(folder / "image.npy", (x / scale).astype(np.float16)[None])
    atomic_npy(folder / "label.npy", label)
    np.save(folder / "foreground.npy", fg_sample(np.argwhere(label > 0), cid))
    meta = {"case": cid, "modality": record["modality"], "spacing_mm": spacing, "shape": list(label.shape),
            "native_shape": list(img.shape[:3]), "native_spacing_mm": [float(v) for v in img.header.get_zooms()[:3]],
            "affine_ras": np.asarray(iso.affine).tolist(), "percentiles": [pct], "image_scale": [scale]}
    atomic_json(folder / "meta.json", meta)
    return meta


def manifest_task(task: Task, out: Path, spacing: float, workers: int, limit: int):
    name = task.source["manifest"]
    manifests = {s: manifest(name, s) for s in ("train", "val", "test")}
    head = manifests["train"]
    remap = ({int(k): int(v) for k, v in head["label_remap"].items()} if "label_remap" in head
             else {c: c for c in range(head["num_classes"])})
    if max(remap.values()) != len(task.classes):
        raise ValueError(f"{name}: {max(remap.values())} label values, {len(task.classes)} classes")
    splits = {s: sorted(r["scan"] for r in m["records"]) for s, m in manifests.items()}
    if limit:
        splits = {k: v[:limit] for k, v in splits.items()}
    keep = set(sum(splits.values(), []))
    records = [r for m in manifests.values() for r in m["records"] if r["scan"] in keep]
    if len(records) != len(keep):
        raise ValueError("splits overlap")
    run_cases(mri_case, [(r, str(out), spacing, remap) for r in records], workers, task.name)
    write_dataset(out, {"task": task.name, "splits": splits, "spacing_mm": float(spacing), "classes": list(task.classes),
                        "modality": {r["scan"]: r["modality"] for r in records}, "remap": remap, "version": 1,
                        "notes": f"finetune/data/{name}_niftimanifest_{{train,val,test}}.json"}, len(records))


def rood(task: Task, out: Path, spacing: float, workers: int, limit: int, n_val: int = 11):
    root = REPO / task.source["root"]
    rec = lambda img, lab, case: {"image": str(img), "label": str(lab), "modality": "mr", "scan": case}
    subjects = sorted(p.name for p in (root / "train_data").iterdir() if p.is_dir())
    val = sorted(np.random.default_rng(0).choice(subjects, n_val, replace=False).tolist())
    clean_dir = root / "test_data" / "Clean_0"
    clean = sorted(p.name for p in clean_dir.iterdir() if p.is_dir())
    records = [rec(root / "train_data" / s / "t1.nii.gz", root / "train_data" / s / "truth.nii.gz", s) for s in subjects]
    records += [rec(clean_dir / s / "t1.nii.gz", clean_dir / s / "truth.nii.gz", s) for s in clean]
    ood = {}
    for folder in sorted(p for p in (root / "test_data").iterdir() if p.is_dir() and p.name != "Clean_0"):
        subs = sorted(p.name for p in folder.iterdir() if p.is_dir())
        if subs != clean:
            raise ValueError(f"{folder.name}: subjects differ from Clean_0")
        ood[folder.name] = [f"{s}__{folder.name}" for s in subs]
        records += [rec(folder / s / f"{s}_{folder.name}_t1.nii.gz", folder / s / f"{s}_{folder.name}_label.nii.gz",
                        f"{s}__{folder.name}") for s in subs]
    splits = {"train": [s for s in subjects if s not in val], "val": val, "test": clean}
    if len(subjects) != 107 or len(clean) != 28 or len(ood) != 55:
        raise ValueError(f"unexpected layout: {len(subjects)} train subjects, {len(clean)} clean, {len(ood)} sets")
    if limit:
        splits = {k: v[:limit] for k, v in splits.items()}
        ood = {k: v[:limit] for k, v in ood.items()}
    keep = set(sum(splits.values(), [])) | set(sum(ood.values(), []))
    records = [r for r in records if r["scan"] in keep]
    run_cases(mri_case, [(r, str(out), spacing, {0: 0, 1: 1}) for r in records], workers, task.name)
    write_dataset(out, {"task": task.name, "splits": splits, "ood_sets": ood, "spacing_mm": float(spacing),
                        "classes": list(task.classes), "modality": {r["scan"]: "mr" for r in records}, "version": 1,
                        "notes": "train_data minus 11 val subjects (default_rng(0)); test = test_data/Clean_0; "
                                 "ood_sets = the other test_data folders"}, len(records))


# ---------------------------------------------------------------------------------------------------- MSD CT tasks
def ct_foreground_values(raw: str, case: str, seed: int) -> np.ndarray:
    image = nib.load(str(Path(raw) / "imagesTr" / f"{case}.nii.gz"))
    label = nib.load(str(Path(raw) / "labelsTr" / f"{case}.nii.gz"))
    if image.shape != label.shape or not np.allclose(image.affine, label.affine):
        raise ValueError(f"image / label geometry mismatch: {case}")
    x = image.get_fdata(dtype=np.float32)
    vals = x[np.asarray(label.dataobj) > 0]
    if not len(vals) or not np.isfinite(vals).all():
        raise ValueError(f"invalid foreground intensities: {case}")
    return np.random.default_rng(seed).choice(vals, size=100000, replace=True)


def ct_case(raw: str, out_root: str, case: str, stats: dict, labels: tuple, spacing: float) -> str:
    dest = Path(out_root) / "cases" / case
    if (dest / "meta.json").exists():
        return case
    dest.mkdir(parents=True, exist_ok=True)
    image = nib.as_closest_canonical(nib.load(str(Path(raw) / "imagesTr" / f"{case}.nii.gz")))
    label = nib.as_closest_canonical(nib.load(str(Path(raw) / "labelsTr" / f"{case}.nii.gz")))
    native = np.asarray(label.dataobj, dtype=np.uint8)
    if not set(np.unique(native)).issubset(set(labels)):
        raise ValueError(f"unexpected labels in {case}")
    iso = resample_to_output(image, voxel_sizes=(spacing,) * 3, order=1, cval=-1024)
    iso_label = resample_from_to(label, (iso.shape, iso.affine), order=0, cval=0)
    x = iso.get_fdata(dtype=np.float32)
    np.clip(x, stats["p005"], stats["p995"], out=x)
    x -= stats["mean"]
    x /= max(stats["std"], 1e-8)
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite preprocessed image: {case}")
    y = np.asarray(iso_label.dataobj, dtype=np.uint8)
    for name, value in (("image", x), ("label", y), ("native_label", native)):
        atomic_npy(dest / f"{name}.npy", value)
    rng = np.random.default_rng(42)
    coords = {}
    for cls in labels[1:]:
        flat = np.flatnonzero(y == cls)
        if len(flat) > 10000:
            flat = rng.choice(flat, 10000, replace=False)
        coords[str(cls)] = np.stack(np.unravel_index(flat, y.shape), axis=1).astype(np.int32)
    np.savez(dest / "foreground.npz", **coords)
    atomic_json(dest / "meta.json", {"case": case, "modality": "ct", "shape": list(y.shape),
                                     "native_shape": list(native.shape), "iso_affine": iso.affine.tolist(),
                                     "native_affine": image.affine.tolist()})
    return case


def msd_ct(task: Task, out: Path, spacing: float, workers: int, limit: int):
    raw, labels = str(REPO / task.source["raw"]), tuple(task.source["labels"])
    spacing = int(spacing) if float(spacing).is_integer() else float(spacing)
    splits = json.loads((SPLITS / f"{task.name}.json").read_text())
    if limit:
        splits = {k: v[:limit] for k, v in splits.items()}
    for case in sum(splits.values(), []):
        for folder in ("imagesTr", "labelsTr"):
            if not (Path(raw) / folder / f"{case}.nii.gz").is_file():
                raise FileNotFoundError(Path(raw) / folder / f"{case}.nii.gz")
    stats_path = out / "ct_statistics.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        if stats.pop("train") != splits["train"]:          # every cached case is scaled by these statistics
            raise ValueError(f"{out} was prepared from other training cases (--limit?): use another --out")
    else:
        print(f"[prepare] foreground CT statistics of the {len(splits['train'])} training cases", flush=True)
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            values = np.concatenate(list(pool.map(ct_foreground_values, [raw] * len(splits["train"]),
                                                  splits["train"], [42 + i for i in range(len(splits["train"]))])))
        lo, hi = np.percentile(values, [0.5, 99.5])
        stats = {"p005": float(lo), "p995": float(hi), "mean": float(values.mean()), "std": float(values.std())}
        atomic_json(stats_path, {**stats, "train": splits["train"]})
    cases = sum(splits.values(), [])
    run_cases(ct_case, [(raw, str(out), c, stats, labels, spacing) for c in cases], workers, task.name)
    write_dataset(out, {"task": task.name, "splits": splits, "spacing_mm": float(spacing), "classes": list(task.classes),
                        "modality": {c: "ct" for c in cases}, "ct_statistics": stats, "version": 1,
                        "notes": f"{task.source['raw']}; split finetune/segmentation/splits/{task.name}.json"},
                  len(cases))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--spacing", type=float, default=None, help="mm (default: the task's)")
    ap.add_argument("--out", type=Path, default=None, help="default finetune/data/cache/<task>_<spacing>mm")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="first N cases of each split (smoke tests)")
    a = ap.parse_args()
    task = TASKS[a.task]
    spacing = a.spacing or task.spacing
    if spacing not in task.spacings:
        ap.error(f"{task.name}: spacing {spacing} not in {task.spacings}")
    out = a.out or cache_dir(task, spacing)
    out.mkdir(parents=True, exist_ok=True)
    {"brats": brats, "manifest": manifest_task, "rood": rood, "msd_ct": msd_ct}[task.source["kind"]](
        task, out, spacing, a.workers, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
