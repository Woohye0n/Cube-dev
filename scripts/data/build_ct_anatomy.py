"""Build the per-volume anatomy records that metal-implant placement reads (v4.1).

One JSON line per CT training volume that has ground-truth anatomy, keyed by its npy path:

  datasets/anatomy/ctrate_train.jsonl    CT-RATE train, from TotalSegmentator ``ts_total`` maps
  datasets/anatomy/abdomenatlas3.jsonl   AbdomenAtlas3, from the organ-mask tarballs (streamed --
                                         nothing is extracted to disk; data-1 is full)

Only volumes on which at least one device can be placed are written, and a record whose liver is
not on the patient's right of its spleen is dropped (its affine does not describe its array). The
geometry lives in ``cube/data/ct_anatomy.py``; see its docstring for why this exists.

    python scripts/data/build_ct_anatomy.py                       # both sources, full corpus
    python scripts/data/build_ct_anatomy.py --sources ctrate --limit 200 --out-dir /tmp/anat_test
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import sys
import tarfile
import time
import traceback
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

CT_MANIFEST = REPO / "datasets/manifests/ct_all.txt"
CTRATE_TS = Path("/home/jovyan/data-1/woohyeon/CT-RATE/dataset/ts_seg/ts_total/train_fixed")
ATLAS_TARS = REPO / "datasets/AbdomenAtlas3.0Mini/mask_only"


def _torch_single_thread():
    import torch
    torch.set_num_threads(1)


def _finish(rec: dict, key: str) -> str | None:
    from cube.data.metal_implants_v4 import eligible_devices

    rec = {"key": key, **rec}
    rec["devices"] = eligible_devices(rec)
    if not rec["devices"]:
        return None
    return json.dumps(rec, separators=(",", ":"))


# --------------------------------------------------------------------------- CT-RATE
def _ctrate_one(key: str):
    import nibabel as nib
    import numpy as np
    from cube.data.ct_anatomy import ctrate_record

    rel = key.split("train_fixed/", 1)[1][: -len(".npy")]
    ts = CTRATE_TS / f"{rel}.nii.gz"
    if not ts.is_file():
        return key, "missing", None
    try:
        img = nib.load(str(ts))
        line = _finish(ctrate_record(np.asanyarray(img.dataobj), img.affine), key)
        return key, ("ok" if line else "no_device"), line
    except Exception as exc:                                  # noqa: BLE001
        return key, f"error:{type(exc).__name__}: {exc}"[:200], None


# --------------------------------------------------------------------------- AbdomenAtlas3
def _atlas_tar(args):
    """Stream one mask tarball; process each case as soon as its masks have all been read."""
    tar_path, wanted, seed0, limit = args
    _torch_single_thread()
    import nibabel as nib
    import numpy as np
    from cube.data.ct_anatomy import ATLAS_MASKS, atlas_record
    from cube.data.volume_preprocessing import load_preprocessed_npy_volume

    out, stats = [], Counter()

    def process(case: str, blobs: dict):
        key = f"datasets/npy256/ct/AbdomenAtlas3/{case}/ct.npy"
        if key not in wanted:
            stats["not_in_manifest"] += 1
            return
        try:
            masks, aff = {}, None
            for name, data in blobs.items():
                img = nib.Nifti1Image.from_bytes(gzip.decompress(data))
                masks[name] = np.asanyarray(img.dataobj) > 0
                aff = img.affine
            if aff is None:
                stats["no_masks"] += 1
                return
            v = load_preprocessed_npy_volume(str(REPO / key), input_size=(256, 256, 256))[0]
            vol = v.reshape(-1, *v.shape[-3:])[0].numpy()
            line = _finish(atlas_record(masks, aff, vol, seed=seed0 + int(case.split("_")[-1])), key)
            if line:
                out.append(line)
                stats["ok"] += 1
            else:
                stats["no_device"] += 1
        except Exception as exc:                              # noqa: BLE001
            stats[f"error:{type(exc).__name__}"] += 1
            if stats[f"error:{type(exc).__name__}"] <= 3:
                print(f"[atlas] {case}: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-600:]}",
                      flush=True)

    want_names = set(ATLAS_MASKS)
    current, blobs = None, {}
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            if len(parts) < 3:
                continue
            case, fname = parts[0], parts[-1]
            if case != current:
                if current is not None:
                    process(current, blobs)
                    if limit and sum(stats.values()) >= limit:
                        current = None
                        break
                current, blobs = case, {}
            name = fname[: -len(".nii.gz")] if fname.endswith(".nii.gz") else None
            if name in want_names:
                blobs[name] = tf.extractfile(m).read()
        if current is not None:
            process(current, blobs)
    return str(tar_path), out, dict(stats)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["ctrate", "atlas"], choices=["ctrate", "atlas"])
    ap.add_argument("--out-dir", default=str(REPO / "datasets/anatomy"))
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="first N volumes per source (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [l.strip() for l in CT_MANIFEST.open() if l.strip()]
    from cube.data.ct_anatomy import anatomy_key
    keys = [anatomy_key(l) for l in lines]

    if "ctrate" in args.sources:
        ct = sorted(k for k in keys if "CT-RATE/train_fixed/" in k)
        if args.limit:
            ct = ct[: args.limit]
        t0, stats = time.time(), Counter()
        tmp = out_dir / "ctrate_train.jsonl.tmp"
        with tmp.open("w") as f, Pool(args.workers, initializer=_torch_single_thread) as pool:
            for i, (key, status, line) in enumerate(pool.imap_unordered(_ctrate_one, ct, chunksize=8), 1):
                stats[status.split(":")[0]] += 1
                if status.startswith("error") and stats["error"] <= 5:
                    print(f"[ctrate] {key}: {status}", flush=True)
                if line:
                    f.write(line + "\n")
                if i % 2000 == 0 or i == len(ct):
                    el = time.time() - t0
                    print(f"[ctrate] {i}/{len(ct)}  {dict(stats)}  {i / el:.1f} vol/s  "
                          f"ETA {(len(ct) - i) / max(i / el, 1e-9) / 60:.1f} min", flush=True)
        tmp.replace(out_dir / "ctrate_train.jsonl")
        print(f"[ctrate] done in {(time.time() - t0) / 60:.1f} min: {dict(stats)}", flush=True)

    if "atlas" in args.sources:
        wanted = {k for k in keys if "/AbdomenAtlas3/" in k}
        tars = sorted(ATLAS_TARS.glob("*.tar.gz"))
        if args.limit:
            tars = tars[:1]
        t0, stats = time.time(), Counter()
        tmp = out_dir / "abdomenatlas3.jsonl.tmp"
        n = 0
        with tmp.open("w") as f, Pool(min(args.workers, len(tars))) as pool:
            for tar, out, st in pool.imap_unordered(_atlas_tar, [(t, wanted, args.seed, args.limit)
                                                                for t in tars]):
                for line in out:
                    f.write(line + "\n")
                    n += 1
                stats.update(st)
                print(f"[atlas] {Path(tar).name}: {st}  total kept {n}  "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        tmp.replace(out_dir / "abdomenatlas3.jsonl")
        print(f"[atlas] done in {(time.time() - t0) / 60:.1f} min: {dict(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
