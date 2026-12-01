"""Convert a NIfTI corpus to 256^3 bfloat16 .npy, the same encoding CT-RATE already uses.

Worth doing only when the .npy is *smaller* than the source .nii.gz — true for the large chest /
abdominal CT sets (Merlin 116 MB, INSPECT 95 MB, SA-Med3D CT 51 MB per volume vs a fixed 33.6 MB
npy) but false for small brain MRI (OpenMind T1w is 8 MB, so it stays as NIfTI).

Pipeline is identical to ct_rate_train_processor.py so every corpus lands in one format:
    load_and_preprocess_volume(input_size=(256,)*3) -> bfloat16_tensor_to_uint16_numpy -> np.save

  python -m scripts.convert_nifti_to_npy256 --src datasets/Merlin/merlin_data \
      --dst datasets/npy256/Merlin --workers 64
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

NPY_SIZE = 256 * 256 * 256 * 2 + 128
REPO = str(Path(__file__).resolve().parents[2])


def convert(job):
    src, dst = job
    import numpy as np
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, REPO)
    from cube.data.volume_preprocessing import (
        load_and_preprocess_volume, bfloat16_tensor_to_uint16_numpy)

    dst = Path(dst)
    if dst.exists() and dst.stat().st_size == NPY_SIZE:
        return ("skip", src, "")
    try:
        volume, _ = load_and_preprocess_volume(src, input_size=(256, 256, 256))
        enc = bfloat16_tensor_to_uint16_numpy(volume.squeeze(0))
        if enc.dtype != np.uint16 or enc.shape != (1, 256, 256, 256):
            return ("bad", src, f"dtype={enc.dtype} shape={enc.shape}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        with tmp.open("wb") as fh:
            np.save(fh, enc, allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())
        if tmp.stat().st_size != NPY_SIZE:
            tmp.unlink(missing_ok=True)
            return ("bad", src, "size mismatch")
        tmp.replace(dst)
        if not np.array_equal(np.load(dst, allow_pickle=False), enc):
            return ("bad", src, "readback mismatch")
        return ("ok", src, "")
    except Exception as exc:               # corrupt gzip, unreadable header, 4D, ...
        return ("err", src, f"{type(exc).__name__}: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory containing .nii.gz (searched recursively)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--manifest", default="", help="write the resulting .npy paths here")
    args = ap.parse_args()

    src_root, dst_root = Path(args.src), Path(args.dst)
    srcs = sorted(str(p) for p in src_root.rglob("*.nii.gz"))
    jobs = [(s, str(dst_root / Path(s).relative_to(src_root).with_suffix("").with_suffix(".npy")))
            for s in srcs]
    print(f"[convert] {len(jobs)} volumes  {src_root} -> {dst_root}  workers={args.workers}", flush=True)

    t0 = time.time()
    counts = {"ok": 0, "skip": 0, "bad": 0, "err": 0}
    errs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(convert, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            status, src, msg = f.result()
            counts[status] += 1
            if status in ("bad", "err"):
                errs.append((src, msg))
            if i % 1000 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  {i}/{len(jobs)} {counts} {el/60:.1f} min "
                      f"(eta {el/i*(len(jobs)-i)/60:.1f} min)", flush=True)
    print(f"[done] {counts} in {(time.time()-t0)/60:.1f} min", flush=True)
    for s, m in errs[:15]:
        print("  ERR", s, m, flush=True)

    if args.manifest:
        good = sorted(str(p) for p in dst_root.rglob("*.npy")
                      if p.stat().st_size == NPY_SIZE)
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(args.manifest).write_text("\n".join(good) + "\n")
        print(f"[manifest] {args.manifest} ({len(good)} volumes)", flush=True)


if __name__ == "__main__":
    main()
