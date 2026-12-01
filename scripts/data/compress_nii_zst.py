#!/usr/bin/env python3
"""Re-container .nii.gz volumes as .nii.zst, in place, losslessly.

    python scripts/data/compress_nii_zst.py --manifest datasets/manifests/mr_rate_train.txt --workers 16
    python scripts/data/compress_nii_zst.py --root /home/jovyan/data-1/woohyeon/MR-RATE/mri --workers 16

Same discipline as compress_npy_zst.py: one file at a time, verify, then delete the original, so
the pass needs only single-file headroom and is resumable. Verification here is stricter than a
size check — the decompressed bytes must equal the gunzipped original EXACTLY, so nibabel sees an
identical file, header and all.

Gain is ~14% space (gzip is already compressing) but ~3x faster reads, which is the real point for
a corpus that is half the JEPA training set and gets read once per epoch.

PROCESSES, NOT THREADS. A ThreadPoolExecutor version of this ran at 3.5 files/s with 64 workers and
only 462% CPU on a 288-core box — `gzip.open().read()` holds the GIL for most of its work, so the
threads serialised. (compress_npy_zst.py can stay threaded: np.load and zstd both release it.)

DO NOT run against a corpus a training job is currently reading: that job holds the pre-patch
loader in memory and has no .nii.zst fallback.
"""
from __future__ import annotations

import argparse
import functools
import gzip
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cube.data.nii_zst import read_nii_zst_bytes, save_nii_zst  # noqa: E402


def zst_for(gz: Path) -> Path:
    return gz.with_name(gz.name[: -len(".nii.gz")] + ".nii.zst")


def convert_one(gz: Path, level: int = 9, keep: bool = False) -> tuple[int, int, str]:
    z = zst_for(gz)
    if not gz.exists():
        return (0, z.stat().st_size, "skip") if z.exists() else (0, 0, "missing")
    before = gz.stat().st_size
    try:
        raw = gzip.open(gz, "rb").read()
        save_nii_zst(gz, z, level=level)
        if read_nii_zst_bytes(z) != raw:
            z.unlink(missing_ok=True)
            return before, 0, "VERIFY_FAILED"
        after = z.stat().st_size
        if not keep:
            gz.unlink()
        return before, after, "ok"
    except Exception as e:  # noqa: BLE001 - a corrupt member must not stop a 638k-file pass
        z.unlink(missing_ok=True)
        return before, 0, f"ERROR {type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--root")
    ap.add_argument("--level", type=int, default=9)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep-original", action="store_true")
    args = ap.parse_args()

    if args.manifest:
        paths = [Path(l.strip()) for l in open(args.manifest) if l.strip()]
    elif args.root:
        paths = sorted(Path(args.root).rglob("*.nii.gz"))
    else:
        ap.error("need --manifest or --root")
    if args.limit:
        paths = paths[: args.limit]

    print(f"[nii-zst] {len(paths):,} paths  level={args.level} workers={args.workers} "
          f"{'VERIFY-ONLY' if args.keep_original else 'in-place'}", flush=True)
    t0 = time.time(); tb = ta = done = skipped = failed = 0
    # partial of a module-level function: a lambda is not picklable and ProcessPoolExecutor needs
    # to ship the callable to each worker.
    work = functools.partial(convert_one, level=args.level, keep=args.keep_original)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (b, a, st) in enumerate(ex.map(work, paths, chunksize=16), 1):
            if st == "ok":
                tb += b; ta += a; done += 1
            elif st == "skip":
                skipped += 1
            else:
                failed += 1
                if failed <= 20:
                    print(f"  ! {st}", flush=True)
            if i % 2000 == 0 or i == len(paths):
                el = time.time() - t0; rate = i / max(el, 1e-9)
                print(f"  {i:>7,}/{len(paths):,}  변환 {done:,} 건너뜀 {skipped:,} 실패 {failed:,}  "
                      f"비율 {(ta/tb) if tb else 0:.3f}  확보 {(tb-ta)/1e9:8.1f} GB  "
                      f"{rate:5.1f} f/s  ETA {(len(paths)-i)/max(rate,1e-9)/3600:5.2f}h", flush=True)
    print(f"[done] 변환 {done:,}  건너뜀 {skipped:,}  실패 {failed:,}  "
          f"확보 {(tb-ta)/1e9:.1f} GB  비율 {(ta/tb) if tb else 0:.3f}")


if __name__ == "__main__":
    main()
