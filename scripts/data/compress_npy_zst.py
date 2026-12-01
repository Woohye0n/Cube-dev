#!/usr/bin/env python3
"""Convert preprocessed .npy volumes to the lossless .npy.zst container, in place.

    python scripts/data/compress_npy_zst.py --manifest datasets/manifests/ct_all.txt --filter CT-RATE
    python scripts/data/compress_npy_zst.py --root datasets/npy256/ct/SA-Med3D-CT --workers 8

ONE FILE AT A TIME, verify, then delete the original. That order matters here: the filesystem has
been sitting at nearly zero free space, and this loop needs only enough room for a single output
(~16 MB) before it hands back ~33 MB. A batch-convert-then-delete pass would need the whole
dataset's worth of headroom and cannot start at all.

Nothing is deleted unless the round trip reproduces the array EXACTLY (shape, dtype, every value).
Resumable: a path whose .npy is already gone and whose .npy.zst exists is skipped.

The manifests keep naming the .npy; volume_preprocessing.resolve_npy_path falls back to the .zst.
So a half-converted corpus stays fully readable and this can be stopped at any point.

DO NOT run this against a corpus a training job is currently reading. That job holds the OLD
loader in memory — it has no .zst fallback — so every file converted underneath it becomes an
unreadable path, and enough of them will exhaust the dataset's retry budget and kill the run.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cube.data.npy_zst import load_npy_zst, save_npy_zst  # noqa: E402


def convert_one(npy: Path, level: int, keep: bool) -> tuple[int, int, str]:
    """-> (bytes before, bytes after, status)."""
    zst = npy.with_name(npy.name + ".zst")
    if not npy.exists():
        return (0, zst.stat().st_size, "skip") if zst.exists() else (0, 0, "missing")
    before = npy.stat().st_size
    try:
        a = np.load(npy, allow_pickle=False)
        save_npy_zst(a, zst, level=level)
        b = load_npy_zst(zst)
        if b.shape != a.shape or b.dtype != a.dtype or not np.array_equal(a, b):
            zst.unlink(missing_ok=True)
            return before, 0, "VERIFY_FAILED"
        after = zst.stat().st_size
        if not keep:
            npy.unlink()
        return before, after, "ok"
    except Exception as e:  # noqa: BLE001 - one bad volume must not stop a 47k-file pass
        zst.unlink(missing_ok=True)
        return before, 0, f"ERROR {type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="text file of .npy paths, one per line")
    ap.add_argument("--filter", default="", help="only paths containing this substring")
    ap.add_argument("--root", help="directory to walk for *.npy instead of a manifest")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--keep-original", action="store_true", help="verify only, delete nothing")
    args = ap.parse_args()

    if args.manifest:
        paths = [Path(l.strip()) for l in open(args.manifest) if l.strip()]
        if args.filter:
            paths = [p for p in paths if args.filter in str(p)]
    elif args.root:
        paths = sorted(Path(args.root).rglob("*.npy"))
    else:
        ap.error("need --manifest or --root")
    if args.limit:
        paths = paths[: args.limit]

    print(f"[compress] {len(paths):,} paths  level={args.level} workers={args.workers} "
          f"{'VERIFY-ONLY' if args.keep_original else 'in-place (원본 삭제)'}", flush=True)
    t0 = time.time()
    tot_b = tot_a = done = skipped = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (before, after, status) in enumerate(
                ex.map(lambda p: convert_one(p, args.level, args.keep_original), paths), 1):
            if status == "ok":
                tot_b += before; tot_a += after; done += 1
            elif status == "skip":
                skipped += 1
            else:
                failed += 1
                if failed <= 20:
                    print(f"  ! {status}", flush=True)
            if i % 200 == 0 or i == len(paths):
                el = time.time() - t0
                ratio = (tot_a / tot_b) if tot_b else 0.0
                freed = (tot_b - tot_a) / 1e9
                rate = i / max(el, 1e-9)
                eta = (len(paths) - i) / max(rate, 1e-9) / 3600
                print(f"  {i:>7,}/{len(paths):,}  변환 {done:,} 건너뜀 {skipped:,} 실패 {failed:,}  "
                      f"비율 {ratio:.3f}  확보 {freed:7.1f} GB  {rate:5.1f} f/s  ETA {eta:5.2f}h",
                      flush=True)
    print(f"[done] 변환 {done:,}  건너뜀 {skipped:,}  실패 {failed:,}  "
          f"확보 {(tot_b - tot_a)/1e9:.1f} GB  비율 {(tot_a/tot_b) if tot_b else 0:.3f}")


if __name__ == "__main__":
    main()
