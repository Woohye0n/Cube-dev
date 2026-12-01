"""Keep this container's memory cgroup out of reclaim: evict the page cache of our /tmp files.

Why (2026-10-10). The container's cgroup has a 1.86 TiB memory.max and the page cache of files on the
local /tmp overlay is charged to it. The JEPA run reads the degradation cache (/tmp/cube_degcache,
6.7 TB) at ~570 GB/h, so the cgroup sat at 99.6% of its limit with 1.3 TB of that cache plus 128 GB of
untouched probe features resident: 168k limit hits, 1475 OOM events, 17 OOM kills, and every process
stalled 12-17% of the time in reclaim. A validation forks 112 fresh loader workers that all need
memory at once, and they sat in reclaim (inside npy_zst._join_bytes's allocation) until the val
DataLoader timed out -- the step-20000/30000/50000 hangs. One sweep took the cgroup from 2030 GB to
459 GB and the stall share to 0.2%.

POSIX_FADV_DONTNEED drops clean cached pages of a file; the files stay. GPFS (data-1) is not affected
-- it caches in its own pagepool, not in the Linux page cache.

    setsid nohup python scripts/drop_tmp_pagecache.py --every 900 > logs/drop_tmp_pagecache.log 2>&1 &

2026-10-26: the training-data copy (/tmp/cube_data, ~16 TB) and the Merlin NIfTI (/tmp/Merlin) left 1.5 TB of
written pages in the cgroup (2031 / 2040 GB, memory pressure ~9%): the VLM align slowed from 7.8 to ~14 s/step.

Exits when no run_with_restarts.sh wrapper is left, unless --forever.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
ROOTS = ("/tmp/cube_degcache", "/tmp/cube_degcache_s2", "/tmp/cube_probe", "/tmp/cube_evalcache",
         "/tmp/cube_data", "/tmp/Merlin")


def cgroup_gb() -> float:
    try:
        return int(open("/sys/fs/cgroup/memory.current").read()) / 1e9
    except OSError:
        return float("nan")


def pressure() -> str:
    try:
        return open("/sys/fs/cgroup/memory.pressure").readline().split()[1]
    except (OSError, IndexError):
        return "?"


def sweep(roots) -> int:
    n = 0
    stack = [r for r in roots if os.path.isdir(r)]
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
                elif e.is_file(follow_symlinks=False):
                    try:
                        fd = os.open(e.path, os.O_RDONLY)
                    except OSError:
                        continue
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        n += 1
                    except OSError:
                        pass
                    finally:
                        os.close(fd)
    return n


def wrapper_alive() -> bool:
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any(line.startswith("bash scripts/run_with_restarts.sh") for line in out.splitlines())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=900.0, help="seconds between sweeps")
    ap.add_argument("--forever", action="store_true")
    ap.add_argument("--roots", nargs="+", default=list(ROOTS))
    args = ap.parse_args()
    while True:
        before, t0 = cgroup_gb(), time.time()
        n = sweep(args.roots)
        time.sleep(5)
        print(f"[pagecache {datetime.now(KST):%F %T} KST] {n} files, cgroup {before:.0f} -> "
              f"{cgroup_gb():.0f} GB in {time.time() - t0:.0f}s, memory pressure avg10 {pressure()}",
              flush=True)
        if not args.forever and not wrapper_alive():
            print("[pagecache] no run_with_restarts.sh wrapper left -- exiting", flush=True)
            return 0
        time.sleep(max(args.every - (time.time() - t0), 60.0))


if __name__ == "__main__":
    raise SystemExit(main())
