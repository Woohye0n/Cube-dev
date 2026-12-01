"""On-disk cache of pre-synthesised degradations for the expensive CT tasks.

WHY ONLY SOME TASKS. Degradation runs inline in the training step, so it adds to every step
rather than overlapping the forward pass. Measured per volume at 256^3 on one B200 (median):

    low_dose 4.81 s | metal 1.80 s | motion_ct 1.86 s | motion_mri 1.47 s | b0 0.95 s
    susceptibility 0.24 s | slice 0.061 s | wrap 0.048 s | gibbs 0.045 s | b1 0.040 s

Caching pays off in proportion to how often a cached item is READ BACK, and that is decided by
``--ct-sample-weight 6``: a CT volume appears 6x per epoch, so over a 10-epoch run it is drawn 60
times and split across the 4 CT tasks it lands on low_dose about 15 times. An MR volume appears
once per epoch, 10 times over the run, split across 7 MR tasks -- 1.43 draws. So:

    low_dose    15.00 reads per cached item   -> caching removes ~93% of its cost
    motion_ct   15.00 reads per cached item   -> same
    motion_mri   1.43 reads per cached item   -> 21.4 TB to build 717,719 items that are read
                                                 back 1.43 times; 37 h of build on 8 GPUs to save
                                                 14 h over the run. Not cached.

REALISATIONS. ``K`` independent realisations can be stored per volume, one drawn at random per
read. K=2 was the first operating point (12.5 TB). Since 2026-10-07 it is K=1: one realisation per
volume and task, read back ~15 times. The corpus is large enough that the variety comes from the
113k volumes rather than from re-noising each one, and K=1 halves the footprint so the whole cache
fits on /tmp alone.

METAL (2026-10-07). Cached too since the v4.1 anatomy gating: the task is drawn only on CT volumes
with an anatomy record, 1/4 of their ~60 draws per run, i.e. the same ~15 reads per cached item as
low_dose -- with K=1 each such volume always shows the same device and streak realisation.

FORMAT. float16 + zstd-3, ~27.5 MB per volume. float16 is not a precision loss here: the corpus
itself is stored bf16 (7-bit mantissa) and float16 carries 10.

LOCATION. /tmp/cube_degcache only (overlayfs on real disk, 42 TB, NOT tmpfs; it does NOT
survive a container rebuild). The k=0 copy that used to live on data-1 was deleted on 2026-10-07 to
free 6.1 TB of the full GPFS quota; the surviving /tmp realisation was renamed from k=1 to k=0.
CUBE_DEGCACHE_ROOTS can still split realisations across filesystems if K>1 is ever used again.

The cache is optional: a miss falls through to live synthesis, so losing /tmp costs speed (about
+5.7 s of synthesis per 6-sample step), never correctness.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import numpy as np

#: Task ids this cache covers. Keep in sync with reconstruction_tasks; see the module docstring
#: for why MRI motion is deliberately absent.
TASK_DIRNAME: dict[int, str] = {5: "low_dose", 6: "motion_ct", 4: "metal",
                                 1: "motion_mri", 2: "b0"}
#: low_dose, motion_ct, metal by default. The MR tasks (1, 2) have directories reserved but are not
#: cached by default: an MR volume is read back ~1.4x per task per run, and a K=1 cache of both
#: over 717,719 MR volumes is ~38 TB. CUBE_DEGCACHE_TASKS (comma-separated ids) overrides.
CACHED_TASK_IDS: tuple[int, ...] = tuple(
    int(t) for t in os.environ.get("CUBE_DEGCACHE_TASKS", "5,6,4").split(",") if t.strip())


def _default_roots() -> tuple[Path, ...]:
    """One root per realisation, or a single root shared by all of them.

    CUBE_DEGCACHE_ROOTS is a comma-separated list indexed by k, so the realisations can be
    split across filesystems -- k=0 on the GPFS repo, k=1 on /tmp, say. With one entry (or with
    the older CUBE_DEGCACHE), every k lives under it, which is the original behaviour.
    """
    env = os.environ.get("CUBE_DEGCACHE_ROOTS", "").strip()
    if env:
        roots = tuple(Path(p.strip()) for p in env.split(",") if p.strip())
        if roots:
            return roots
    return (Path(os.environ.get("CUBE_DEGCACHE", "/tmp/cube_degcache")),)


DEFAULT_ROOTS = _default_roots()
DEFAULT_ROOT = DEFAULT_ROOTS[0]          # back-compat for callers that want "the" root
DEFAULT_REALISATIONS = int(os.environ.get("CUBE_DEGCACHE_K", "1"))


def root_for(k: int, roots: "tuple[Path, ...] | None" = None) -> Path:
    """Where realisation ``k`` lives. Falls back to the single root when only one is configured."""
    rs = roots if roots else DEFAULT_ROOTS
    return rs[int(k) % len(rs)] if len(rs) > 1 else rs[0]


def any_root_exists(roots: "tuple[Path, ...] | None" = None) -> bool:
    return any(r.is_dir() for r in (roots if roots else DEFAULT_ROOTS))


_SHAPE = (256, 256, 256)


def cache_path(root: Path, task_id: int, volume_path: str, k: int) -> Path:
    """Content-addressed by the volume path, fanned out so no directory holds many files.

    112,958 volumes x K realisations under a single directory would make every lookup a linear
    scan of the directory entry list on overlayfs; two levels of 256-way fan-out keeps it to a
    handful of files per directory.
    """
    digest = hashlib.sha1(str(volume_path).encode("utf-8")).hexdigest()
    return (root / TASK_DIRNAME[int(task_id)] / str(int(k))
            / digest[:2] / digest[2:4] / f"{digest}.f16.zst")


def write(path: Path, volume: np.ndarray, level: int = 3) -> int:
    """Write one realisation atomically. Returns bytes written.

    Atomic because the builder is resumable and runs on 8 ranks: a reader must never see a
    half-written file, and a rank that dies mid-write must not leave one behind that the next
    run would skip as "already done".
    """
    import zstandard as zstd

    path.parent.mkdir(parents=True, exist_ok=True)
    blob = zstd.ZstdCompressor(level=int(level)).compress(
        np.ascontiguousarray(volume, dtype=np.float16).tobytes()
    )
    tmp = path.with_suffix(f".{os.getpid()}.part")
    # Write, flush to disk, then evict the written pages (2026-10-21): the page cache of /tmp is charged to
    # this container's memory cgroup, and a cache build that only wrote (reads already dropped their
    # pages) took the cgroup to 1,937 of 2,040 GB with 1.9 TB of file cache -- the 10/10 reclaim state.
    with open(tmp, "wb") as f:
        f.write(blob)
        f.flush()
        try:
            os.fdatasync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (OSError, AttributeError):
            pass
    tmp.replace(path)
    return len(blob)


def _read_uncached(path: Path) -> bytes:
    """Read a cache entry, then drop its pages from the page cache.

    The page cache of /tmp files is charged to this container's memory cgroup (memory.max 1.86 TiB),
    and the cache is 6.7 TB read at random, so caching it buys a ~20% hit rate and costs the whole
    cgroup: the v4.1 JEPA run sat at 99.6% of its limit with 1.3 TB of these pages resident, every
    process spent 12-17% of its time in reclaim, and the fresh loader workers of each validation
    crawled until the val DataLoader timed out (2026-10-10; scripts/drop_tmp_pagecache.py).
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        with os.fdopen(fd, "rb", closefd=False) as f:
            blob = f.read()
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
        return blob
    finally:
        os.close(fd)


def read(path: Path) -> Optional[np.ndarray]:
    """Return the cached volume, or None if it is absent or unreadable.

    Never raises: a corrupt or truncated entry has to degrade to live synthesis, not kill a
    training run 12 hours in.
    """
    try:
        import zstandard as zstd

        raw = zstd.ZstdDecompressor().decompress(
            _read_uncached(path), max_output_size=int(np.prod(_SHAPE)) * 2
        )
        arr = np.frombuffer(raw, dtype=np.float16)
        if arr.size != int(np.prod(_SHAPE)):
            return None
        return arr.reshape(_SHAPE)
    except Exception:
        return None


def load_for(root: "Path | None", task_id: int, volume_path: str, k_max: int,
             rng: "np.random.Generator | None" = None,
             roots: "tuple[Path, ...] | None" = None) -> Optional[np.ndarray]:
    """Draw one of the stored realisations at random; None when nothing is cached.

    Tries the other realisations before giving up, so a partially built cache (the builder is
    resumable and may be mid-flight) still serves reads instead of falling through to synthesis
    for every volume whose realisation 0 happens to be missing.
    """
    if int(task_id) not in CACHED_TASK_IDS or k_max <= 0:
        return None
    draw = (rng.integers if rng is not None else np.random.randint)(0, k_max)
    for offset in range(k_max):
        k = (int(draw) + offset) % k_max
        # Per-realisation root when several are configured; `root` stays an explicit override
        # for callers (the builder) that already know where they are writing.
        base = root_for(k, roots) if (roots or len(DEFAULT_ROOTS) > 1 or root is None) else root
        got = read(cache_path(base, task_id, volume_path, k))
        if got is not None:
            return got
    return None


__all__ = ["CACHED_TASK_IDS", "TASK_DIRNAME", "DEFAULT_ROOT", "DEFAULT_ROOTS",
           "root_for", "any_root_exists", "DEFAULT_REALISATIONS",
           "cache_path", "write", "read", "load_for"]
