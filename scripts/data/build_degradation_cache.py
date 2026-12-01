"""Pre-synthesise the two expensive CT degradations to /tmp so training reads them instead.

WHY THIS SHAPE. Measured on an idle B200 (the numbers in the module docstring of
cube/data/degradation_cache.py were taken while training was running and are ~1.65x too high):

    low_dose   2.81 s/volume        motion_ct  0.95 s/volume        volume load  0.15 s

and neither batching nor extra processes per GPU buys anything, because the GPU is already
saturated by one volume's kernels:

    processes/GPU      1        2        3          batch size       1      2      4      8
    pairs/s          0.261    0.243    0.245        s/volume       2.81   2.80   2.80   2.80

(low_dose's own slice_chunk is already 256, i.e. the whole volume per Radon/FBP call, so there is
no inner loop left to widen either.) That leaves exactly one lever: keep the GPU busy while the
CPU compresses and writes. Compression is 0.16 s per output and there are K*2 outputs per volume,
so a writer pool hides ~8% and the prefetch thread another ~2%.

So: one process per GPU, sharded by index over the volume list, resumable (an existing output is
skipped), atomic writes.

2026-10-07: K=1 on /tmp only, and metal joined the cached tasks (v4.1 anatomy-placed devices, built
only for CT volumes with an anatomy record -- the only ones the training draws metal on). Each task
is built for the volumes the dataset would route it to: CT tasks on CT paths, MR motion / B0 (when
asked for with --tasks 1 2) on MRI paths. The batch carries modality, sequence type and the anatomy
record exactly as a training batch does, so a cached realisation is one the training could have
drawn.

    python scripts/data/build_degradation_cache.py --shard 0 --num-shards 8 --tasks 4      # metal only
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

DEFAULT_MANIFESTS = (
    "datasets/manifests/ct_all.txt",
    "datasets/manifests/downstream_seg_train.txt",
)
MR_MANIFESTS = (
    "datasets/manifests/mr_rate_train.txt",
    "datasets/manifests/openmind.txt",
)
CT_TASKS, MR_TASKS = (4, 5, 6), (1, 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--realisations", type=int, default=1, help="K: realisations per volume")
    ap.add_argument("--tasks", nargs="*", type=int, default=None,
                    help="task ids to build (default: cube.data.degradation_cache.CACHED_TASK_IDS)")
    ap.add_argument("--root", default=None,
                    help="single cache root; overrides CUBE_DEGCACHE_ROOTS for every k")
    ap.add_argument("--manifests", nargs="*", default=None,
                    help="default: the CT manifests, plus the MR ones when an MR task is built")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="stop after N volumes (smoke tests)")
    ap.add_argument("--report-every", type=int, default=25)
    ap.add_argument("--writer-threads", type=int, default=4)
    ap.add_argument("--profile", choices=("base", "strong"), default="base",
                    help="base = the v4.1 training distribution (every cache so far). strong (2026-10-21) = low dose 1-25%% log-uniform (base 5-25%% uniform) and CT motion at CTMotionConfig defaults (rotation std 3 deg, translation 2%% FOV, one 4 deg / 3%% event; base = the v2.jepa soft patch, 1.2 deg / 0.8%% / none), metal METAL_VARIANT=clinical_strong (1-3 devices / shapes, catheter x2.5, rods x2, gain U(1, 1.5)); see cube/training/v2/strong_profile.py.")
    ap.add_argument("--k-start", type=int, default=0,
                    help="build realisations k_start..K-1 only (e.g. 1 with --realisations 2: a second realisation in its own --root, the existing k=0 untouched)")
    ap.add_argument("--reverse", action="store_true",
                    help="walk this shard's volumes from the end (a CPU helper meeting a GPU worker in the middle; outputs that exist are skipped either way)")
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads for CPU workers (0 = leave)")
    ap.add_argument("--metal-all-ct", action="store_true",
                    help="build metal (task 4) for EVERY CT volume: named devices where an anatomy record exists, abstract shapes elsewhere (training: --metal-all-ct). Default = record volumes only.")
    ap.add_argument("--anatomy-optional", action="store_true",
                    help="with --metal-all-ct: run without anatomy records (every volume gets abstract-shape metal). Only for a list whose volumes have NO record anyway (e.g. Merlin / INSPECT on a machine without datasets/anatomy), else the named-device volumes would silently get abstract metal.")
    ap.add_argument("--manifest-order", action="store_true",
                    help="keep the manifests' line order (first occurrence) instead of sorting, so a priority-ordered list is built front first; shards still interleave")
    args = ap.parse_args()

    os.environ["CUBE_SYNTHESIS"] = "clinical_v2"
    import numpy as np
    import torch

    import cube.training.v2.jepa_clinical  # noqa: F401  v4 patches + clinical_v2 profile
    from cube.data import degradation_cache as dc
    from cube.data.reconstruction_dataset import PreprocessedVolumeDataset
    from cube.data.reconstruction_tasks import prepare_reconstruction_task_batch
    from cube.data.volume_preprocessing import (is_nifti_path, load_and_preprocess_volume, resolve_nifti_path,
                                                   resolve_npy_path)
    if args.threads:
        torch.set_num_threads(int(args.threads))
    if int(args.k_start) >= int(args.realisations):
        raise SystemExit(f"--k-start {args.k_start} >= --realisations {args.realisations}: nothing to build")
    from cube.training.v2 import strong_profile as _sp
    if args.profile == "base" and (_sp.installed() or os.environ.get("CUBE_STRONG_SYNTH") == "1"
                                   or os.environ.get("CUBE_STRONG_MR") == "1"):
        raise SystemExit("--profile base but the strong synthesis is installed (CUBE_STRONG_SYNTH / "
                         "CUBE_STRONG_MR set in the environment): refusing to build a mislabelled cache")
    if args.profile == "strong":
        # the same patches training installs with CUBE_STRONG_SYNTH=1 (one source of truth)
        from cube.training.v2.strong_profile import install_strong_synthesis
        desc = install_strong_synthesis(verbose=False)
        if args.shard == 0:
            print(f"[cache] profile strong: {desc} (1-3 devices / shapes, catheter x2.5, rods x2, gain U(1, 1.5))"
                  f"{', metal on ALL CT' if args.metal_all_ct else ''}", flush=True)

    # One root per realisation unless --root pins a single one. k=0 and k=1 can therefore land
    # on different filesystems; each is checked and written independently.
    roots = (Path(args.root),) if args.root else dc.DEFAULT_ROOTS
    def root_of(k: int) -> Path:
        return dc.root_for(k, roots)
    root = roots[0]
    device = torch.device(args.device)

    tasks = tuple(int(t) for t in (args.tasks if args.tasks else dc.CACHED_TASK_IDS))
    unknown = [t for t in tasks if t not in dc.TASK_DIRNAME]
    if unknown:
        raise SystemExit(f"no cache directory defined for task ids {unknown}")
    manifests = args.manifests if args.manifests is not None else (
        list(DEFAULT_MANIFESTS) + (list(MR_MANIFESTS) if any(t in MR_TASKS for t in tasks) else []))

    # The cache must cover exactly the paths the dataset will route to each task, and that
    # decision is the dataset's own predicates -- not "is it in ct_all.txt". Reusing them keeps the
    # two from drifting. (staticmethods: call them unbound.)
    is_ct = PreprocessedVolumeDataset._is_probably_ct_path
    is_mr = PreprocessedVolumeDataset._is_probably_mri_path
    anatomy = None
    if 4 in tasks:
        from cube.data.ct_anatomy import AnatomyIndex
        anatomy = AnatomyIndex()
        if len(anatomy) == 0:
            if not (args.anatomy_optional and args.metal_all_ct):
                raise SystemExit("metal requested but no anatomy records: run scripts/data/build_ct_anatomy.py")
            print(f"[shard {args.shard}] --anatomy-optional: no anatomy records, every volume gets abstract "
                  f"metal", flush=True)

    def tasks_for(path_str: str) -> tuple[int, ...]:
        p = Path(path_str)
        if is_ct(p):
            return tuple(t for t in tasks if t in CT_TASKS
                         and (t != 4 or args.metal_all_ct or path_str in anatomy))
        if is_mr(p):
            return tuple(t for t in tasks if t in MR_TASKS)
        return ()

    paths: list[str] = []
    for m in manifests:
        p = REPO / m if not Path(m).is_absolute() else Path(m)
        if not p.exists():
            print(f"[shard {args.shard}] manifest missing: {p}", file=sys.stderr)
            continue
        with p.open() as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and tasks_for(line):
                    paths.append(line)
    paths = list(dict.fromkeys(paths)) if args.manifest_order else sorted(set(paths))
    mine = paths[args.shard::args.num_shards]
    if args.reverse:
        mine = mine[::-1]
    if args.limit:
        mine = mine[: args.limit]
    if args.shard == 0:
        print(f"[cache] {len(paths):,} volumes x {args.realisations} realisations "
              f"x tasks {tasks} -> "
              f"{', '.join(f'k{k}:{root_of(k)}' for k in range(int(args.realisations)))}",
              flush=True)
    print(f"[shard {args.shard}] {len(mine):,} volumes", flush=True)
    if args.shard == 0 and not args.limit:
        import json as _json
        for k in range(int(args.k_start), int(args.realisations)):
            r = root_of(k); r.mkdir(parents=True, exist_ok=True)
            rec = {"profile": args.profile, "k": k, "tasks": list(tasks), "manifests": list(manifests),
                   "metal_all_ct": bool(args.metal_all_ct), "argv": sys.argv[1:],
                   "metal_variant": os.environ.get("METAL_VARIANT", "clinical"),
                   "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            f = r / f"PROFILE_k{k}.json"
            if f.exists():   # append-only: every launch keeps its own record
                f = r / f"PROFILE_k{k}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
            f.write_text(_json.dumps(rec, indent=1))

    recon_kwargs = dict(
        slice_densify=True, slice_densify_mode="nearest",
        motion_corruption_pct_range=(0.0, 30.0), motion_translation_std=10,
        motion_rotation_std=3, motion_n_seg_min=1, motion_n_seg_max=8,
        motion_preserve_center_pct=0.07, motion_sampling_scheme="piecewise_constant",
        motion_freq_encoding_dims=(0, 1, 2), motion_nufft_eps=1e-6,
        b0_shift_range=(1.0, 8.0), b0_phase_encoding_dims=(0, 1, 2),
        b1_bias_range=(0.7, 1.3), low_dose_fraction_range=(0.05, 0.25),
        wrap_acquisition="3d", wrap_phase_encoding_axes=None,
        metal_implant_types=("auto",),        # v4.1 anatomy-placed devices, as run_jepa_v4.sh
    )

    pool = ThreadPoolExecutor(max_workers=int(args.writer_threads))
    pending: list = []
    done = skipped = written = 0
    bytes_out = 0
    t_start = time.time()

    def flush(block_below: int = 64) -> None:
        nonlocal pending, bytes_out
        while len(pending) > block_below:
            bytes_out += pending.pop(0).result()

    def load(path_str: str):
        p = Path(path_str)
        if not p.is_absolute():
            p = REPO / p
        if not (resolve_nifti_path(p) if is_nifti_path(p) else resolve_npy_path(p)).exists():
            return None
        v = load_and_preprocess_volume(str(p), input_size=(256, 256, 256))[0]
        while v.ndim > 4:
            v = v[0]
        if v.ndim == 3:
            v = v[None]
        return v

    def targets_for(path_str: str):
        return [(tid, k) for tid in tasks_for(path_str)
                for k in range(int(args.k_start), int(args.realisations))
                if not dc.cache_path(root_of(k), tid, path_str, k).exists()]

    # One volume of lookahead, but only for volumes that still need an output (2026-10-22). The old lookahead loaded
    # EVERY volume and only then checked its outputs, so a resume / no-op pass -- or a pass over a list whose outputs
    # mostly arrived from elsewhere -- spent its whole time loading volumes it then skipped, with the GPU idle.
    prefetch = ThreadPoolExecutor(max_workers=1)

    def next_job(j: int):
        while j < len(mine):
            if targets_for(mine[j]):
                return j, prefetch.submit(load, mine[j])
            j += 1
        return len(mine), None

    next_report = int(args.report_every or 0)

    def report() -> None:
        nonlocal next_report
        if next_report and done >= next_report:
            el = time.time() - t_start
            rate = done / max(el, 1e-9)
            eta = (len(mine) - done) / max(rate, 1e-9)
            print(f"[shard {args.shard}] {done:,}/{len(mine):,}  {rate*3600:.0f} vol/h  "
                  f"skip={skipped:,} wrote={written:,} ({bytes_out/1e9:.1f} GB)  "
                  f"ETA {eta/3600:.1f} h", flush=True)
            while next_report <= done:
                next_report += int(args.report_every)

    j, fut = next_job(0)
    skipped += j
    done += j
    report()
    while j < len(mine):
        path_str = mine[j]
        vol = fut.result()
        nj, nfut = next_job(j + 1)
        targets = targets_for(path_str)   # re-check after the load: another writer may have filled it meanwhile
        if not targets:
            skipped += 1
        elif vol is not None:
            v = vol.to(device).float().unsqueeze(0)
            for tid, k in targets:
                # Seed per (volume, task, realisation) so realisation 0 and 1 differ, and so a
                # resumed build reproduces the same realisation it would have written first time.
                seed = int.from_bytes(
                    __import__("hashlib").sha1(f"{path_str}|{tid}|{k}".encode()).digest()[:4], "big")
                random.seed(seed); np.random.seed(seed % (2**32)); torch.manual_seed(seed)
                pp = Path(path_str)
                batch = {"volume": v, "task_id": torch.tensor([int(tid)], dtype=torch.long),
                         "modality": [PreprocessedVolumeDataset._infer_modality(pp)],
                         "sequence_type": [PreprocessedVolumeDataset._infer_sequence_type(pp)]}
                if int(tid) == 4:
                    batch["anatomy"] = [anatomy.raw(path_str)]
                rb = prepare_reconstruction_task_batch(
                    batch=batch, device=device, sparse_keep_levels=(2, 3, 4),
                    sparse_keep_weights=(1.0, 1.0, 1.0), non_blocking=False, **recon_kwargs)
                arr = rb.observed[0, 0].detach().to("cpu", torch.float16).numpy()
                pending.append(pool.submit(dc.write, dc.cache_path(root_of(k), tid, path_str, k), arr))
                written += 1
            flush()
        done += 1
        skipped += nj - j - 1
        done += nj - j - 1
        j, fut = nj, nfut
        report()

    flush(block_below=0)
    pool.shutdown(wait=True); prefetch.shutdown(wait=True)
    el = time.time() - t_start
    print(f"[shard {args.shard}] DONE {done:,} volumes in {el/3600:.2f} h  "
          f"wrote {written:,} files ({bytes_out/1e9:.1f} GB)  skipped {skipped:,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
