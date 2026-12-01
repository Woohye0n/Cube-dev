import faulthandler
import os
import random
import re
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler

from .reconstruction_tasks import (
    TASK_B0_INHOMOGENEITY,
    TASK_B1_INHOMOGENEITY,
    TASK_GIBBS_RINGING,
    TASK_SUSCEPTIBILITY,
    TASK_WRAP_AROUND,
    TASK_LOW_DOSE_CT,
    TASK_METAL_ARTIFACT,  # ===== NEW: Metal artifact task =====
    TASK_MOTION_ARTIFACT,
    TASK_MOTION_ARTIFACT_CT,
    TASK_SLICE_THICKNESS,
)
from . import degradation_cache as _degcache
from .volume_preprocessing import load_and_preprocess_volume


DEFAULT_TASK_SAMPLING_WEIGHTS: tuple[float, ...] = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
DEFAULT_TASK_IDS: tuple[int, ...] = (
    TASK_SLICE_THICKNESS,
    TASK_MOTION_ARTIFACT,
    TASK_B0_INHOMOGENEITY,
    TASK_B1_INHOMOGENEITY,
    TASK_METAL_ARTIFACT,
    TASK_LOW_DOSE_CT,
    TASK_MOTION_ARTIFACT_CT,
)


@dataclass(frozen=True)
class ReconstructionDataConfig:
    root: str | Path
    input_size: tuple[int, int, int] = (128, 128, 128)
    adaptive_input_size: bool = False
    adaptive_size_multiple: int = 32
    adaptive_max_size: Optional[tuple[int, int, int]] = None
    adaptive_min_size: Optional[tuple[int, int, int]] = None
    task_sampling_weights: tuple[float, ...] = DEFAULT_TASK_SAMPLING_WEIGHTS
    task_ids: tuple[int, ...] = DEFAULT_TASK_IDS
    ct_sample_weight: int = 1
    max_samples: Optional[int] = None
    max_read_retries: int = 16
    val_ratio: float = 0.1
    batch_size: int = 1
    num_workers: int = 0
    prefetch_factor: Optional[int] = None
    persistent_workers: bool = False
    pin_memory: bool = False
    dataloader_timeout_seconds: float = 0.0
    seed: int = 0
    # v4.1 metal: anatomy records (cube/data/ct_anatomy.py). With metal_requires_anatomy the
    # metal task is only drawn for volumes that have a record, and the record travels with the
    # sample so the device is placed in real anatomy. Empty ct_anatomy = the default files.
    ct_anatomy: str = ""
    metal_requires_anatomy: bool = False
    # 2026-10-21 strong profile: draw metal on EVERY CT volume (named devices where a record exists,
    # abstract shapes elsewhere) and read the metal cache for all of them (the s2 cache covers all CT).
    # False = the v4.1 gate above, unchanged.
    metal_all_ct: bool = False
    # 2026-10-21: a salt for WHICH training samples a run draws (the fractional source-multiplier Bernoulli
    # draw, the balanced sampler's shuffle and its per-step task draws). 0 = every run so far (the same
    # subset and order as v4.4); the validation split stays on `seed` either way.
    sample_salt: int = 0
    # Hand each DDP rank the same synthesis cost per step (BalancedTaskBatchSampler). Off = the
    # plain DistributedSampler with tasks drawn independently inside the loader workers.
    balanced_task_assignment: bool = False
    # Per-source factors on the training sampling weight, as (path component, factor) pairs, applied
    # after ct_sample_weight (_expand_indices_by_source_weight). Empty = the plain CT weight (every run
    # up to v4.3).
    source_sample_multipliers: tuple[tuple[str, float], ...] = ()
    # Roots / manifests whose volumes join TRAINING only, appended after the train/val split of `root`
    # was drawn, so the validation set stays exactly that of `root` (v4.4: downstream train + val images).
    extra_train_roots: tuple[str, ...] = ()
    # 2026-10-23: reformat every loaded volume (and its cached degraded copy, with the same transform)
    # onto one physical grid -- RAS+ orientation, isotropic `reformat_spacing_mm`, centre crop / pad to
    # `reformat_size`^3 (cube/data/geometry_reformat.py). 0 = off (the loader's whole-volume cube, every
    # run so far). input_size is then only the LOADING grid (the cache's 256^3).
    reformat_spacing_mm: float = 0.0
    reformat_size: int = 0


# Stall diagnostics, off unless CUBE_STALL_DUMP_DIR is set. The JEPA v4.1 run lost its step-20000
# and step-30000 validations (2026-10-08/09) to a DataLoader that delivered nothing for 1200 s on every
# rank, with no worker dead and nothing in the log to say where the workers were stuck. With it on,
# every loader worker appends to <dir>/rank<R>_<split>_w<id>.log:
#   - a header line when it starts,
#   - every thread's Python stack if one sample takes longer than CUBE_STALL_DUMP_S (300 s) to
#     load (faulthandler's C-level timer, so it fires even if the worker is stuck holding the GIL),
#   - every thread's Python stack on SIGUSR1, which report_stalled_loader() sends to each worker of a
#     loader that timed out.
_STALL_DIR = os.environ.get("CUBE_STALL_DUMP_DIR", "").strip()
_STALL_S = float(os.environ.get("CUBE_STALL_DUMP_S", "") or 300.0)
_stall_file = None  # per worker process; opened by _arm_stall_diagnostics


def _arm_stall_diagnostics(worker_id: int) -> None:
    global _stall_file
    if not _STALL_DIR:
        return
    info = torch.utils.data.get_worker_info()
    split = getattr(getattr(info, "dataset", None), "split_name", "data")
    rank = os.environ.get("RANK", "0")
    Path(_STALL_DIR).mkdir(parents=True, exist_ok=True)
    _stall_file = open(Path(_STALL_DIR) / f"rank{rank}_{split}_w{worker_id}.log", "a", buffering=1)
    _stall_file.write(f"=== worker start {time.strftime('%F %T', time.gmtime())} UTC pid={os.getpid()} "
                      f"rank={rank} split={split} worker={worker_id}\n")
    faulthandler.register(signal.SIGUSR1, file=_stall_file, all_threads=True)


def report_stalled_loader(loader_iter: Any, tag: str) -> None:
    """Record where a timed-out DataLoader's workers and this process's threads are, then stop it.

    Called in the training process right after the loader raised its timeout: prints each worker's
    pid / liveness, asks every live worker for a stack dump (SIGUSR1, see _arm_stall_diagnostics),
    dumps this process's threads (the pin-memory thread lives here) to <dir>/rank<R>_main.log, and
    shuts the workers down so training can go on without them.
    """
    rank = os.environ.get("RANK", "0")
    workers = list(getattr(loader_iter, "_workers", []) or [])
    states = [f"{w.pid}:{'alive' if w.is_alive() else f'exit={w.exitcode}'}" for w in workers]
    print(f"[stall] rank {rank} {tag}: {len(workers)} workers [{' '.join(states)}]", flush=True)
    if _STALL_DIR:
        for w in workers:
            if w.is_alive():
                try:
                    os.kill(w.pid, signal.SIGUSR1)
                except OSError:
                    pass
        Path(_STALL_DIR).mkdir(parents=True, exist_ok=True)
        with open(Path(_STALL_DIR) / f"rank{rank}_main.log", "a") as f:
            f.write(f"=== {tag} {time.strftime('%F %T', time.gmtime())} UTC pid={os.getpid()} "
                    f"workers=[{' '.join(states)}]\n")
            f.flush()
            faulthandler.dump_traceback(file=f, all_threads=True)
        time.sleep(3)  # let the workers write their dumps before they are terminated
        print(f"[stall] rank {rank}: stack dumps in {_STALL_DIR}", flush=True)
    shutdown = getattr(loader_iter, "_shutdown_workers", None)
    if shutdown is not None:
        try:
            shutdown()
        except Exception as exc:  # noqa: BLE001 - diagnostics must not take the run down
            print(f"[stall] rank {rank}: worker shutdown raised {type(exc).__name__}: {exc}", flush=True)


def seed_dataloader_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    _arm_stall_diagnostics(worker_id)


class PreprocessedVolumeDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        input_size: tuple[int, int, int] = (128, 128, 128),
        adaptive_input_size: bool = False,
        adaptive_size_multiple: int = 32,
        adaptive_max_size: Optional[tuple[int, int, int]] = None,
        adaptive_min_size: Optional[tuple[int, int, int]] = None,
        task_sampling_weights: tuple[float, ...] = DEFAULT_TASK_SAMPLING_WEIGHTS,
        task_ids: tuple[int, ...] = DEFAULT_TASK_IDS,
        max_samples: Optional[int] = None,
        max_read_retries: int = 16,
        ct_anatomy: str = "",
        metal_requires_anatomy: bool = False,
        metal_all_ct: bool = False,
        reformat_spacing_mm: float = 0.0,
        reformat_size: int = 0,
    ) -> None:
        self.root = root
        self.reformat_spacing_mm = float(reformat_spacing_mm)
        self.reformat_size = int(reformat_size)
        self._reformat = self.reformat_spacing_mm > 0 and self.reformat_size > 0
        self._reformat_ct_misses = 0
        self.roots = self._resolve_roots(root)
        self.input_size = tuple(int(v) for v in input_size)
        self.adaptive_input_size = bool(adaptive_input_size)
        self.adaptive_size_multiple = int(adaptive_size_multiple)
        self.adaptive_max_size = (
            tuple(int(v) for v in adaptive_max_size)
            if adaptive_max_size is not None
            else self.input_size
        )
        self.adaptive_min_size = (
            tuple(int(v) for v in adaptive_min_size)
            if adaptive_min_size is not None
            else self.input_size
        )
        # Degradation cache (low_dose / motion_ct). Off when the root does not exist, so a
        # container that lost /tmp trains on live synthesis rather than failing.
        self._degcache_roots = _degcache.DEFAULT_ROOTS
        self._degcache_root = _degcache.DEFAULT_ROOT
        # ANY root being present is enough: realisations live on different filesystems and a
        # miss on one falls through to the other, then to live synthesis.
        self._degcache_k = (int(_degcache.DEFAULT_REALISATIONS)
                            if _degcache.any_root_exists() else 0)
        self.task_ids = tuple(int(v) for v in task_ids)
        task_weights = tuple(float(v) for v in task_sampling_weights)
        if len(self.task_ids) != len(task_weights):
            raise ValueError(
                "task_ids and task_sampling_weights must have the same length, "
                f"got {len(self.task_ids)} and {len(task_weights)}"
            )
        task_weight_sum = max(float(sum(task_weights)), 1e-8)
        self.task_sampling_probs = tuple(float(v) / task_weight_sum for v in task_weights)
        self.max_read_retries = max(1, int(max_read_retries))
        self.paths: list[Path] = []
        for root_path in self.roots:
            self.paths.extend(self._collect_volume_paths(root_path))
        self.paths = sorted(set(self.paths))
        self._bad_paths: set[Path] = set()
        # Built once here, before the DataLoader forks, so the workers share the offsets table
        # copy-on-write; a record is read from disk only when a metal sample needs it.
        self.metal_requires_anatomy = bool(metal_requires_anatomy)
        self.metal_all_ct = bool(metal_all_ct)
        if self.metal_all_ct and not self.metal_requires_anatomy:
            # metal_all_ct reads the device cache (named devices + abstract shapes) and must place named
            # devices on a live miss too, which needs the anatomy index (--metal-implant-types auto).
            raise ValueError("metal_all_ct needs metal_requires_anatomy (--metal-implant-types auto)")
        self._anatomy = None
        if self.metal_requires_anatomy:
            from .ct_anatomy import DEFAULT_ANATOMY_FILES, AnatomyIndex
            files = ([f for f in str(ct_anatomy).split(",") if f.strip()]
                     if str(ct_anatomy).strip() else list(DEFAULT_ANATOMY_FILES))
            self._anatomy = AnatomyIndex(files)
            if len(self._anatomy) == 0:
                raise FileNotFoundError(
                    f"metal_requires_anatomy is set but no anatomy records were found in {files}; "
                    f"build them with scripts/data/build_ct_anatomy.py")
            n_ct = sum(1 for p_ in self.paths if self._is_probably_ct_path(p_))
            n_an = sum(1 for p_ in self.paths if p_ in self._anatomy)
            if self.metal_all_ct:
                print(f"[data] metal task on ALL {n_ct} CT volumes (metal_all_ct): named devices on the {n_an} "
                      f"with an anatomy record, abstract shapes on the rest ({len(self._anatomy)} records in "
                      f"{len(self._anatomy.files)} files)", flush=True)
            else:
                print(f"[data] metal task limited to volumes with anatomy: {n_an}/{n_ct} CT volumes "
                      f"({len(self._anatomy)} records in {len(self._anatomy.files)} files)", flush=True)

        if self._reformat:
            # CT .npy volumes lost their NIfTI headers; their geometry is the anatomy record's.
            if self._anatomy is None:
                from .ct_anatomy import DEFAULT_ANATOMY_FILES, AnatomyIndex
                files = ([f for f in str(ct_anatomy).split(",") if f.strip()]
                         if str(ct_anatomy).strip() else list(DEFAULT_ANATOMY_FILES))
                self._anatomy = AnatomyIndex(files)
            from .volume_preprocessing import is_npy_path
            no_geom = [p_ for p_ in self.paths if is_npy_path(p_) and p_ not in self._anatomy]
            if no_geom:
                raise ValueError(
                    f"reformat needs a geometry for every .npy volume: {len(no_geom)} have no anatomy record "
                    f"(e.g. {no_geom[0]}); use a manifest of record volumes only")
            print(f"[data] reformat: RAS+ (S, R, A), {self.reformat_spacing_mm:g} mm, centre crop / pad "
                  f"{self.reformat_size}^3 from the {self.input_size} loading grid; .npy geometry from "
                  f"{len(self._anatomy)} anatomy records", flush=True)

        if not self.paths:
            roots_text = ", ".join(str(p) for p in self.roots)
            raise FileNotFoundError(
                f"No .npy / .nii.gz volume files found under dataset roots in: {roots_text}"
            )
        if max_samples is not None:
            self.paths = self.paths[:max_samples]

    @staticmethod
    def _is_probably_ct_path(path: Path) -> bool:
        parts_lower = {part.lower() for part in path.parts}
        name_lower = path.name.lower()
        return (
            "ct-rate" in parts_lower
            or "ct_rate" in parts_lower
            or "ct" in parts_lower
            or "computed_tomography" in parts_lower
            or "computed-tomography" in parts_lower
            or "imagestr_ct" in parts_lower
            or name_lower.startswith("ct_")
            or name_lower.startswith("ct-")
        )

    @classmethod
    def _is_probably_mri_path(cls, path: Path) -> bool:
        return not cls._is_probably_ct_path(path)

    @classmethod
    def _infer_modality(cls, path: Path) -> str:
        return "ct" if cls._is_probably_ct_path(path) else "mr"

    @classmethod
    def _infer_sequence_type(cls, path: Path) -> str:
        """Best-effort acquisition family used by the clinical v2 forward models."""
        if cls._is_probably_ct_path(path):
            return "ct"
        tokens = {
            token
            for part in path.parts
            for token in re.split(r"[^a-z0-9]+", part.lower())
            if token
        }
        if tokens.intersection(
            {"epi", "dwi", "dw", "diff", "diffusion", "adc", "bold", "fmri", "fa", "md"}
        ):
            return "epi"
        if tokens.intersection(
            {"t1", "t1w", "mprage", "spgr", "bravo", "tfe", "irspgr"}
        ):
            return "spgr_t1w"
        return "structural"

    def _sample_task_id_for_path(self, path: Path, rng: "np.random.Generator | None" = None) -> int:
        # If CT motion (sinogram) is an active task, route motion by modality: CT volumes get
        # the CT-motion task, MRI volumes the (k-space) MRI-motion task. Backward compatible:
        # when CT motion is not enabled, MRI motion stays applicable to all modalities.
        ct_motion_enabled = any(
            int(tid) == TASK_MOTION_ARTIFACT_CT and float(p) > 0.0
            for tid, p in zip(self.task_ids, self.task_sampling_probs)
        )
        is_ct = self._is_probably_ct_path(path)
        eligible_pairs = [
            (task_id, task_prob)
            for task_id, task_prob in zip(self.task_ids, self.task_sampling_probs)
            if not (
                int(task_id) in {
                    TASK_B0_INHOMOGENEITY,
                    TASK_B1_INHOMOGENEITY,
                    TASK_GIBBS_RINGING,
                    TASK_WRAP_AROUND,
                    TASK_SUSCEPTIBILITY,
                }
                and not self._is_probably_mri_path(path)
            )
            and not (
                int(task_id) in {TASK_METAL_ARTIFACT, TASK_LOW_DOSE_CT}
                and not is_ct
            )
            and not (int(task_id) == TASK_MOTION_ARTIFACT_CT and not is_ct)
            and not (int(task_id) == TASK_MOTION_ARTIFACT and is_ct and ct_motion_enabled)
            and not (int(task_id) == TASK_METAL_ARTIFACT and self.metal_requires_anatomy
                     and not self.metal_all_ct and path not in self._anatomy)
        ]
        if not eligible_pairs:
            raise ValueError(f"No eligible reconstruction task is available for path: {path}")
        eligible_task_ids = [int(task_id) for task_id, _ in eligible_pairs]
        eligible_probs = np.asarray([float(task_prob) for _, task_prob in eligible_pairs], dtype=np.float64)
        if float(eligible_probs.sum()) <= 0.0:
            raise ValueError(
                "Eligible task sampling weights must contain at least one positive value. "
                f"path={path} task_ids={eligible_task_ids}"
            )
        eligible_probs = eligible_probs / eligible_probs.sum()
        choose = rng.choice if rng is not None else np.random.choice
        return int(choose(eligible_task_ids, p=eligible_probs))

    @staticmethod
    def _resolve_roots(root: str | Path) -> list[Path]:
        if isinstance(root, Path):
            roots = [root]
        else:
            roots = [Path(part.strip()) for part in str(root).split(",") if part.strip()]
        if not roots:
            raise ValueError("Expected at least one dataset root")
        missing = [str(p) for p in roots if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Dataset root not found: {', '.join(missing)}")
        return roots

    @staticmethod
    def _collect_volume_paths(root: Path) -> list[Path]:
        """Volumes under ``root``.

        ``root`` may be a directory (globbed for preprocessed ``.npy`` first, falling back to raw
        NIfTI) or a manifest text file with one volume path per line. Manifests exist because
        rglob over the raw MR-RATE / OpenMind trees (~2M files on GPFS) is far too slow to run at
        every rank's start-up; see ``scripts/data/build_raw_nifti_manifests.py``.
        """
        if root.is_file():
            with root.open() as handle:
                return [
                    Path(line.strip())
                    for line in handle
                    if line.strip() and not line.lstrip().startswith("#")
                ]
        npy_paths = sorted(path for path in root.rglob("*.npy") if path.is_file())
        if npy_paths:
            return npy_paths
        return sorted(
            path
            for pattern in ("*.nii.gz", "*.nii")
            for path in root.rglob(pattern)
            if path.is_file()
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: "int | tuple[int, int]") -> dict[str, Any]:
        if _stall_file is None:
            return self._load_item(idx)
        faulthandler.dump_traceback_later(_STALL_S, repeat=False, file=_stall_file)
        try:
            return self._load_item(idx)
        finally:
            faulthandler.cancel_dump_traceback_later()

    def _reformat_sample(self, sample: dict[str, Any], path: Path, meta: dict[str, Any]) -> None:
        """Attach the loader-grid -> world map for the RAS+ / isotropic / centre-crop reformat, which the
        training step applies on the GPU to the clean volume and its cached degraded copy alike
        (geometry_reformat.reformat_batch_), and the native matrix on the output grid (Gibbs)."""
        from .geometry_reformat import loader_grid_to_world, native_shape_on_grid
        from .volume_preprocessing import is_npy_path

        if is_npy_path(path):
            rec = self._anatomy.get(path) if self._anatomy is not None else None
            if rec is None:
                raise ValueError(f"no anatomy record (geometry) for {path}")
            affine, shape_xyz = rec["affine_src"], rec["shape_src"]
        else:
            affine, shape_xyz = meta["affine"], meta["orig_shape_xyz"]
        grid = tuple(int(v) for v in sample["volume"].shape[-3:])
        sample["reformat_t"] = torch.from_numpy(np.asarray(loader_grid_to_world(affine, shape_xyz, grid),
                                                           dtype=np.float64))
        sample["native_shape"] = torch.tensor(
            native_shape_on_grid(affine, spacing_mm=self.reformat_spacing_mm, size=self.reformat_size),
            dtype=torch.long)
        # The CT tasks (metal / low dose / CT motion) are physical projections of the WHOLE cross-section
        # and are only ever synthesised on the loading grid (the cache). A miss cannot be synthesised on the
        # reformatted crop, so that sample falls back to the slice task (counted; the caches cover 100%).
        tid = int(sample["task_id"])
        if "cached_observed" not in sample and tid in (TASK_METAL_ARTIFACT, 5, 6):
            self._reformat_ct_misses += 1
            if self._reformat_ct_misses <= 20 or self._reformat_ct_misses % 1000 == 0:
                print(f"[data] reformat: no cached task {tid} for {path} -> slice task "
                      f"(misses in this worker: {self._reformat_ct_misses})", flush=True)
            sample["task_id"] = torch.tensor(TASK_SLICE_THICKNESS, dtype=torch.long)
            sample.pop("anatomy", None)

    def _load_item(self, idx: "int | tuple[int, int]") -> dict[str, Any]:
        # (index, task_id) from BalancedTaskBatchSampler: the task was drawn for exactly this path
        # with the same eligibility rules, so it is used as is. A retry onto another path (the
        # first one was unreadable) draws its own task, since the forced one may not apply there.
        forced_task: Optional[int] = None
        if isinstance(idx, (tuple, list)):
            idx, forced_task = int(idx[0]), int(idx[1])
        n = len(self.paths)
        last_err: Optional[Exception] = None
        for offset in range(self.max_read_retries):
            path = self.paths[(idx + offset) % n]
            if path in self._bad_paths:
                continue
            try:
                volume, _meta = load_and_preprocess_volume(
                    path,
                    input_size=self.input_size,
                    adaptive_input_size=self.adaptive_input_size,
                    adaptive_size_multiple=self.adaptive_size_multiple,
                    adaptive_max_size=self.adaptive_max_size,
                    adaptive_min_size=self.adaptive_min_size,
                )
                task_id = (forced_task if forced_task is not None and offset == 0
                           else self._sample_task_id_for_path(path))
                sample = {
                    "volume": volume.squeeze(0).contiguous(),
                    "task_id": torch.tensor(task_id, dtype=torch.long),
                    "path": str(path),
                    "modality": self._infer_modality(path),
                    "sequence_type": self._infer_sequence_type(path),
                    # Matrix the scan was acquired at. Every volume here is resampled to a cube,
                    # and a random sample of 20 OpenMind scans had 20/20 with at least one native
                    # axis under 256 (the FA/MD maps are 112x112x60). Gibbs truncation is a
                    # fraction of the ACQUIRED matrix, so the number has to travel with the
                    # volume; the loader already returns it and this dataset used to drop it.
                    "native_shape": torch.tensor(
                        [int(v) for v in _meta.get("orig_shape_dhw", self.input_size)],
                        dtype=torch.long),
                }
                if int(task_id) == TASK_METAL_ARTIFACT and self._anatomy is not None:
                    sample["anatomy"] = self._anatomy.raw(path)
                # Pre-synthesised low_dose / motion_ct, if the cache has this volume. Read in the
                # worker process, so the decompress (0.05 s) runs on one of the 14 loader threads
                # instead of inside the training step where it would be serial with the GPU.
                # A miss returns None and the task is synthesised live exactly as before, which is
                # what makes a partially built cache safe to train against.
                # The metal cache holds v4.1 ANATOMY-PLACED devices, so only a run that draws those
                # (metal_requires_anatomy) may read it; a run on the abstract geometry must not.
                if self._degcache_k > 0 and not (int(task_id) == TASK_METAL_ARTIFACT
                                                 and not self.metal_requires_anatomy
                                                 and not self.metal_all_ct):
                    cached = _degcache.load_for(None, int(task_id), str(path),
                                                self._degcache_k, roots=self._degcache_roots)
                    if cached is not None:
                        sample["cached_observed"] = torch.from_numpy(cached.astype("float32"))
                if self._reformat:
                    self._reformat_sample(sample, path, _meta)
                return sample
            except Exception as exc:  # noqa: BLE001 - a single unreadable volume must not kill the run
                # Raw NIfTI corpora contain the occasional truncated/corrupt file, and the failure
                # mode depends on the reader: zlib.error (bad gzip stream), struct.error (short
                # header), nibabel's own errors, ... A narrow tuple here killed a 5-hour 8-GPU run
                # on `zlib.error: Error -3 while decompressing data`, so skip and move on.
                self._bad_paths.add(path)
                last_err = exc
                if len(self._bad_paths) <= 20 or len(self._bad_paths) % 100 == 0:
                    print(
                        f"[data] skipping unreadable volume ({type(exc).__name__}: {exc}) "
                        f"path={path} total_bad={len(self._bad_paths)}",
                        flush=True,
                    )
                continue
        raise RuntimeError(
            f"Failed to read valid volume after {self.max_read_retries} retries. bad_paths={len(self._bad_paths)}"
        ) from last_err


class IndexSubsetDataset(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int]) -> None:
        self.dataset = dataset
        self.indices = [int(idx) for idx in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: "int | tuple[int, int]") -> dict[str, Any]:
        if isinstance(idx, (tuple, list)):          # (index, task_id) from a task-aware sampler
            return self.dataset[(self.indices[int(idx[0])], int(idx[1]))]
        return self.dataset[self.indices[int(idx)]]


# Per-volume cost (s) of the degradations synthesised INSIDE the training step, measured in the
# v4.1 JEPA run itself (8x B200, 256^3, clinical_v2; logs/bench_balance, 2026-10-08): MRI motion
# 1.2-3.5 s (median ~3; the NUFFT adjoint), B0 0.53 s, susceptibility 0.13 s, the rest 0.03-0.06 s.
# Only the order and the ratios matter -- they decide which rank takes which sample. CT low_dose /
# motion_ct / metal cost _CHEAP_S when served from the degradation cache; the live figures below
# apply to a miss.
TASK_SYNTH_COST_S: dict[int, float] = {
    TASK_MOTION_ARTIFACT: 2.8,
    TASK_B0_INHOMOGENEITY: 0.55,
    TASK_SUSCEPTIBILITY: 0.13,
    TASK_METAL_ARTIFACT: 7.9,          # live only -- a cache hit costs _CHEAP_S
    TASK_LOW_DOSE_CT: 7.7,             # live only
    TASK_MOTION_ARTIFACT_CT: 2.4,      # live only
}
_CHEAP_S = 0.04

VAL_LOADER_TIMEOUT_S = 600.0


class BalancedTaskBatchSampler(Sampler):
    """Per-rank batch sampler that gives every DDP rank the same synthesis cost in each step.

    Degradations are synthesised inside the training step, so a rank whose batch drew MRI motion
    (1.3 s/volume) or B0 (0.9 s) finishes late and the other ranks wait for it at the gradient
    all-reduce: every step paid for its most expensive rank, about 2.8 s of a 5.5 s step against a
    1.3 s per-rank mean (2026-10-08 profile of the v4.1 run).

    The training data is unchanged. Step ``s`` covers exactly the 48 (world x batch) samples a
    DistributedSampler(shuffle, drop_last, seed 0) would give it -- the same permutation, the same
    contiguous block -- and each sample's task is drawn with the dataset's own eligibility rules
    and weights. Only the assignment of samples to ranks changes: the tasks are drawn from an RNG
    seeded by (task_seed, epoch, step), identical on every rank, then the block is split
    longest-processing-time-first into equal-size groups of near-equal cost. Every rank computes
    the same split and takes its own group, so no communication is needed. Gradients are averaged
    over all ranks, so which rank holds which sample does not change the update.
    """

    def __init__(self, dataset: IndexSubsetDataset, num_replicas: int, rank: int,
                 batch_size: int, seed: int = 0, task_seed: int = 0) -> None:
        if not isinstance(dataset, IndexSubsetDataset):
            raise TypeError("BalancedTaskBatchSampler needs the IndexSubsetDataset train split")
        self.dataset = dataset
        self.base = dataset.dataset
        self.num_replicas, self.rank = int(num_replicas), int(rank)
        self.batch_size = int(batch_size)
        self.seed, self.task_seed = int(seed), int(task_seed)
        self.num_samples = len(dataset) // self.num_replicas          # DistributedSampler, drop_last
        self.total_size = self.num_samples * self.num_replicas
        self.steps = self.num_samples // self.batch_size              # DataLoader, drop_last
        self.epoch = 0
        self.skip_batches, self.skip_epoch = 0, -1
        cached = set(int(t) for t in _degcache.CACHED_TASK_IDS) if self.base._degcache_k > 0 else set()
        if not (self.base.metal_requires_anatomy or self.base.metal_all_ct):   # metal cache = devices only
            cached.discard(int(TASK_METAL_ARTIFACT))
        self._cached = cached
        self._synth_costs = dict(TASK_SYNTH_COST_S)
        if os.environ.get("CUBE_RAS_BALANCE", "0") == "1":
            if self.base.reformat_size != 160 or self.base.reformat_spacing_mm != 2.0:
                raise ValueError("CUBE_RAS_BALANCE is calibrated for RAS+ 2 mm / 160^3 only")
            # 2026-10-23, 8x B200, current clinical_v2 profile: MRI motion and B0
            # each take ~0.256 s/volume (640 steady-state observations, R^2=0.894).
            # The old 256^3 estimate overweights motion 5:1, concentrating B0 on
            # the last ranks. Only relative costs matter; keep the same global
            # samples/tasks and equalize the two live tasks for this input grid.
            self._synth_costs[TASK_B0_INHOMOGENEITY] = self._synth_costs[TASK_MOTION_ARTIFACT]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _skipping(self) -> bool:
        return self.skip_batches > 0 and self.epoch == self.skip_epoch

    def __len__(self) -> int:
        return max(self.steps - self.skip_batches, 0) if self._skipping() else self.steps

    def cost(self, task_id: int) -> float:
        task_id = int(task_id)
        return _CHEAP_S if task_id in self._cached else self._synth_costs.get(task_id, _CHEAP_S)

    def split(self, costs: list[float]) -> list[list[int]]:
        """Longest-processing-time-first into num_replicas groups of batch_size. Deterministic."""
        loads = [0.0] * self.num_replicas
        groups: list[list[int]] = [[] for _ in range(self.num_replicas)]
        for j in sorted(range(len(costs)), key=lambda j: (-costs[j], j)):
            r = min((r for r in range(self.num_replicas) if len(groups[r]) < self.batch_size),
                    key=lambda r: (loads[r], r))
            groups[r].append(j)
            loads[r] += costs[j]
        return groups

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(len(self.dataset), generator=g).tolist()[: self.total_size]
        width = self.num_replicas * self.batch_size
        for step in range(self.skip_batches if self._skipping() else 0, self.steps):
            block = perm[step * width:(step + 1) * width]
            rng = np.random.default_rng((self.task_seed, self.epoch, step))
            tasks = [self.base._sample_task_id_for_path(self.base.paths[self.dataset.indices[i]], rng)
                     for i in block]
            group = self.split([self.cost(t) for t in tasks])[self.rank]
            yield [(block[j], tasks[j]) for j in group]


def _expand_indices_by_ct_weight(
    dataset: PreprocessedVolumeDataset,
    indices: list[int],
    ct_sample_weight: int,
) -> list[int]:
    ct_sample_weight = max(1, int(ct_sample_weight))
    if ct_sample_weight <= 1:
        return list(indices)
    expanded: list[int] = []
    for idx in indices:
        idx = int(idx)
        path = dataset.paths[idx]
        repeat = ct_sample_weight if dataset._is_probably_ct_path(path) else 1
        expanded.extend([idx] * repeat)
    return expanded


def parse_source_multipliers(items: Any) -> tuple[tuple[str, float], ...]:
    """['MR-RATE=0.5', 'downstream_pretrain=10'] -> (('MR-RATE', 0.5), ('downstream_pretrain', 10.0))."""
    out: list[tuple[str, float]] = []
    for item in items or ():
        name, sep, value = str(item).partition("=")
        name = name.strip()
        if not sep or not name or "/" in name:
            raise ValueError(f"a source multiplier is NAME=FACTOR with NAME one path component, got {item!r}")
        factor = float(value)
        if not np.isfinite(factor) or factor < 0:
            raise ValueError(f"a source multiplier factor must be finite and >= 0, got {item!r}")
        if any(n == name for n, _ in out):
            raise ValueError(f"source multiplier {name!r} given twice")
        out.append((name, factor))
    return tuple(out)


def _expand_indices_by_source_weight(
    dataset: PreprocessedVolumeDataset,
    indices: list[int],
    ct_sample_weight: int,
    source_multipliers: tuple[tuple[str, float], ...],
    seed: int,
    salt: int = 0,
) -> tuple[list[int], dict[str, list[int]]]:
    """Training index list with per-source sampling rates.

    A volume's weight is (ct_sample_weight if CT else 1) times the factor of every rule whose NAME is
    one of its path components (exact match: 'MR-RATE', 'Merlin', 'downstream_pretrain', ...). A
    weight k + f (0 <= f < 1) puts the index in k times and once more with probability f, drawn from
    a generator seeded by ``seed`` alone, so every rank builds the same list. Only the training
    indices come through here; the validation split is unchanged. Returns the list and, per rule,
    [volumes matched, entries they got]. A rule that matches no volume is an error (a typo would
    otherwise change nothing silently).
    """
    ct_sample_weight = max(1, int(ct_sample_weight))
    rules = [(str(n), float(f)) for n, f in source_multipliers]
    rng = np.random.default_rng([int(seed), 0x50AC] + ([int(salt)] if int(salt) else []))
    stats = {n: [0, 0] for n, _ in rules}
    expanded: list[int] = []
    for idx in indices:
        idx = int(idx)
        path = dataset.paths[idx]
        weight = float(ct_sample_weight if dataset._is_probably_ct_path(path) else 1)
        parts = path.parts
        matched = [n for n, _ in rules if n in parts]
        for n, f in rules:
            if n in parts:
                weight *= f
        repeat = int(weight + 1e-9)
        if weight - repeat > 1e-9 and rng.random() < weight - repeat:
            repeat += 1
        for n in matched:
            stats[n][0] += 1
            stats[n][1] += repeat
        expanded.extend([idx] * repeat)
    unmatched = [n for n, (vols, _) in stats.items() if vols == 0]
    if unmatched:
        raise ValueError(f"source multiplier(s) {unmatched} match no training volume path component")
    return expanded, stats


def _append_extra_train_paths(
    dataset: PreprocessedVolumeDataset,
    config: ReconstructionDataConfig,
    rank: int,
) -> list[int]:
    """Append the volumes of config.extra_train_roots to dataset.paths and return their indices.

    Called after the train/val split of the main roots was drawn: the main paths keep their order and
    indices, so the validation subset is unchanged, and the new volumes are training-only. A path the
    dataset already holds is not added twice.
    """
    if not config.extra_train_roots:
        return []
    have = set(dataset.paths)
    new: list[Path] = []
    for root in config.extra_train_roots:
        for p in dataset._collect_volume_paths(Path(root)):
            if p not in have:
                have.add(p)
                new.append(p)
    start = len(dataset.paths)
    dataset.paths.extend(new)
    if rank == 0:
        n_ct = sum(1 for p in new if dataset._is_probably_ct_path(p))
        print(f"[data] extra training-only volumes: {len(new)} (CT {n_ct} / MR {len(new) - n_ct}) from "
              f"{', '.join(str(r) for r in config.extra_train_roots)}; validation unchanged", flush=True)
    return list(range(start, start + len(new)))


def _expand_train_indices(
    dataset: PreprocessedVolumeDataset,
    indices: list[int],
    config: ReconstructionDataConfig,
    rank: int,
) -> list[int]:
    indices = list(indices) + _append_extra_train_paths(dataset, config, rank)
    if not config.source_sample_multipliers:
        return _expand_indices_by_ct_weight(dataset, indices, config.ct_sample_weight)
    expanded, stats = _expand_indices_by_source_weight(
        dataset, indices, config.ct_sample_weight, config.source_sample_multipliers, config.seed,
        salt=int(getattr(config, "sample_salt", 0)))
    if rank == 0:
        base = len(_expand_indices_by_ct_weight(dataset, indices, config.ct_sample_weight))
        rules = ", ".join(f"{n} x{f:g}: {stats[n][0]} volumes -> {stats[n][1]} entries"
                          for n, f in config.source_sample_multipliers)
        print(f"[data] source sample multipliers ({rules}); train list {len(expanded)} entries "
              f"(CT weight {config.ct_sample_weight} alone: {base})", flush=True)
    return expanded


def collate_reconstruction_samples(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Expected a non-empty batch")
    collated = {
        "volume": torch.stack([sample["volume"] for sample in batch], dim=0),
        "task_id": torch.stack([sample["task_id"] for sample in batch], dim=0).view(-1),
    }
    if all("path" in sample for sample in batch):
        collated["path"] = [str(sample["path"]) for sample in batch]
    if all("modality" in sample for sample in batch):
        collated["modality"] = [str(sample["modality"]) for sample in batch]
    if all("sequence_type" in sample for sample in batch):
        collated["sequence_type"] = [str(sample["sequence_type"]) for sample in batch]
    if all("native_shape" in sample for sample in batch):
        collated["native_shape"] = torch.stack([sample["native_shape"] for sample in batch], dim=0)
    if all("reformat_t" in sample for sample in batch):
        collated["reformat_t"] = torch.stack([sample["reformat_t"] for sample in batch], dim=0)
    if any("anatomy" in sample for sample in batch):
        collated["anatomy"] = [str(sample.get("anatomy", "")) for sample in batch]
    # Cache hits are per-sample, so this cannot be a plain stack: carry a [B] presence mask and a
    # dense tensor whose rows are only meaningful where the mask is set.
    hits = [("cached_observed" in s) for s in batch]
    if any(hits):
        ref = next(s["cached_observed"] for s in batch if "cached_observed" in s)
        stacked = torch.zeros((len(batch), *ref.shape), dtype=ref.dtype)
        for i, s in enumerate(batch):
            if hits[i]:
                stacked[i] = s["cached_observed"]
        collated["cached_observed"] = stacked
        collated["cached_observed_mask"] = torch.tensor(hits, dtype=torch.bool)
    return collated


def build_dataloaders(
    config: ReconstructionDataConfig,
    is_distributed: bool,
    rank: int,
    world_size: int,
) -> tuple[DataLoader, DataLoader]:
    dataset = PreprocessedVolumeDataset(
        root=config.root,
        input_size=config.input_size,
        adaptive_input_size=config.adaptive_input_size,
        adaptive_size_multiple=config.adaptive_size_multiple,
        adaptive_max_size=config.adaptive_max_size,
        adaptive_min_size=config.adaptive_min_size,
        task_sampling_weights=config.task_sampling_weights,
        task_ids=config.task_ids,
        max_samples=config.max_samples,
        max_read_retries=config.max_read_retries,
        ct_anatomy=config.ct_anatomy,
        metal_requires_anatomy=config.metal_requires_anatomy,
        metal_all_ct=config.metal_all_ct,
        reformat_spacing_mm=config.reformat_spacing_mm,
        reformat_size=config.reformat_size,
    )
    val_len = int(len(dataset) * config.val_ratio)
    train_len = len(dataset) - val_len
    if train_len <= 0:
        raise ValueError("Train set empty")
    generator = torch.Generator().manual_seed(config.seed)
    all_indices = torch.randperm(len(dataset), generator=generator).tolist()
    if val_len > 0:
        train_indices = [int(idx) for idx in all_indices[:train_len]]
        val_indices = [int(idx) for idx in all_indices[train_len:]]
        train_indices = _expand_train_indices(dataset, train_indices, config, rank)
        train_set, val_set = IndexSubsetDataset(dataset, train_indices), IndexSubsetDataset(dataset, val_indices)
    else:
        train_indices = _expand_train_indices(dataset, [int(idx) for idx in all_indices], config, rank)
        train_set, val_set = IndexSubsetDataset(dataset, train_indices), dataset

    balanced = bool(config.balanced_task_assignment) and is_distributed \
        and isinstance(train_set, IndexSubsetDataset)
    train_sampler = (
        DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True,
                           seed=int(config.sample_salt) * 1_000_003)
        if is_distributed and not balanced
        else None
    )
    loader_worker_kwargs: dict[str, Any] = {}
    if config.num_workers > 0:
        if config.prefetch_factor is not None:
            loader_worker_kwargs["prefetch_factor"] = config.prefetch_factor
        loader_worker_kwargs["persistent_workers"] = config.persistent_workers
        loader_worker_kwargs["timeout"] = max(0.0, float(config.dataloader_timeout_seconds))

    if balanced:
        train_loader = DataLoader(
            train_set,
            batch_sampler=BalancedTaskBatchSampler(
                train_set, world_size, rank, config.batch_size,
                seed=int(config.sample_salt) * 1_000_003,   # 0 = the old shuffle; no salt+epoch collisions
                task_seed=(config.seed if not config.sample_salt
                           else int(config.seed) * 1_000_003 + int(config.sample_salt))),
            num_workers=config.num_workers,
            pin_memory=config.pin_memory and torch.cuda.is_available(),
            worker_init_fn=seed_dataloader_worker,
            collate_fn=collate_reconstruction_samples,
            **loader_worker_kwargs,
        )
        if rank == 0:
            print("[data] balanced task assignment: tasks drawn per step on every rank, samples "
                  "split across ranks by synthesis cost", flush=True)
    else:
        train_loader = DataLoader(
            train_set,
            batch_size=config.batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory and torch.cuda.is_available(),
            drop_last=True,
            worker_init_fn=seed_dataloader_worker,
            collate_fn=collate_reconstruction_samples,
            **loader_worker_kwargs,
        )

    val_sampler = (
        DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
        if is_distributed
        else None
    )
    # Validation never keeps its workers. It runs once every few thousand steps, so persistence
    # buys nothing, and the one time it mattered it hung: the JEPA v4.1 run's second validation
    # (step 20000, 2026-10-08) got no batch for 1200 s on any rank from workers that had served the
    # first one and then sat idle for 8 hours. Fresh workers per validation is what step 10000 ran.
    val_worker_kwargs = dict(loader_worker_kwargs)
    if config.num_workers > 0:
        val_worker_kwargs["persistent_workers"] = False
        # A healthy val batch arrives in seconds. evaluate_jepa skips a validation whose loader
        # times out instead of dying, so a shorter wait only shortens the stall.
        val_worker_kwargs["timeout"] = min(float(config.dataloader_timeout_seconds), VAL_LOADER_TIMEOUT_S)
    train_set.split_name = "train"
    val_set.split_name = "val"
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=seed_dataloader_worker,
        collate_fn=collate_reconstruction_samples,
        **val_worker_kwargs,
    )
    return train_loader, val_loader


class MidEpochSkipSampler(DistributedSampler):
    """DistributedSampler that drops the first ``skip`` samples of one specific epoch.

    A resumed run restarts the epoch that was in progress when the checkpoint was written.
    The index order of a DistributedSampler is a pure function of (seed, epoch, rank), so
    replaying that epoch and discarding the part already consumed lands the run on exactly the
    batch it stopped at — instead of re-training up to a full epoch of data it has already seen.

    Installed by :func:`install_mid_epoch_skip`, which retypes an existing sampler rather than
    constructing one, so it is never instantiated directly.
    """

    skip: int = 0
    skip_epoch: int = -1

    def _skipping(self) -> bool:
        return self.skip > 0 and self.epoch == self.skip_epoch

    def __iter__(self):
        indices = list(super().__iter__())
        return iter(indices[self.skip:] if self._skipping() else indices)

    def __len__(self) -> int:
        length = super().__len__()
        return max(length - self.skip, 0) if self._skipping() else length


def install_mid_epoch_skip(loader: DataLoader, skip_batches: int, skip_epoch: int) -> bool:
    """Make ``loader`` skip the first ``skip_batches`` batches of ``skip_epoch``. Returns success.

    The sampler is retyped in place instead of being replaced: DataLoader caches it in its
    batch_sampler at construction and rejects a later ``loader.sampler = ...``, so swapping the
    object would leave one of the two references stale.
    """
    batch_sampler = getattr(loader, "batch_sampler", None)
    if isinstance(batch_sampler, BalancedTaskBatchSampler):
        if skip_batches <= 0:
            return False
        batch_sampler.skip_batches = int(skip_batches)
        batch_sampler.skip_epoch = int(skip_epoch)
        return True
    sampler = getattr(loader, "sampler", None)
    if not isinstance(sampler, DistributedSampler) or skip_batches <= 0:
        return False
    sampler.__class__ = MidEpochSkipSampler
    sampler.skip = skip_batches * loader.batch_size
    sampler.skip_epoch = int(skip_epoch)
    return True


NiftiVolumeDataset = PreprocessedVolumeDataset


__all__ = [
    "PreprocessedVolumeDataset",
    "NiftiVolumeDataset",
    "ReconstructionDataConfig",
    "MidEpochSkipSampler",
    "BalancedTaskBatchSampler",
    "report_stalled_loader",
    "build_dataloaders",
    "collate_reconstruction_samples",
    "install_mid_epoch_skip",
    "seed_dataloader_worker",
]
