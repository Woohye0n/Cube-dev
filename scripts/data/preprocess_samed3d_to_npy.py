#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cube.data.volume_preprocessing import (
    bfloat16_tensor_to_uint16_numpy,
    load_and_preprocess_volume,
)


DEFAULT_INPUT_SIZE = (256, 256, 256)
DEFAULT_INCLUDED_TOP_LEVELS = ("train", "test", "subset_100")
NIFTI_SUFFIXES = (".nii", ".nii.gz")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Precompute SA-Med3D NIfTI volumes with the same normalization and resize "
            "pipeline used by cube/training/jepa_train.py, then save them as .npy "
            "files that contain raw bfloat16 bits in uint16 storage."
        )
    )
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/NHNHOME/WORKSPACE/0426030040_A/woohyeon/SA-Med3D-140K"),
        help="Root of the SA-Med3D dataset that contains train/test/subset_100.",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Destination root. Defaults to <dataset-root>/preprocessed_256_bf16_npy.",
    )
    p.add_argument(
        "--inplace",
        action="store_true",
        help="Store each .npy next to its source .nii/.nii.gz instead of using a separate output root.",
    )
    p.add_argument(
        "--delete-source-after-verify",
        action="store_true",
        help="Delete the original NIfTI only after the saved .npy is successfully reloaded and verified.",
    )
    p.add_argument(
        "--verify-output-load",
        action="store_true",
        help="Reload each saved .npy and verify its raw uint16 payload before considering the conversion complete.",
    )
    p.add_argument("--input-depth", type=int, default=256)
    p.add_argument("--input-height", type=int, default=256)
    p.add_argument("--input-width", type=int, default=256)
    p.add_argument(
        "--include-top-level",
        nargs="*",
        default=list(DEFAULT_INCLUDED_TOP_LEVELS),
        help="Top-level directories under dataset-root to preprocess.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
        help="Number of worker processes.",
    )
    p.add_argument(
        "--log-every",
        type=int,
        default=100,
        help="Print progress every N completed files.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npy outputs instead of skipping them.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap for debugging.",
    )
    return p.parse_args()


def is_nifti_path(path: Path) -> bool:
    name = path.name
    return name.endswith(".nii") or name.endswith(".nii.gz")


def iter_source_paths(dataset_root: Path, include_top_levels: Sequence[str]) -> list[Path]:
    out: list[Path] = []
    include = list(dict.fromkeys(include_top_levels))
    scan_start = time.time()
    for top_level in include:
        top_root = dataset_root / top_level
        if not top_root.exists():
            print(f"[preprocess] scan_skip top_level={top_level} reason=missing", flush=True)
            continue
        before_count = len(out)
        for path in top_root.rglob("*"):
            if path.is_file() and is_nifti_path(path):
                out.append(path)
        found = len(out) - before_count
        elapsed = max(time.time() - scan_start, 1e-6)
        print(
            f"[preprocess] scan_progress top_level={top_level} found={found} "
            f"cumulative={len(out)} elapsed={elapsed/60.0:.1f} min",
            flush=True,
        )
    return sorted(out)


def to_output_path(src_path: Path, dataset_root: Path, output_root: Path) -> Path:
    rel = src_path.relative_to(dataset_root)
    if rel.name.endswith(".nii.gz"):
        rel = rel.with_name(rel.name[: -len(".nii.gz")] + ".npy")
    elif rel.name.endswith(".nii"):
        rel = rel.with_name(rel.name[: -len(".nii")] + ".npy")
    else:
        raise ValueError(f"Unsupported file suffix for {src_path}")
    return output_root / rel


def to_inplace_output_path(src_path: Path) -> Path:
    if src_path.name.endswith(".nii.gz"):
        return src_path.with_name(src_path.name[: -len(".nii.gz")] + ".npy")
    if src_path.name.endswith(".nii"):
        return src_path.with_name(src_path.name[: -len(".nii")] + ".npy")
    raise ValueError(f"Unsupported file suffix for {src_path}")


def build_manifest(
    dataset_root: Path,
    output_root: Path,
    input_size: tuple[int, int, int],
    include_top_levels: Sequence[str],
    total_files: int,
) -> dict[str, object]:
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root.resolve()),
        "output_root": str(output_root.resolve()),
        "input_size_dhw": list(input_size),
        "normalization": {
            "name": "percentile_clip_minmax",
            "percentile_low": 0.5,
            "percentile_high": 99.5,
            "nan_fill_value": 0.0,
        },
        "resize": {
            "mode": "trilinear",
            "align_corners": False,
        },
        "storage": {
            "file_format": "npy",
            "stored_numpy_dtype": "uint16",
            "logical_dtype": "bfloat16",
            "logical_shape": ["C", "D", "H", "W"],
            "channel_count": 1,
            "encoding": "raw_bfloat16_bits",
        },
        "source_suffixes": list(NIFTI_SUFFIXES),
        "included_top_levels": list(include_top_levels),
        "total_source_files": int(total_files),
    }


def metadata_path(meta_root: Path, inplace: bool, kind: str) -> Path:
    if inplace:
        return meta_root / f"preprocessed_256_bf16_npy_{kind}.json"
    return meta_root / f"{kind}.json"


def preprocess_one(
    src_path_str: str,
    dst_path_str: str,
    input_size: tuple[int, int, int],
    overwrite: bool,
    verify_output_load: bool,
    delete_source_after_verify: bool,
) -> tuple[str, str]:
    src_path = Path(src_path_str)
    dst_path = Path(dst_path_str)
    if dst_path.exists() and not overwrite:
        return "skipped", src_path_str

    # Keep worker-side CPU thread usage bounded when several processes run together.
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass

    volume, _ = load_and_preprocess_volume(src_path, input_size=input_size)
    encoded = bfloat16_tensor_to_uint16_numpy(volume.squeeze(0))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")
    try:
        with tmp_path.open("wb") as f:
            np.save(f, encoded, allow_pickle=False)
        tmp_path.replace(dst_path)
        if verify_output_load:
            with dst_path.open("rb") as f:
                reloaded = np.load(f, allow_pickle=False)
            if reloaded.dtype != np.uint16:
                raise TypeError(f"Expected uint16 payload, got {reloaded.dtype} for {dst_path}")
            if reloaded.shape != encoded.shape:
                raise ValueError(
                    f"Saved shape mismatch for {dst_path}: expected {encoded.shape}, got {reloaded.shape}"
                )
            if not np.array_equal(reloaded, encoded):
                raise ValueError(f"Saved contents differ after reload for {dst_path}")
        if delete_source_after_verify:
            src_path.unlink()
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        if dst_path.exists():
            dst_path.unlink()
        raise
    return "done", src_path_str


def write_summary(path: Path, summary: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)
        f.write("\n")


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    if args.inplace and args.output_root is not None:
        raise ValueError("--output-root cannot be combined with --inplace")
    if args.delete_source_after_verify and not args.verify_output_load:
        raise ValueError("--delete-source-after-verify requires --verify-output-load")
    if args.inplace:
        output_root = dataset_root
    elif args.output_root is None:
        output_root = dataset_root / "preprocessed_256_bf16_npy"
    else:
        output_root = args.output_root.resolve()
    input_size = (int(args.input_depth), int(args.input_height), int(args.input_width))
    include_top_levels = tuple(args.include_top_level)

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if output_root.exists() and output_root.is_file():
        raise FileExistsError(f"Output root is a file: {output_root}")

    print(
        f"[preprocess] scan_start dataset_root={dataset_root} output_root={output_root} "
        f"include_top_levels={','.join(include_top_levels)} workers={args.workers}",
        flush=True,
    )
    src_paths = iter_source_paths(dataset_root, include_top_levels)
    if args.limit is not None:
        src_paths = src_paths[: max(0, int(args.limit))]
    if not src_paths:
        raise FileNotFoundError(
            f"No NIfTI files found under {dataset_root} for top levels: {', '.join(include_top_levels)}"
        )

    manifest = build_manifest(
        dataset_root=dataset_root,
        output_root=output_root,
        input_size=input_size,
        include_top_levels=include_top_levels,
        total_files=len(src_paths),
    )
    manifest["inplace"] = bool(args.inplace)
    manifest["delete_source_after_verify"] = bool(args.delete_source_after_verify)
    manifest["verify_output_load"] = bool(args.verify_output_load)
    meta_root = output_root if not args.inplace else dataset_root
    write_summary(metadata_path(meta_root, bool(args.inplace), "manifest"), manifest)

    todo: list[tuple[str, str]] = []
    skipped_existing = 0
    for src_path in src_paths:
        dst_path = (
            to_inplace_output_path(src_path)
            if args.inplace
            else to_output_path(src_path, dataset_root, output_root)
        )
        if dst_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue
        todo.append((str(src_path), str(dst_path)))

    print(
        f"[preprocess] dataset_root={dataset_root} output_root={output_root} "
        f"files={len(src_paths)} todo={len(todo)} skipped_existing={skipped_existing} workers={args.workers}",
        flush=True,
    )

    counts = {"done": 0, "skipped": skipped_existing, "failed": 0}
    failures: list[dict[str, str]] = []
    start_time = time.time()

    if todo:
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            max_in_flight = max(int(args.workers) * 4, 64)
            todo_iter = iter(todo)
            future_to_src: dict[object, str] = {}

            def submit_one() -> bool:
                try:
                    src, dst = next(todo_iter)
                except StopIteration:
                    return False
                future = ex.submit(
                    preprocess_one,
                    src,
                    dst,
                    input_size,
                    bool(args.overwrite),
                    bool(args.verify_output_load),
                    bool(args.delete_source_after_verify),
                )
                future_to_src[future] = src
                return True

            while len(future_to_src) < min(len(todo), max_in_flight) and submit_one():
                pass

            completed = 0
            while future_to_src:
                done, _ = wait(future_to_src, return_when=FIRST_COMPLETED)
                for future in done:
                    src = future_to_src.pop(future)
                    completed += 1
                    try:
                        status, _ = future.result()
                        counts[status] = counts.get(status, 0) + 1
                    except Exception as exc:
                        counts["failed"] += 1
                        failures.append({"source": src, "error": repr(exc)})
                    if completed % max(1, int(args.log_every)) == 0 or completed == len(todo):
                        elapsed = max(time.time() - start_time, 1e-6)
                        rate = completed / elapsed
                        print(
                            f"[preprocess] completed={completed}/{len(todo)} done={counts['done']} "
                            f"failed={counts['failed']} rate={rate:.2f} files/s elapsed={elapsed/60.0:.1f} min",
                            flush=True,
                        )
                while len(future_to_src) < min(len(todo), max_in_flight) and submit_one():
                    pass

    summary = {
        **manifest,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "duration_seconds": time.time() - start_time,
        "failures_preview": failures[:100],
    }
    write_summary(metadata_path(meta_root, bool(args.inplace), "summary"), summary)

    if failures:
        failure_path = metadata_path(meta_root, bool(args.inplace), "failures")
        write_summary(failure_path, {"failures": failures})
        print(f"[preprocess] failed={len(failures)}; see {failure_path}", flush=True)
        return 1

    print("[preprocess] finished successfully", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
