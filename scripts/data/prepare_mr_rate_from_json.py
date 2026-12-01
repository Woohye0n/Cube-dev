#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Rebuild MR-RATE train/test/subset_100 directory structure from the dataset JSON "
            "by extracting only the required img/*.nii.gz files from the original batch zip files."
        )
    )
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "datasets/MR-RATE",
        help="MR-RATE dataset root that contains the mri/batchXX/*.zip files.",
    )
    p.add_argument(
        "--structure-json",
        type=Path,
        default=Path("/NHNHOME/WORKSPACE/0426030040_A/woohyeon/dataset_structure_jsons/MR-RATE.json"),
        help="Structure JSON that defines train/test/subset_100 file lists.",
    )
    p.add_argument(
        "--include-folder",
        nargs="*",
        default=["train", "test", "subset_100"],
        help="Subset of JSON folders to materialize.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, min(16, os.cpu_count() or 1)),
        help="Number of worker processes for zip extraction.",
    )
    p.add_argument(
        "--log-every",
        type=int,
        default=100,
        help="Print progress every N completed study zip tasks.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing extracted files.",
    )
    p.add_argument(
        "--limit-studies",
        type=int,
        default=None,
        help="Optional cap on number of studies for debugging.",
    )
    return p.parse_args()


def normalize_include_folders(raw_values: list[str]) -> set[str]:
    normalized: set[str] = set()
    for value in raw_values:
        key = value.strip().lower()
        if key in {"subset", "subset100", "subset_100"}:
            normalized.add("subset_100")
        elif key in {"train", "test"}:
            normalized.add(key)
        else:
            normalized.add(value)
    return normalized


def patient_id_from_relative_path(rel_path: str) -> str:
    rel = Path(rel_path)
    if rel.parts[0] in {"train", "test"}:
        return rel.parts[1]
    return rel.name.split("_", 1)[0]


def zip_member_from_relative_path(rel_path: str) -> str:
    rel = Path(rel_path)
    patient_id = patient_id_from_relative_path(rel_path)
    if rel.parts[0] in {"train", "test"}:
        return "/".join(rel.parts[1:])
    return f"{patient_id}/img/{rel.name}"


def build_zip_index(dataset_root: Path) -> dict[str, str]:
    zip_index: dict[str, str] = {}
    for zip_path in sorted((dataset_root / "mri").rglob("*.zip")):
        study_id = zip_path.stem
        if study_id in zip_index:
            raise ValueError(f"Duplicate MR-RATE study id {study_id!r}: {zip_index[study_id]} and {zip_path}")
        zip_index[study_id] = str(zip_path)
    return zip_index


def load_requested_files(structure_json: Path, include_folders: set[str]) -> list[str]:
    obj = json.loads(structure_json.read_text(encoding="utf-8"))
    requested: list[str] = []
    for folder in obj.get("included_folders", []):
        folder_name = str(folder.get("folder_name", ""))
        if folder_name not in include_folders:
            continue
        files = folder.get("files", [])
        requested.extend(str(x) for x in files)
    return requested


def plan_extractions(
    dataset_root: Path,
    requested_files: list[str],
    zip_index: dict[str, str],
    overwrite: bool,
    limit_studies: int | None,
) -> tuple[dict[str, dict[str, object]], int, list[dict[str, str]]]:
    study_to_members: dict[str, dict[str, object]] = {}
    skipped_existing = 0
    failures: list[dict[str, str]] = []

    for rel_path in requested_files:
        rel = Path(rel_path)
        dst_path = dataset_root / rel
        patient_id = patient_id_from_relative_path(rel_path)
        zip_path = zip_index.get(patient_id)
        if zip_path is None:
            failures.append({"source": rel_path, "error": f"zip_not_found:{patient_id}"})
            continue

        member = zip_member_from_relative_path(rel_path)
        if not overwrite and dst_path.exists():
            skipped_existing += 1
            continue

        task = study_to_members.setdefault(
            patient_id,
            {"zip_path": zip_path, "member_targets": {}},
        )
        member_targets = task["member_targets"]
        assert isinstance(member_targets, dict)
        member_targets.setdefault(member, []).append(str(dst_path))

    if limit_studies is not None:
        limited = dict(list(sorted(study_to_members.items()))[: max(0, int(limit_studies))])
        study_to_members = limited

    return study_to_members, skipped_existing, failures


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def extract_study(
    study_id: str,
    zip_path_str: str,
    member_targets: dict[str, list[str]],
    overwrite: bool,
) -> dict[str, object]:
    zip_path = Path(zip_path_str)
    counts = {"done": 0, "skipped": 0, "failed": 0}
    failures: list[dict[str, str]] = []

    try:
        with zipfile.ZipFile(zip_path) as zf:
            for member, target_strs in member_targets.items():
                targets = [Path(x) for x in target_strs]
                missing_targets = [t for t in targets if overwrite or not t.exists()]
                counts["skipped"] += len(targets) - len(missing_targets)
                if not missing_targets:
                    continue

                existing_primary = next((t for t in targets if t.exists()), None)
                if existing_primary is not None and not overwrite:
                    for dst in missing_targets:
                        try:
                            if dst.exists():
                                dst.unlink()
                            copy_file(existing_primary, dst)
                            counts["done"] += 1
                        except Exception as exc:  # noqa: BLE001
                            counts["failed"] += 1
                            failures.append({"source": str(dst), "error": repr(exc)})
                    continue

                try:
                    with zf.open(member) as src:
                        primary = missing_targets[0]
                        primary.parent.mkdir(parents=True, exist_ok=True)
                        tmp_path = primary.with_name(primary.name + ".tmp")
                        with tmp_path.open("wb") as dst_f:
                            shutil.copyfileobj(src, dst_f, length=8 * 1024 * 1024)
                        tmp_path.replace(primary)
                        counts["done"] += 1
                except Exception as exc:  # noqa: BLE001
                    counts["failed"] += len(missing_targets)
                    failures.extend({"source": str(dst), "error": repr(exc)} for dst in missing_targets)
                    continue

                primary = missing_targets[0]
                for dst in missing_targets[1:]:
                    try:
                        if dst.exists():
                            dst.unlink()
                        copy_file(primary, dst)
                        counts["done"] += 1
                    except Exception as exc:  # noqa: BLE001
                        counts["failed"] += 1
                        failures.append({"source": str(dst), "error": repr(exc)})
    except Exception as exc:  # noqa: BLE001
        target_count = sum(len(v) for v in member_targets.values())
        counts["failed"] += target_count
        failures.extend(
            {"source": str(dst), "error": repr(exc)}
            for targets in member_targets.values()
            for dst in targets
        )

    return {
        "study_id": study_id,
        "counts": counts,
        "failures": failures,
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)
        f.write("\n")


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    structure_json = args.structure_json.resolve()
    include_folders = normalize_include_folders(list(args.include_folder))

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    if not structure_json.is_file():
        raise FileNotFoundError(f"Structure JSON not found: {structure_json}")

    requested_files = load_requested_files(structure_json, include_folders)
    if not requested_files:
        raise ValueError(f"No requested files found in {structure_json} for folders: {sorted(include_folders)}")

    zip_index = build_zip_index(dataset_root)
    plan, skipped_existing, upfront_failures = plan_extractions(
        dataset_root=dataset_root,
        requested_files=requested_files,
        zip_index=zip_index,
        overwrite=bool(args.overwrite),
        limit_studies=args.limit_studies,
    )

    summary_root = dataset_root / "mr_rate_layout_logs"
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root),
        "structure_json": str(structure_json),
        "include_folders": sorted(include_folders),
        "requested_file_count": len(requested_files),
        "planned_study_count": len(plan),
        "zip_count": len(zip_index),
        "overwrite": bool(args.overwrite),
        "limit_studies": args.limit_studies,
    }
    write_json(summary_root / "manifest.json", manifest)

    print(
        f"[mr-rate-layout] dataset_root={dataset_root} requested_files={len(requested_files)} "
        f"planned_studies={len(plan)} skipped_existing={skipped_existing} upfront_failures={len(upfront_failures)} "
        f"workers={args.workers}",
        flush=True,
    )

    counts = {"done": 0, "skipped": skipped_existing, "failed": len(upfront_failures)}
    failures = list(upfront_failures)
    start_time = time.time()

    plan_items = sorted(plan.items())
    if plan_items:
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            max_in_flight = max(int(args.workers) * 4, 64)
            task_iter = iter(plan_items)
            future_map: dict[object, str] = {}

            def submit_one() -> bool:
                try:
                    study_id, task = next(task_iter)
                except StopIteration:
                    return False
                future = ex.submit(
                    extract_study,
                    study_id,
                    str(task["zip_path"]),
                    dict(task["member_targets"]),
                    bool(args.overwrite),
                )
                future_map[future] = study_id
                return True

            while len(future_map) < min(len(plan_items), max_in_flight) and submit_one():
                pass

            completed_studies = 0
            while future_map:
                done, _ = wait(future_map, return_when=FIRST_COMPLETED)
                for future in done:
                    study_id = future_map.pop(future)
                    completed_studies += 1
                    try:
                        result = future.result()
                    except Exception as exc:  # noqa: BLE001
                        counts["failed"] += 1
                        failures.append({"source": study_id, "error": repr(exc)})
                        continue

                    result_counts = result["counts"]
                    counts["done"] += int(result_counts["done"])
                    counts["skipped"] += int(result_counts["skipped"])
                    counts["failed"] += int(result_counts["failed"])
                    failures.extend(result["failures"])

                    if completed_studies % max(1, int(args.log_every)) == 0 or completed_studies == len(plan_items):
                        elapsed = max(time.time() - start_time, 1e-6)
                        rate = completed_studies / elapsed
                        print(
                            f"[mr-rate-layout] studies={completed_studies}/{len(plan_items)} done={counts['done']} "
                            f"skipped={counts['skipped']} failed={counts['failed']} "
                            f"rate={rate:.2f} studies/s elapsed={elapsed/60.0:.1f} min",
                            flush=True,
                        )
                while len(future_map) < min(len(plan_items), max_in_flight) and submit_one():
                    pass

    summary = {
        **manifest,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "duration_seconds": time.time() - start_time,
        "failures_preview": failures[:1000],
    }
    write_json(summary_root / "summary.json", summary)

    if failures:
        write_json(summary_root / "failures.json", {"failures": failures})
        print(f"[mr-rate-layout] failed={len(failures)}; see {summary_root / 'failures.json'}", flush=True)
        return 1

    print("[mr-rate-layout] finished successfully", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
