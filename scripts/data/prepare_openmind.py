"""Organize OpenMind NIfTI volumes into modality-based train/test/subset splits with symlinks."""

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_OPENMIND_ROOT = REPO_ROOT / "OpenMind" / "OpenMind"
DEFAULT_DATASET_ROOT = REPO_ROOT / "OpenMind"
DEFAULT_JSON_ROOT = REPO_ROOT / "dataset_structure_jsons"
SEED = 42
TRAIN_RATIO = 0.8

# Modality categories to extract (key = folder name, value = matching rules)
CATEGORIES = {
    "OpenMind_T1w": {
        "parent_dir": "anat",
        "suffix": "_T1w.nii.gz",
    },
    "OpenMind_T2w": {
        "parent_dir": "anat",
        "suffix": "_T2w.nii.gz",
    },
    "OpenMind_FLAIR": {
        "parent_dir": "anat",
        "suffix": "_FLAIR.nii.gz",
    },
    "OpenMind_FA": {
        "parent_dir": "dwi",
        "filename": "FA.nii.gz",
    },
    "OpenMind_MD": {
        "parent_dir": "dwi",
        "filename": "MD.nii.gz",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, default=DEFAULT_OPENMIND_ROOT)
    p.add_argument("--output-root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--json-root", type=Path, default=DEFAULT_JSON_ROOT)
    return p.parse_args()


def collect_files(openmind_root: Path) -> dict[str, list[Path]]:
    """Scan OpenMind and collect files per category."""
    result: dict[str, list[Path]] = defaultdict(list)

    for ds_dir in sorted(openmind_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        for nii_path in ds_dir.rglob("*.nii.gz"):
            # Skip masks
            if "mask" in nii_path.name.lower():
                continue

            rel_parts = nii_path.relative_to(ds_dir).parts
            # Determine parent modality dir (anat, dwi, etc.)
            parent_dirs = {p for p in rel_parts[:-1]}

            for cat_name, rule in CATEGORIES.items():
                req_parent = rule["parent_dir"]
                if req_parent not in parent_dirs:
                    continue

                if "suffix" in rule:
                    if nii_path.name.endswith(rule["suffix"]):
                        result[cat_name].append(nii_path)
                        break
                elif "filename" in rule:
                    if nii_path.name == rule["filename"]:
                        result[cat_name].append(nii_path)
                        break

    return result


def make_unique_name(path: Path, openmind_root: Path) -> str:
    """Create a unique symlink name from the path components."""
    # For anat files like sub-01_T1w.nii.gz, prefix with dataset
    # For dwi Data files like FA.nii.gz, use dataset + subject
    rel = path.relative_to(openmind_root)
    parts = rel.parts  # e.g. ('ds000009', 'sub-01', 'dwi', 'sub-01_dwi__Data', 'FA.nii.gz')

    ds = parts[0]
    # Build a unique name from all meaningful parts
    name_parts = [ds]
    for p in parts[1:]:
        if p in ("anat", "dwi") or p.startswith("images"):
            continue
        if p.endswith(".nii.gz"):
            name_parts.append(p.replace(".nii.gz", ""))
        elif "__Data" in p:
            # sub-01_dwi__Data -> sub-01
            name_parts.append(p.split("_dwi")[0])
        else:
            name_parts.append(p)

    return "_".join(name_parts) + ".nii.gz"


def create_split(
    cat_name: str,
    files: list[Path],
    openmind_root: Path,
    output_root: Path,
) -> None:
    """Create train/test symlink directories for a category."""
    random.seed(SEED)
    files_shuffled = sorted(files)  # deterministic sort first
    random.shuffle(files_shuffled)

    split_idx = int(len(files_shuffled) * TRAIN_RATIO)
    train_files = files_shuffled[:split_idx]
    test_files = files_shuffled[split_idx:]

    for split_name, split_files in [("train", train_files), ("test", test_files)]:
        out_dir = output_root / cat_name / split_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for f in split_files:
            link_name = make_unique_name(f, openmind_root)
            link_path = out_dir / link_name
            if link_path.exists() or link_path.is_symlink():
                continue
            os.symlink(f.resolve(), link_path)

    print(f"  {cat_name}: {len(train_files)} train, {len(test_files)} test")


def create_subset_from_json(
    cat_name: str,
    output_root: Path,
    json_root: Path,
) -> None:
    json_path = json_root / f"{cat_name}.json"
    if not json_path.exists():
        print(f"  {cat_name}: subset_100 skipped (missing {json_path})")
        return
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    subset_files: list[str] = []
    for folder in payload.get("included_folders", []):
        if folder.get("folder_name") == "subset_100":
            subset_files = list(folder.get("files", []))
            break
    if not subset_files:
        print(f"  {cat_name}: subset_100 skipped (no subset_100 entries)")
        return

    dataset_dir = output_root / cat_name
    subset_dir = dataset_dir / "subset_100"
    subset_dir.mkdir(parents=True, exist_ok=True)

    name_to_src: dict[str, Path] = {}
    for split in ("train", "test"):
        split_dir = dataset_dir / split
        if not split_dir.is_dir():
            continue
        for path in split_dir.iterdir():
            if path.is_file() or path.is_symlink():
                name_to_src[path.name] = path

    linked = 0
    missing: list[str] = []
    for rel in subset_files:
        name = Path(rel).name
        src = name_to_src.get(name)
        if src is None:
            missing.append(name)
            continue
        dst = subset_dir / name
        if dst.exists() or dst.is_symlink():
            linked += 1
            continue
        os.symlink(src.resolve(), dst)
        linked += 1

    print(f"  {cat_name}: subset_100 linked={linked} missing={len(missing)}")
    if missing:
        preview = ", ".join(missing[:5])
        print(f"    missing examples: {preview}")


def main() -> None:
    args = parse_args()
    openmind_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    json_root = args.json_root.resolve()

    if not openmind_root.is_dir():
        raise FileNotFoundError(f"OpenMind source root not found: {openmind_root}")

    print("Scanning OpenMind dataset...")
    files_by_cat = collect_files(openmind_root)

    print(f"\nFound {len(files_by_cat)} categories:")
    for cat, files in sorted(files_by_cat.items()):
        print(f"  {cat}: {len(files)} files")

    print("\nCreating train/test splits (80:20)...")
    for cat_name, files in sorted(files_by_cat.items()):
        create_split(cat_name, files, openmind_root, output_root)

    print("\nCreating subset_100 links from JSON...")
    for cat_name in sorted(CATEGORIES):
        create_subset_from_json(cat_name, output_root, json_root)

    print("\nDone!")


if __name__ == "__main__":
    main()
