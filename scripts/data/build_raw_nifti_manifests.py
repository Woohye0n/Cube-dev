"""Build volume manifests for training directly on the raw MR-RATE / OpenMind NIfTI trees.

Scanning ~2M files with rglob at every DDP rank start-up is not viable on GPFS, so the file list is
materialised once into a text manifest that PreprocessedVolumeDataset can consume directly.

  MR-RATE  : only studies whose split is `train` in splits.csv (val/test stay held out),
             every series under <batch>/<study_uid>/img/*.nii.gz
  OpenMind : the five volume types the pretraining corpus uses — T1w, T2w, FLAIR, FA, MD
             (brain masks, 4D func/dwi series and other derivatives are excluded)

Usage:
  python -m scripts.build_raw_nifti_manifests --out-dir datasets/manifests
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MR_RATE_ROOT = Path("/home/jovyan/data-1/woohyeon/MR-RATE")
OPENMIND_ROOT = Path("/home/jovyan/data-1/woohyeon/OpenMind/OpenMind")
OPENMIND_PATTERNS = ("_T1w.nii.gz", "_T2w.nii.gz", "_FLAIR.nii.gz")
OPENMIND_BASENAMES = ("FA.nii.gz", "MD.nii.gz")


def mr_rate_manifest(splits: str = "train", workers: int = 64) -> list[str]:
    rows = list(csv.DictReader(open(MR_RATE_ROOT / "splits.csv")))
    keep = [r for r in rows if r["split"] in splits.split(",")]
    print(f"[mr-rate] {len(keep)} studies with split in {splits} (of {len(rows)})", flush=True)

    def one(row):
        d = MR_RATE_ROOT / "mri" / row["batch_id"] / row["study_uid"] / "img"
        try:
            # .nii.zst is in the list because the corpus was recompressed after this script
            # first ran: the tree now holds .nii.zst and nothing else. The loader resolves
            # either name (volume_preprocessing.resolve_nii_path), but a filter that omits
            # .zst silently yields an EMPTY manifest rather than an error -- which is exactly
            # how the val/test manifests first came out as one blank line.
            return [str(d / f) for f in os.listdir(d)
                    if f.endswith((".nii.gz", ".nii", ".nii.zst"))]
        except OSError:
            return []

    out: list[str] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, paths in enumerate(ex.map(one, keep), 1):
            out.extend(paths)
            if i % 10000 == 0:
                print(f"  {i}/{len(keep)} studies -> {len(out)} volumes ({time.time()-t0:.0f}s)", flush=True)
    return out


def openmind_manifest() -> list[str]:
    out: list[str] = []
    t0 = time.time()
    for i, (dirpath, _dirnames, filenames) in enumerate(os.walk(OPENMIND_ROOT)):
        for f in filenames:
            if f.endswith(OPENMIND_PATTERNS) or f in OPENMIND_BASENAMES:
                out.append(os.path.join(dirpath, f))
        if i % 20000 == 0 and i:
            print(f"  walked {i} dirs -> {len(out)} volumes ({time.time()-t0:.0f}s)", flush=True)
    return out


def write(paths: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("\n".join(sorted(paths)) + "\n")
    print(f"[write] {path} ({len(paths)} volumes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="datasets/manifests")
    ap.add_argument("--mr-rate-splits", default="train")
    ap.add_argument("--skip-mr-rate", action="store_true")
    ap.add_argument("--skip-openmind", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    parts: list[str] = []
    if not args.skip_openmind:
        om = openmind_manifest()
        write(om, out_dir / "openmind.txt")
        parts.extend(om)
    if not args.skip_mr_rate:
        mr = mr_rate_manifest(args.mr_rate_splits)
        write(mr, out_dir / f"mr_rate_{args.mr_rate_splits.replace(',', '_')}.txt")
        parts.extend(mr)
    if parts:
        write(parts, out_dir / "jepa_corpus.txt")


if __name__ == "__main__":
    main()
