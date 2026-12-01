"""Rewrite the data root that manifests name by absolute path, in place.

The manifests of this repository (finetune/data, datasets/geometry, and those of the metadata bundle: datasets/manifests,
datasets/anatomy, finetune/vlm/data_meta, finetune/cube_vl/layout_costs) name the data under
/home/jovyan/data-1/woohyeon/Cube-repro/ (node-local copies under /tmp/cube_data/). After moving the data elsewhere:

    python scripts/data/rebase_paths.py --old /home/jovyan/data-1/woohyeon/Cube-repro/ --new /data/cube/ \
        finetune/data datasets/geometry datasets/manifests datasets/anatomy finetune/vlm/data_meta finetune/cube_vl/layout_costs
"""
from __future__ import annotations

import argparse
from pathlib import Path

SUFFIXES = {".json", ".jsonl", ".txt", ".csv", ".tsv"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="manifest files or folders (searched for .json / .jsonl / "
                                                         ".txt / .csv / .tsv)")
    ap.add_argument("--old", required=True, help="the prefix to replace")
    ap.add_argument("--new", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    files = sorted({f for p in a.paths for f in ([p] if p.is_file() else p.rglob("*")) if f.suffix in SUFFIXES})
    changed = hits = 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        hits += text.count(a.old)
        new = text.replace(a.old, a.new)
        if new != text:
            changed += 1
            if not a.dry_run:
                f.write_text(new, encoding="utf-8")
    print(f"{'would rewrite' if a.dry_run else 'rewrote'} {changed} of {len(files)} files, {hits} paths", flush=True)


if __name__ == "__main__":
    main()
