"""Manifest of the downstream TRAIN + VAL volumes that downstream_seg_train.txt does not hold yet (JEPA v4.4).

User, 2026-10-20: "이 데이터셋들 학습 검증셋 전부 다 인코더 학습에 포함시켜" for MSD HepaticVessel / Spleen / Heart / Colon /
Pancreas / Lung / Liver, FLARE22, AMOS, BraTS21, BTCV, MM-WHS and CC-CCII.

- Eligible = (train U val) minus every TEST image of the dataset's split families (BTCV has two: the 24/3/3 re-split and
  the official 24/6/6, whose val IS its test). BraTS21's val is the same 251 cases as its test, so only its train goes in.
  Each BraTS case gives its four sequences as four volumes.
- Volumes already listed in downstream_seg_train.txt (by real path) are skipped: that manifest stays as it was, so the
  corpus and its validation split are unchanged; the new volumes go to training only (jepa_train --extra-train-roots).
- Modality comes from each record's own field, as in build_downstream_pretrain_manifest.py: the symlinks live under
  datasets/downstream_pretrain/{ct,mr}/<task>/<file>, so the "ct" component routes CT correctly, and <task> is a path
  component that --source-sample-multipliers can address (e.g. cc_ccii=0.1).

  python scripts/data/build_downstream_extra_manifest.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEG = REPO / "finetune/data"
LINKS = REPO / "datasets/downstream_pretrain"
OLD = REPO / "datasets/manifests/downstream_seg_train.txt"
OUT = REPO / "datasets/manifests/downstream_extra_trainval.txt"

FAMILIES = {
    "btcv": ("btcv", "btcv_official"),
    **{f"msd_{t}": (f"msd_{t}",) for t in ("hepaticvessel", "spleen", "heart", "colon", "pancreas", "lung", "liver")},
    "flare22": ("flare22",), "amos": ("amos",), "mmwhs": ("mmwhs",), "brats21": ("brats21",),
}


def items(name: str, split: str) -> list[tuple[str, str]]:
    p = SEG / f"{name}_niftimanifest_{split}.json"
    if not p.is_file():
        return []
    out = []
    for r in json.loads(p.read_text())["records"]:
        imgs = r["image"] if isinstance(r["image"], list) else [r["image"]]
        out += [(str(i), str(r.get("modality", "")).lower()) for i in imgs]
    return out


def collect() -> dict[str, list[tuple[str, str]]]:
    tasks: dict[str, list[tuple[str, str]]] = {}
    for task, fams in FAMILIES.items():
        test = {i for f in fams for i, _ in items(f, "test")}
        keep: dict[str, str] = {}
        for f in fams:
            for s in ("train", "val"):
                for i, m in items(f, s):
                    if i not in test:
                        keep[i] = m
        tasks[task] = sorted(keep.items())
    cc_test = {r["image"] for r in json.loads((SEG / "ccii3_manifest_test.json").read_text())["records"]}
    cc = [r["image"] for s in ("train", "val")
          for r in json.loads((SEG / f"ccii3_manifest_{s}.json").read_text())["records"] if r["image"] not in cc_test]
    tasks["cc_ccii"] = sorted((i, "ct") for i in set(cc))
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="count only; no links, no manifest")
    args = ap.parse_args()
    old = {os.path.realpath(l.strip()) for l in OLD.read_text().splitlines() if l.strip()}
    lines, counts, missing, already = [], Counter(), [], Counter()
    for task, recs in collect().items():
        for img, modality in recs:
            if modality not in ("ct", "mr"):
                raise SystemExit(f"{task}: record without a ct/mr modality: {img}")
            src = Path(img)
            if not src.is_file():
                missing.append(img)
                continue
            if os.path.realpath(src) in old:
                already[task] += 1
                continue
            link = LINKS / modality / task / src.name
            if not args.dry_run:
                link.parent.mkdir(parents=True, exist_ok=True)
                if link.is_symlink() or link.exists():
                    if os.path.realpath(link) != os.path.realpath(src):
                        raise SystemExit(f"{link} exists and points elsewhere")
                else:
                    link.symlink_to(src)
            lines.append(str(link))
            counts[(task, modality)] += 1
    if missing:
        raise SystemExit(f"{len(missing)} source files missing, e.g. {missing[:3]}")
    if len(set(lines)) != len(lines):
        raise SystemExit("two sources map to the same link name")
    for (task, m), n in sorted(counts.items()):
        print(f"  {task:<18} {m}  {n:5d}   (already in downstream_seg_train: {already[task]})")
    ct = sum(n for (t, m), n in counts.items() if m == "ct")
    print(f"{len(lines)} new volumes (CT {ct} / MR {len(lines) - ct})"
          + ("" if args.dry_run else f" -> {OUT.relative_to(REPO)}"))
    if not args.dry_run:
        OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
