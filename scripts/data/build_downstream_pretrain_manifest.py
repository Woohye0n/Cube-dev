"""Build a JEPA-pretraining manifest from the BTCV / MSD *training* volumes.

Two things this has to get right:

1. NO LEAKAGE. Only volumes that are in the train split of every manifest we later evaluate on
   are eligible. BTCV has two evaluation splits in the repo (the 24/3/3 re-split and the official
   24/6/6), so a case is safe only if it is in BOTH train sets and in neither's val/test — that
   drops 3 of the 24 official-train cases. MSD has one split per task, so train minus eval.

2. CORRECT MODALITY. PreprocessedVolumeDataset infers CT-vs-MRI from the *path*
   (``_is_probably_ct_path``: a path component literally equal to "ct", "ct-rate", ...), and
   nothing in ``.../VoCo_Downstream/BTCV/imagesTr/img0001.nii.gz`` or
   ``.../MSD/Task09_Spleen/imagesTr/spleen_44.nii.gz`` matches — every one of them would be
   treated as MRI and get b0/b1/k-space-motion degradations, which are meaningless for CT.
   Rather than hardcode dataset names into that heuristic, this materialises a symlink tree

       datasets/downstream_pretrain/ct/<task>__<file>.nii.gz
       datasets/downstream_pretrain/mr/<task>__<file>.nii.gz

   whose "ct" component makes the existing heuristic give the right answer. The manifest lists
   the symlinks; the modality comes from each seg manifest's own ``modality`` field.

REPEAT controls how many times each path is written to the manifest. The dataset treats a manifest
as one-path-per-line, so duplicate lines are the only per-dataset oversampling lever available
(``--ct-sample-weight`` is global and CT-only). At REPEAT=1 these 1,002 volumes are 0.12% of the
830,677-volume corpus and will not measurably move the encoder.

  python -m scripts.build_downstream_pretrain_manifest [--repeat N]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEG = REPO / "finetune/data"
LINKS = REPO / "datasets/downstream_pretrain"
OUT = REPO / "datasets/manifests/downstream_seg_train.txt"

# every manifest family whose val/test we report on, so their eval volumes can be excluded
BTCV_FAMILIES = ("btcv", "btcv_official")


def records(name: str, split: str) -> list[dict]:
    p = SEG / f"{name}_niftimanifest_{split}.json"
    return json.loads(p.read_text())["records"] if p.is_file() else []


def collect() -> dict[str, list[tuple[str, str]]]:
    """-> {task: [(image_path, modality), ...]} of leak-free training volumes."""
    out: dict[str, list[tuple[str, str]]] = {}

    # --- BTCV: intersection of both train sets, minus every eval case of either split
    train_sets = [{r["image"]: r for r in records(f, "train")} for f in BTCV_FAMILIES]
    eval_imgs = {r["image"] for f in BTCV_FAMILIES for s in ("val", "test") for r in records(f, s)}
    common = set(train_sets[0]) & set(train_sets[1]) - eval_imgs
    out["btcv"] = sorted((img, train_sets[0][img]["modality"]) for img in common)

    # --- MSD: per task, train minus that task's eval
    for p in sorted(SEG.glob("msd_*_niftimanifest_train.json")):
        task = p.name.split("_niftimanifest_")[0]
        tr = {r["image"]: r for r in records(task, "train")}
        ev = {r["image"] for s in ("val", "test") for r in records(task, s)}
        out[task] = sorted((img, tr[img]["modality"]) for img in tr if img not in ev)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1,
                    help="times each volume is listed (oversampling lever)")
    args = ap.parse_args()

    tasks = collect()
    for sub in ("ct", "mr"):
        (LINKS / sub).mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    counts: dict[str, int] = defaultdict(int)
    for task, items in tasks.items():
        for img, modality in items:
            src = Path(img)
            if not src.is_file():
                print(f"  [warn] missing {src}")
                continue
            sub = "ct" if str(modality).lower() == "ct" else "mr"
            link = LINKS / sub / f"{task}__{src.name}"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src)
            lines.extend([str(link)] * args.repeat)
            counts[f"{task}/{sub}"] += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")

    for k in sorted(counts):
        print(f"  {k:<26} {counts[k]}")
    uniq = sum(counts.values())
    ct = sum(v for k, v in counts.items() if k.endswith("/ct"))
    print(f"\n{uniq} unique volumes (CT {ct} / MR {uniq - ct}) x repeat {args.repeat} "
          f"= {len(lines)} lines -> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
