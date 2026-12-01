"""Build BraTS21 seg manifests using VoCo's exact 5-fold split.

Reusing VoCo's brats21_folds.json (1251 cases) rather than inventing our own split is the whole
point: their reported BraTS21 number is fold 0 held out, so an identical split makes our number
directly comparable instead of "similar protocol, different cases".

VoCo's protocol, matched here:
  - image  = 4 co-registered modalities stacked in the order [flair, t1ce, t1, t2]
  - labels = the raw BraTS codes {1: NCR/NET, 2: ED, 4: ET} remapped to a contiguous {1,2,3};
             training is ordinary exclusive softmax over 4 classes (background + 3)
  - metric = OVERLAPPING regions TC/WT/ET derived from the argmax prediction at eval time
  - no spacing resampling: BraTS21 ships co-registered at 1mm isotropic, 240x240x155

Deviation, deliberate: intensity normalization stays OUR percentile [0,1] (channel-wise) rather
than VoCo's nonzero z-score, because the frozen JEPA encoder was pretrained on percentile-[0,1]
volumes and every other downstream task here uses the same. Matching VoCo's *benchmark* (split,
labels, channels, metric) is what makes the numbers comparable; matching their *normalization*
would instead put our own encoder out of distribution.

test == val (fold 0). VoCo reports fold-0 validation as the BraTS21 result; keeping test
identical makes our headline number the same quantity rather than a second, smaller split.

Writes finetune/data/brats21_niftimanifest_{train,val,test}.json.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLDS_URL = ("https://raw.githubusercontent.com/Luffy03/Large-Scale-Medical/master/"
             "Downstream/monai/BRATS21/brats21_folds.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(REPO / "datasets/BraTS21/BraTS2021_Training_Data"))
    ap.add_argument("--folds-json", default=str(REPO / "datasets/BraTS21/brats21_folds.json"))
    ap.add_argument("--val-fold", type=int, default=0)
    args = ap.parse_args()

    folds_path = Path(args.folds_json)
    if not folds_path.is_file():
        folds_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FOLDS_URL, folds_path)
        print(f"[fetched] {folds_path}")

    root = Path(args.data_root)
    entries = json.loads(folds_path.read_text())["training"]

    train, val, missing = [], [], []
    for e in entries:
        imgs = [str((root / p).resolve()) for p in e["image"]]
        lab = str((root / e["label"]).resolve())
        if not all(Path(p).is_file() for p in imgs) or not Path(lab).is_file():
            missing.append(e["label"])
            continue
        rec = {"image": imgs, "label": lab, "modality": "mr",
               "scan": Path(e["label"]).name.replace("_seg.nii.gz", "")}
        (val if e["fold"] == args.val_fold else train).append(rec)

    if missing:
        print(f"[warn] {len(missing)} cases missing on disk, e.g. {missing[:3]}")
    if not train or not val:
        raise SystemExit(f"empty split (train={len(train)} val={len(val)}) — check --data-root")

    meta = {
        "num_classes": 4,
        "name": "brats21",
        "target_spacing": None,           # already 1mm isotropic; skip resampling like VoCo
        "patch_size": [128, 128, 128],
        "in_channels": 4,
        "label_remap": {"0": 0, "1": 1, "2": 2, "4": 3},
        "metric": "brats_regions",
        "class_names": ["TC", "WT", "ET"],
        "modality_order": ["flair", "t1ce", "t1", "t2"],
        "split_source": "VoCo brats21_folds.json",
        "val_fold": args.val_fold,
    }
    out = REPO / "finetune/data"
    for name, recs in (("train", train), ("val", val), ("test", val)):
        p = out / f"brats21_niftimanifest_{name}.json"
        p.write_text(json.dumps({**meta, "records": recs}, indent=2))
        print(f"[wrote] {p}  n={len(recs)}")


if __name__ == "__main__":
    main()
