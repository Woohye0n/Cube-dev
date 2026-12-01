"""NeuroQA (Abbasi et al., arXiv 2605.20525; github.com/mhabbasiit/neuroqa) -> a manifest finetune/cube_vl/eval.py reads.

    python3 scripts/data/build_neuroqa_manifest.py [--split test]        # env `woo`; rerun when more images arrive

Input  datasets/NeuroQA/qa/all_public/{train,val,test}.json (Tier 1 QA, test = test_public, 1,813 items of 263 subjects,
       image paths "#"); images under datasets/NeuroQA/images (BraTS-GLI: datasets/BraTS21, see below).
Output finetune/vlm/data_meta/neuroqa_{split}.jsonl, one study-level record per item (volumes + image_labels, as the
       MR-RATE study manifests), and the items with images in datasets/NeuroQA/qa/gt_{split}_available.json for
       third_party/neuroqa/eval/evaluate.py.

The volumes are the raw series through our loader, not the authors' skull-stripped MNI z-score crops (sMRI repo): the
model was trained on raw series, and the evaluation only takes the predictions. A T2 is added when the item has one.
BraTS-GLI-<n>-000 = BraTS2021_<n> of datasets/BraTS21 (same case numbering: checked on the 22 test subjects against the 2023
release, t1n correlation > 0.99 on all); -001 follow-ups are not in that release.

Task names are eval.py's: Yes/No and MCQ rows are "yesno_terse" (8 new tokens, as DTV2), open rows "report" with
EXTRA_ARGS="--max-new-tokens 128". No system turn, as every eval here. scripts/eval/export_benchmark_preds.py turns the
predictions into the benchmark's format.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from finetune.cube_vl.dataset import study_image_label  # noqa: E402

QA = REPO / "datasets/NeuroQA/qa"
IMAGES = REPO / "datasets/NeuroQA/images"
BRATS21 = REPO / "datasets/BraTS21/BraTS2021_Training_Data"
OUT = REPO / "finetune/vlm/data_meta"
#: acquisition plane of each source's T1 / T2 (our labels always name a plane)
PLANES = {"IXI": ("sag", "axi"), "WMH": ("sag", None), "BraTS-GLI": ("axi", "axi"), "BraTS-MEN": ("axi", "axi"),
          "CC359": ("sag", None), "HCP-YA": ("sag", "sag")}


def series(item: dict) -> tuple[Path, Path | None]:
    d, s = item["dataset"], item["subject_id"]
    if d == "IXI":
        return IMAGES / f"IXI/IXI-T1/{s}-T1.nii.gz", IMAGES / f"IXI/IXI-T2/{s}-T2.nii.gz"
    if d == "WMH":
        return IMAGES / f"WMH/{s}/3DT1.nii.gz", None
    if d == "BraTS-GLI":
        n, k = s.split("-")[2:4]
        base = BRATS21 / f"BraTS2021_{n}" / f"BraTS2021_{n}"
        if k != "000":
            return IMAGES / f"BraTS-GLI/{s}/{s}-t1n.nii.gz", IMAGES / f"BraTS-GLI/{s}/{s}-t2w.nii.gz"
        return Path(f"{base}_t1.nii.gz"), Path(f"{base}_t2.nii.gz")
    if d == "BraTS-MEN":
        return IMAGES / f"BraTS-MEN/{s}/{s}-t1n.nii.gz", IMAGES / f"BraTS-MEN/{s}/{s}-t2w.nii.gz"
    if d == "CC359":
        return IMAGES / f"CC359/{s}.nii.gz", None
    if d == "HCP-YA":
        return IMAGES / f"HCP-YA/{s}/T1w/T1w_acpc_dc_restore.nii.gz", IMAGES / f"HCP-YA/{s}/T1w/T2w_acpc_dc_restore.nii.gz"
    raise SystemExit(f"[fatal] unknown dataset {d}")


def prompt(item: dict) -> str:
    q = item["question"].strip()
    if item["question_type"] == "YN":
        return f"{q} Answer yes or no."
    if item["question_type"] == "MCQ":
        opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(item["options"]))
        return f"{q}\n{opts}\nAnswer with ONLY the single letter."
    return f"{q} Answer in a few words."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    args = ap.parse_args()
    items = json.load(open(QA / f"all_public/{args.split}.json"))
    out = OUT / f"neuroqa_{args.split}.jsonl"
    tmp = out.with_suffix(".jsonl.tmp")
    kept, have, miss = [], Counter(), Counter()
    with open(tmp, "w") as f:
        for it in items:
            t1, t2 = series(it)
            want_t2 = bool(it.get("image_path_t2")) and t2 is not None
            if not t1.is_file() or (want_t2 and not t2.is_file()):
                miss[it["dataset"]] += 1
                continue
            p1, p2 = PLANES[it["dataset"]]
            vols = [{"seq": "t1w", "plane": p1, "name": t1.name, "path": str(t1), "acq": ""}]
            if want_t2:
                vols.append({"seq": "t2w", "plane": p2, "name": t2.name, "path": str(t2), "acq": ""})
            key = hashlib.sha1("|".join(v["path"] for v in vols).encode()).hexdigest()[:16]
            task = "report" if it["question_type"] == "Open" else "yesno_terse"
            f.write(json.dumps({
                "source": "neuroqa", "task": task, "study_uid": f"neuroqa_{key}", "volume": vols[0]["path"], "volumes": vols,
                "image_labels": [study_image_label(v) for v in vols], "neuroqa_id": it["neuroqa_id"],
                "dataset": it["dataset"], "question_type": it["question_type"], "category": it["category"],
                "options": it["options"],
                "conversations": [{"role": "user", "content": prompt(it)},
                                  {"role": "assistant", "content": str(it["answer"])}]}, ensure_ascii=False) + "\n")
            kept.append(it)
            have[it["dataset"]] += 1
    os.replace(tmp, out)
    (QA / f"gt_{args.split}_available.json").write_text(json.dumps(kept, ensure_ascii=False))
    print(f"{out}: {len(kept)} of {len(items)} items")
    for d in sorted(set(have) | set(miss)):
        print(f"  {d:10s} with images {have[d]:5d}, images missing {miss[d]:5d}")


if __name__ == "__main__":
    main()
