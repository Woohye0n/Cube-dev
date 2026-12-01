"""DTV2 (DeepTumorVQA 2.0) train questions as finetune/cube_vl/train.py manifests, in the prompt eval.py scores DTV2 with
(Cube-VL's SFT source dtv2, run_cube_vl.sh EXTRA_SRC):

    python3 scripts/data/build_dtv2_train_manifest.py                    # env `woo`, CPU only

Source datasets_vlm/DeepTumorVQA2/train/train_qa.csv (428,050 questions on 8,334 AbdomenAtlas3 CTs). User turn = the image,
then eval_deeptumorvqa._official_user_text (modality line, patient, spacing + shape for numeric subtypes, the lettered
question, "Answer with ONLY the single letter"), exactly as eval.py builds it; assistant turn "Answer: <letter>" (eval.py
appends "Answer:" after the generation prompt and scores the letter that follows). Dropped: every question on a CT of the
DTV2 test set (benchmark/test_qa.jsonl; 68 CTs), questions whose gold is not one A-D letter among its options
(eval.py skips those as well), and HOLDOUT CTs drawn (seed 0) from the rest, which become the validation manifest
(val loss only). Volume path = eval.py's (resolve_npy_path of datasets/npy256/ct/AbdomenAtlas3/<id>/ct.npy). Output
finetune/vlm/data_meta/dtv2_train.jsonl and dtv2_val.jsonl (tmp + rename).
"""
import csv
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from finetune.vlm.dataset import IMAGE_PLACEHOLDER  # noqa: E402
from finetune.vlm.eval_deeptumorvqa import OPTIONS, QA_PATH, VOLROOT, _official_user_text  # noqa: E402
from cube.data.volume_preprocessing import resolve_npy_path  # noqa: E402

TRAIN_CSV = REPO / "datasets_vlm/DeepTumorVQA2/train/train_qa.csv"
OUT = REPO / "finetune/vlm/data_meta"
HOLDOUT = 100
#: train_qa.csv column -> the test_qa.jsonl key _official_user_text reads
COLS = {"Question ID": "qid", "Image ID": "image_id", "spacing": "spacing", "shape": "shape", "sex": "sex", "age": "age",
        "scanner": "scanner", "contrast": "contrast", "question": "question", "answer": "answer",
        "multiple-choice question": "mc_question", "correct option": "correct_option", "organ": "organ",
        "lesion": "lesion", "question type": "question_type", "question subtype": "question_subtype"}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def main() -> None:
    test_ids = {json.loads(line)["image_id"] for line in open(QA_PATH) if line.strip()}
    rows, drop = [], Counter()
    for c in csv.DictReader(open(TRAIN_CSV)):
        r = {k: c[s] for s, k in COLS.items()}
        gold = r["correct_option"].strip().upper()
        mc = r["mc_question"].strip()
        if r["image_id"] in test_ids:
            drop["test CT"] += 1
            continue
        if not mc or gold not in OPTIONS or not re.search(rf"(?:^|\s){gold}:\s", mc):
            drop["no single A-D gold among the options"] += 1
            continue
        rows.append((r, gold))
    cases = sorted({r["image_id"] for r, _ in rows})
    held = set(random.Random(0).sample(cases, HOLDOUT))
    vol = {i: str(resolve_npy_path(VOLROOT / i / "ct.npy")) for i in cases}
    missing = [i for i in cases if not Path(vol[i]).is_file()]
    if missing:
        raise SystemExit(f"[fatal] {len(missing)} CT(s) not local, e.g. {missing[:3]}")
    out = {"train": [], "val": []}
    for r, gold in rows:
        out["val" if r["image_id"] in held else "train"].append({
            "source": "dtv2", "task": "dtv2_mc", "volume": vol[r["image_id"]],
            "conversations": [{"role": "user", "content": IMAGE_PLACEHOLDER + "\n" + _official_user_text(r)},
                              {"role": "assistant", "content": f"Answer: {gold}"}],
            "qid": r["qid"], "image_id": r["image_id"], "question_type": r["question_type"],
            "question_subtype": r["question_subtype"]})
    for split, rs in out.items():
        write_jsonl(OUT / f"dtv2_{split}.jsonl", rs)
        print(f"{split}: {len(rs):,} questions on {len({x['image_id'] for x in rs}):,} CTs -> {OUT / f'dtv2_{split}.jsonl'}")
    print(f"dropped: {dict(drop)}; test CTs among the train CSV's: {len(test_ids & {r['image_id'] for r, _ in rows} )} "
          f"after the filter (must be 0)")


if __name__ == "__main__":
    main()
