"""AMOS-MM validation (400 CT volumes, never in the VLM's training: finetune/vlm/data_meta/amos_val.jsonl) as two manifests
finetune/cube_vl/eval.py reads:

    python3 scripts/data/build_amosmm_eval_manifests.py                  # env `woo`

Output finetune/vlm/data_meta/amosmm_report_val.jsonl (883 rows: report_abdomen, report_pelvis, report_chest, gold = the region's
findings) and amosmm_vqa_val.jsonl (2,787 multiple-choice rows, task "yesno_terse", as the NeuroQA and BrainTRACE manifests: 8 new
tokens, the first letter is scored; the prompt and gold of amos_val.jsonl unchanged, plus gold_letter, options and qa_type from
datasets_vlm/AMOS-MM/vqa_train_val.json). scripts/eval/score_amosmm.py scores both.
"""
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "finetune/vlm/data_meta/amos_val.jsonl"
QA = REPO / "datasets_vlm/AMOS-MM/vqa_train_val.json"
OUT = REPO / "finetune/vlm/data_meta"


def main() -> None:
    qa = {}
    for item in json.load(open(QA))["validation"]:
        for x in item["labels"].get("qa", []):
            qa[(Path(item["image"]).name, x["question"].strip())] = x
    report, vqa, miss = [], [], 0
    for line in open(SRC):
        r = json.loads(line)
        if r["task"] != "vqa":
            report.append(r)
            continue
        q = r["conversations"][0]["content"].replace("<image>", "").strip().split("\n")[0].strip()
        x = qa.get((Path(r["volume"]).name, q))
        gold = r["conversations"][1]["content"].strip()
        letter = re.match(r"[A-D]", gold)
        if x is None or letter is None:
            miss += 1
            continue
        vqa.append({**r, "task": "yesno_terse", "gold_letter": letter.group(0), "options": x["options"], "qa_type": x.get("type")})
    if miss:
        raise SystemExit(f"[fatal] {miss} VQA rows without a source question or a gold letter")
    for name, rows in (("amosmm_report_val", report), ("amosmm_vqa_val", vqa)):
        tmp = OUT / f"{name}.jsonl.tmp"
        with open(tmp, "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.replace(tmp, OUT / f"{name}.jsonl")
        print(name, len(rows), Counter(r["task"] for r in rows).most_common(), len({r["volume"] for r in rows}), "volumes")
    print(Counter(r["qa_type"] for r in vqa).most_common(), Counter(r["gold_letter"] for r in vqa).most_common(), file=sys.stdout)


if __name__ == "__main__":
    main()
