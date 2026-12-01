"""finetune/cube_vl/eval.py predictions of the NeuroQA / BrainTRACE manifests -> each benchmark's own prediction format.

    python3 scripts/eval/export_benchmark_preds.py --benchmark neuroqa --tag q35_sft_s11734
        -> finetune/results_report/benchmarks/neuroqa_<tag>.json   [{"neuroqa_id", "prediction"}], for
           python third_party/neuroqa/eval/evaluate.py --predictions ... --ground-truth datasets/NeuroQA/qa/gt_test_available.json
    python3 scripts/eval/export_benchmark_preds.py --benchmark braintrace --tag nvfm
        -> finetune/results_report/benchmarks/braintrace_<tag>{,_heldout}.jsonl   {"item_id", "output"} per row, a case as one
           row with its steps, for python third_party/braintrace/scoring/score.py --dataset datasets/BrainTRACE \
           --predictions ... --out-dir ... --mode closed   (open + case need the OpenAI judge)
"_heldout" = the items of patients in MR-RATE val / test only (the rest are in the split the models trained on).
Rows whose sequence failed to load carry dropped_seqs; eval.py rebuilds their prompt as a report request, so they are
refused here rather than scored.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "finetune/results_report"
DATA = REPO / "finetune/vlm/data_meta"


def rows(ds: str, tag: str) -> list[tuple[dict, dict]]:
    man = [json.loads(line) for line in open(DATA / f"{ds}.jsonl")]
    out = []
    for line in open(RES / "predictions" / f"{ds}_{tag}.jsonl"):
        p = json.loads(line)
        if p.get("dropped_seqs"):
            raise SystemExit(f"[fatal] {p['uid']}: dropped sequences {p['dropped_seqs']}")
        out.append((p, man[int(p["uid"].rsplit(":", 1)[1])]))
    return out


def neuroqa(tag: str, ds: str) -> None:
    res = []
    for p, m in rows(ds, tag):
        t = p["pred"].strip()
        if m["question_type"] == "YN":
            w = re.match(r"\W*(yes|no)\b", t, re.I)
            t = w.group(1).capitalize() if w else t
        elif m["question_type"] == "MCQ":
            w = re.match(r"\W*([A-D])\b", t)
            t = w.group(1) if w else t
        res.append({"neuroqa_id": m["neuroqa_id"], "prediction": t})
    out = RES / "benchmarks" / f"neuroqa_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False))
    print(out, len(res))


def braintrace(tag: str, ds: str = "braintrace_test") -> None:
    single, cases, split = {}, defaultdict(list), {}
    stem = ds.removesuffix("_test")
    for p, m in rows(ds, tag):
        split[m["item_id"]] = m["mr_split"]
        if m["answer_type"] == "chain":
            cases[m["item_id"]].append({"step_id": m["step_id"], "raw_output": p["pred"].strip(), "n_images": len(m["volumes"])})
        else:
            single[m["item_id"]] = {"item_id": m["item_id"], "output": p["pred"].strip()}
    for iid, steps in cases.items():
        single[iid] = {"item_id": iid, "template": "L5.5", "level": 5, "track": "case_reasoning", "steps": steps,
                       "all_steps_completed": True, "skip_reason": None}
    out = RES / "benchmarks" / f"{stem}_{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f, open(out.with_name(f"{stem}_{tag}_heldout.jsonl"), "w") as h:
        for iid, r in single.items():
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            if split[iid] != "train":
                h.write(line)
    print(out, len(single), "held out", sum(v != "train" for v in split.values()))


def main() -> None:
    global RES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=("neuroqa", "braintrace"), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dataset", default="", help="manifest name; default neuroqa_test / braintrace_test (also braintrace_tp_test)")
    ap.add_argument("--res-report", default=str(RES), help="tests")
    a = ap.parse_args()
    RES = Path(a.res_report)
    neuroqa(a.tag, a.dataset or "neuroqa_test") if a.benchmark == "neuroqa" else braintrace(a.tag, a.dataset or "braintrace_test")


if __name__ == "__main__":
    sys.exit(main())
