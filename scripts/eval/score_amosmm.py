"""AMOS-MM validation scores per tag, from the predictions of amosmm_report_val and amosmm_vqa_val (scripts/data/build_amosmm_eval_manifests.py):
reports BLEU / ROUGE, pooled and per region, as eval.write_part; multiple choice accuracy, overall and per question type. Strict =
the official DTV2 parse (extract_letter: only a letter counts, unparsed = wrong, chance 25); lenient also credits an answer that states one
option's text. A tag without predictions shows "-".

    python3 scripts/eval/score_amosmm.py [--tags q35_sft_s11734 ...] [--out-json finetune/results_report/amosmm_scores.json]
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from finetune.vlm.eval_deeptumorvqa import extract_letter  # noqa: E402
from finetune.vlm.report_metrics import bleu_from_stats, merge_bleu_stats, score_pair, strip_answer_block  # noqa: E402

RES = REPO / "finetune/results_report"
DATA = REPO / "finetune/vlm/data_meta"


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9.%<>=+-]+", " ", (s or "").lower()).strip(" .")


def option_letter(answer: str, options: dict) -> str:
    """The option whose text the answer states; '' when none or ambiguous (the lenient rule)."""
    opts, a = {k: norm(v) for k, v in options.items()}, norm(answer)
    if not a:
        return ""
    exact = [k for k, v in opts.items() if v and a == v]
    if len(exact) == 1:
        return exact[0]
    cont = [k for k, v in opts.items() if v and (v in a or a in v)]
    return cont[0] if len(cont) == 1 else ""


def preds(ds: str, tag: str) -> dict | None:
    p = RES / "predictions" / f"{ds}_{tag}.jsonl"
    return {r["uid"]: r for r in map(json.loads, open(p))} if p.is_file() else None


def reports(tag: str) -> dict | None:
    rows = preds("amosmm_report_val", tag)
    if rows is None:
        return None
    if len(rows) != 883:
        raise SystemExit(f"[fatal] {tag}: {len(rows)} report rows")
    by = defaultdict(list)
    for r in rows.values():
        b, s = score_pair(strip_answer_block(r["pred"]), strip_answer_block(r["gold"]))
        by["all"].append((b, s))
        by[r["task"]].append((b, s))
    out = {}
    for k, v in by.items():
        bl = bleu_from_stats(merge_bleu_stats([x[0] for x in v]))
        out[k] = {"n": len(v), "bleu1": bl["bleu1"], "bleu4": bl["bleu4"], "len_ratio": bl["len_ratio"],
                  **{m: sum(x[1][m] for x in v) / len(v) for m in ("rouge1", "rouge2", "rougeL")}}
    return out


def vqa(tag: str) -> dict | None:
    rows = preds("amosmm_vqa_val", tag)
    if rows is None:
        return None
    man = [json.loads(line) for line in open(DATA / "amosmm_vqa_val.jsonl")]
    if len(rows) != len(man):
        raise SystemExit(f"[fatal] {tag}: {len(rows)} of {len(man)} multiple-choice rows")
    hit, soft, n, unparsed = defaultdict(int), defaultdict(int), defaultdict(int), 0
    for i, m in enumerate(man):
        pred = rows[f"amosmm_vqa_val:{i}"]["pred"]
        letter = extract_letter(pred)
        unparsed += not letter
        lenient = letter or option_letter(pred, m["options"])
        for k in ("all", m["qa_type"]):
            n[k] += 1
            hit[k] += letter == m["gold_letter"]
            soft[k] += lenient == m["gold_letter"]
    return {"strict": {k: hit[k] / n[k] for k in n}, "lenient": {k: soft[k] / n[k] for k in n}, "n": dict(n), "unparsed": unparsed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=["q35_sft_s11734"], help="prediction tags (Cube-VL: q35_sft_s11734)")
    ap.add_argument("--out-json", default=str(RES / "amosmm_scores.json"))
    a = ap.parse_args()
    res = {t: {"reports": reports(t), "vqa": vqa(t)} for t in a.tags}
    Path(a.out_json).write_text(json.dumps(res, indent=2))

    def pc(x):
        return "-" if x is None else f"{100 * x:.2f}"

    def cell(d, *keys):
        for k in keys:
            d = None if d is None else d.get(k)
        return d

    rows = [("metric", *a.tags)]
    for label, key in (("all", "all"), ("abdomen", "report_abdomen"), ("pelvis", "report_pelvis"), ("chest", "report_chest")):
        for m, mn in (("bleu4", "BLEU-4"), ("rougeL", "ROUGE-L")):
            rows.append((f"reports {label} {mn}", *[pc(cell(r, "reports", key, m)) for r in res.values()]))
    rows.append(("reports length ratio", *["-" if cell(r, "reports", "all", "len_ratio") is None else f"{cell(r, 'reports', 'all', 'len_ratio'):.2f}" for r in res.values()]))
    rows.append(("multiple choice, strict", *[pc(cell(r, "vqa", "strict", "all")) for r in res.values()]))
    rows.append(("multiple choice, lenient", *[pc(cell(r, "vqa", "lenient", "all")) for r in res.values()]))
    rows.append(("no letter (of 2,787)", *[str(cell(r, "vqa", "unparsed")) if cell(r, "vqa") else "-" for r in res.values()]))
    for t in ("anaotomical_identification", "attribute_recognition", "quantitative_assessment", "disease_analysis", "risk_evaluation", "therapeutic_suggestion"):
        rows.append((f"strict {t.replace('anaotomical', 'anatomical')}", *[pc(cell(r, "vqa", "strict", t)) for r in res.values()]))
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for k, r in enumerate(rows):
        print("| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |")
        if k == 0:
            print("|" + "|".join("-" * (x + 2) for x in w) + "|")
    print("\nChance 25.00. Reports: 883 rows (abdomen 399, pelvis 350, chest 134); multiple choice: 2,787 rows on 304 volumes, 2 SE about 1.9 points.")


if __name__ == "__main__":
    main()
