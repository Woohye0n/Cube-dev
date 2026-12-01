"""Score SGMRI-VQA volume-level predictions with the benchmark's own evaluation (third_party/sgmri_vqa, commit d68025d):

    python3 scripts/eval/score_sgmri.py --tag T [--flair-only] --judge none              # AR-Score without a judge
    python3 scripts/eval/score_sgmri.py --tag T [--flair-only] --judge collect           # record the judge prompts
    python3 scripts/eval/score_sgmri.py --tag T [--flair-only] --judge qwen --replies R  # AR-Score with the local judge's replies

Reads finetune/results_report/predictions/sgmri_test_<tag>.jsonl (eval.py, experiments/vlm3d/run.py and eval_nvfm_llm.py key rows
"sgmri_test:<line of finetune/vlm/data_meta/sgmri_test.jsonl>"; the raw text is scored), writes the official inference file
finetune/results_report/benchmarks/sgmri/<tag>_inference.json and runs sgmriqa.run_evaluation.evaluate_model on it, then a table of the
paper's volume-level columns (Detection, Counting, Classification = A-Score; Localization V = V-Score mIoU; Localization AR, Captioning AR
= AR-Score; Avg = their mean) for brain, knee and both: sgmri_<tag>.score.json (judge qwen) or sgmri_<tag>.nojudge.score.json.
The judge (user ~20:1x KST 11/08: "GPT 대신 Qwen3.8-27B로 로컬에서 일단 채점해봐"): the scorer's _compute_gpt_score runs unchanged (its prompt, its
parsing of the three numbers, its self-score normalisation, 0 on an unparsable reply) with a stand-in for the openai module whose client
answers from scripts/eval/sgmri_judge_vllm.py's replies (Qwen/Qwen3.8-27B, local): nothing is sent out. --judge none: the key is empty and the
judge is skipped, AR-Score = mean of BERTScore, BLEU, ROUGE-L (the scorer's own rule without a judge). python-dotenv is stubbed (no .env is
read). BERTScore: one cached bert_score.BERTScorer with the defaults the scorer's per-item bert_score.score(lang="en", rescale) uses
(roberta-large, layer 17, baseline rescaling) -- the same numbers, without reloading the model for every item.
--flair-only: brain FLAIR rows only (BrainGemma3D reads FLAIR alone).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import types
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "finetune/results_report"
OUT = RES / "benchmarks" / "sgmri"
MAN = Path(os.environ.get("SGMRI_MANIFEST", REPO / "finetune/vlm/data_meta/sgmri_test.jsonl"))   # override: self-tests
JUDGE = "Qwen/Qwen3.8-27B @ 37561816 (local vLLM, thinking off, temperature 0, 20 new tokens)"
COLS = [("detection", "a_score", "Detection"), ("counting", "a_score", "Counting"), ("classification", "a_score", "Classification"),
        ("localization", "v_score", "Localization (V)"), ("localization", "ar_score", "Localization (AR)"),
        ("captioning", "ar_score", "Captioning (AR)")]


def key_of(prompt: str) -> str:
    return hashlib.sha1(prompt.encode()).hexdigest()


def fake_openai(reply):
    """A stand-in for the openai module: OpenAI(...).chat.completions.create(**kw) -> reply(the user message)."""
    def create(**kw):
        text = reply(kw["messages"][0]["content"])
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])
    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    return types.SimpleNamespace(OpenAI=lambda *a, **k: client)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--flair-only", action="store_true")
    ap.add_argument("--judge", choices=("none", "collect", "qwen"), required=True)
    ap.add_argument("--replies", default="")
    a = ap.parse_args()
    man = [json.loads(line) for line in open(MAN)]
    qa = {p: json.load(open(REPO / f"datasets/SGMRI-VQA/qa/{p}_test_volume_qa.json")) for p in ("brain", "knee")}
    results, n_pred = [], 0
    for line in open(RES / "predictions" / f"sgmri_test_{a.tag}.jsonl"):
        p = json.loads(line)
        m = man[int(p["uid"].rsplit(":", 1)[1])]
        if a.flair_only and m.get("modality") != "FLAIR":
            continue
        n_pred += 1
        x = qa[m["dataset"]][int(m["sgmri_id"].rsplit("_", 1)[1])]
        assert x["volume_id"] == m["volume_id"] and x["question"].strip() == m["conversations"][0]["content"]
        results.append({"sample_id": m["sgmri_id"], "dataset": m["dataset"], "level": "volume_level", "task": m["sg_task"],
                        "qa_type": m["qa_type"], "question": x["question"], "model_output": str(p.get("raw", p.get("pred", ""))),
                        "gt_answer": str(x["answer"]), "gt_reasoning": str(x.get("reasoning", "")),
                        "labels": list((x.get("ground_truth") or {}).get("final_diagnosis") or []), "bboxes": []})
    OUT.mkdir(parents=True, exist_ok=True)
    key = f"{a.tag}_{a.judge}"
    (OUT / f"{key}_inference.json").write_text(json.dumps({"model_key": key, "model_name": a.tag, "prompt_mode": "minimal",
                                                          "total_samples": len(results), "results": results}, ensure_ascii=False))
    sys.modules["dotenv"] = types.SimpleNamespace(load_dotenv=lambda *x, **k: False)
    asked, missing = {}, []
    if a.judge == "none":
        os.environ["OPENAI_API_KEY"] = ""                              # the scorer then skips its judge
    else:
        os.environ["OPENAI_API_KEY"] = "local-judge"                   # only checked for being set; the client below is local
        if a.judge == "collect":
            def reply(prompt):
                asked[key_of(prompt)] = prompt
                return "5,5,5"                                         # any parsable reply, so that the self-score prompt is asked too
        else:
            got = {r["key"]: r["text"] for r in map(json.loads, open(a.replies))}

            def reply(prompt):
                k = key_of(prompt)
                if k not in got:
                    missing.append(k)
                    raise KeyError(k)
                return got[k]
        sys.modules["openai"] = fake_openai(reply)
    sys.path.insert(0, str(REPO / "third_party/sgmri_vqa/src"))
    logging.basicConfig(level=logging.WARNING)
    import torch
    from bert_score import BERTScorer

    from sgmriqa.metrics import ar_score
    from sgmriqa.run_evaluation import evaluate_model
    scorer = BERTScorer(lang="en", rescale_with_baseline=True, device="cuda" if torch.cuda.is_available() else "cpu")

    def bertscore(candidate, reference):
        try:
            return float(scorer.score([candidate], [reference])[2][0])
        except Exception:                                              # noqa: BLE001 -- as the scorer's own (None on failure)
            return None
    ar_score._compute_bertscore = bertscore
    evaluate_model(key, eval_mode="video", inference_dir=str(OUT), output_dir=str(OUT), gpt_judge_model="gpt-4o")
    if a.judge == "collect":
        with open(OUT / f"{a.tag}_judge_prompts.jsonl", "w") as f:
            for k, pr in asked.items():
                f.write(json.dumps({"key": k, "prompt": pr}) + "\n")
        print(f"{a.tag}: {len(asked)} judge prompts -> {OUT / f'{a.tag}_judge_prompts.jsonl'}")
        return 0
    if missing:
        raise SystemExit(f"[fatal] {len(missing)} judge prompts without a reply (run scripts/eval/sgmri_judge_vllm.py on the collected prompts)")
    ev = json.load(open(OUT / f"{key}_video_evaluation.json"))
    acc = defaultdict(lambda: [0.0, 0])
    for r in ev["results"]:
        for part in (r["dataset"], "all"):
            for task, metric, _ in COLS:
                if r["task"] == task and metric in r["scores"] and r["scores"][metric].get(metric) is not None:
                    acc[(part, task, metric)][0] += r["scores"][metric][metric]
                    acc[(part, task, metric)][1] += 1
    table = {}
    for part in ("brain", "knee", "all"):
        row = {}
        for task, metric, name in COLS:
            s, n = acc[(part, task, metric)]
            row[name] = {"mean": 100 * s / n, "n": n} if n else None
        vals = [v["mean"] for v in row.values() if v]
        row["Avg"] = {"mean": sum(vals) / len(vals), "n": len(vals)} if len(vals) == len(COLS) else None
        table[part] = row
    judge = JUDGE if a.judge == "qwen" else "none: AR = mean of BERTScore, BLEU, ROUGE-L"
    score = {"tag": a.tag, "n_predictions": n_pred, "flair_only": a.flair_only, "judge": judge, "table": table,
             "aggregates": ev.get("aggregates")}
    name = f"sgmri_{a.tag}.score.json" if a.judge == "qwen" else f"sgmri_{a.tag}.nojudge.score.json"
    (RES / "benchmarks" / name).write_text(json.dumps(score, indent=1))
    for part in ("brain", "knee", "all"):
        print(part.ljust(6), "  ".join(f"{k} {v['mean']:.2f}" if v else f"{k} -" for k, v in table[part].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
