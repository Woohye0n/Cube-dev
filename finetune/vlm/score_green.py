"""GREEN score of generated reports (Ostmeier et al., EMNLP Findings 2024; github.com/Stanford-AIMI/GREEN, MIT).

    # one shard per process (it loads the model once and works through every file), then the merge
    python -m finetune.vlm.score_green --reports finetune/results_report/predictions/<ds>_<tag>.jsonl ... \
        --out-dir finetune/results_report/green --num-shards 32 --shard 0
    python -m finetune.vlm.score_green --reports ... --out-dir finetune/results_report/green --num-shards 32 --merge

A radiology LLM (StanfordAIMI/GREEN-radllama2-7b, trained on chest X-ray report pairs, so CT and MR reports are outside
its training domain) reads the reference and the candidate and writes counts of clinically significant errors per
category and of matched findings; GREEN = matched / (matched + significant errors), 0 when it finds no match, averaged
over the reports. Both reports go in with the <answer> block removed, as every report metric here.

Unchanged from green_score/{green,utils}.py at commit of the clone (checked against tests/test_repro.py's expected
completions by --selftest): make_prompt (each report cut to its first 300 words), clean_responses, the chat template,
left padding with pad = eos, add_eos_token, truncation at 2048 tokens, float16, greedy, generate(max_length=2048),
batch size 8, parse_error_counts, compute_green. Its torch.distributed setup and the summary's sentence clustering are
left out: shards here are independent processes and only the counts are kept.

Changed: rows are sorted by prompt length before batching, so that a long prompt does not take the generation budget
of a short one in its batch; and the generation budget. Official = max_length 2048 counting the prompt, written for
chest X-ray reports: a CT-RATE or MR-RATE pair has a prompt of 1,200-1,500 tokens and the completion needs 700-950, so
about a third of the completions end before [Matched Findings] or inside the errors, and compute_green then gives 0
(8 of 47 rows in a trial). Here each row gets --max-new-tokens (1280) after its prompt. Greedy output is a prefix of
that, so both are kept per row: green / matched / sig_errors / cut from the whole completion, *_official from the same
tokens cut at the official budget. n_cut counts completions that reached the budget without eos, n_no_match those
without a [Matched Findings] count.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_MODEL = "StanfordAIMI/GREEN-radllama2-7b"
DEFAULT_REVISION = "832389d56bbd45a36bbd61dfa4f0be76e99f1dad"
MAX_LENGTH = 2048
CHAT_TEMPLATE = ("{% for message in messages %}\n{% if message['from'] == 'human' %}\n{{ '<|user|>\n' + message['value'] "
                 "+ eos_token }}\n{% elif message['from'] == 'system' %}\n{{ '<|system|>\n' + message['value'] + eos_token "
                 "}}\n{% elif message['from'] == 'gpt' %}\n{{ '<|assistant|>\n'  + message['value'] + eos_token }}\n{% "
                 "endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}")
CATEGORIES = ("Clinically Significant Errors", "Clinically Insignificant Errors", "Matched Findings")
SUB_CATEGORIES = ("(a) False report of a finding in the candidate",
                  "(b) Missing a finding present in the reference",
                  "(c) Misidentification of a finding's anatomic location/position",
                  "(d) Misassessment of the severity of a finding",
                  "(e) Mentioning a comparison that isn't in the reference",
                  "(f) Omitting a comparison detailing a change from a prior study")


def make_prompt(text1: str, text2: str, max_len: int = 300) -> str:
    """green_score.utils.make_prompt, verbatim."""
    text1 = " ".join(text1.split()[:max_len])
    text2 = " ".join(text2.split()[:max_len])
    prompt = f"Objective: Evaluate the accuracy of a candidate radiology report in comparison to a reference radiology report composed by expert radiologists.\n\n    Process Overview: You will be presented with:\n\n    1. The criteria for making a judgment.\n    2. The reference radiology report.\n    3. The candidate radiology report.\n    4. The desired format for your assessment.\n\n    1. Criteria for Judgment:\n\n    For each candidate report, determine:\n\n    The count of clinically significant errors.\n    The count of clinically insignificant errors.\n\n    Errors can fall into one of these categories:\n\n    a) False report of a finding in the candidate.\n    b) Missing a finding present in the reference.\n    c) Misidentification of a finding's anatomic location/position.\n    d) Misassessment of the severity of a finding.\n    e) Mentioning a comparison that isn't in the reference.\n    f) Omitting a comparison detailing a change from a prior study.\n    Note: Concentrate on the clinical findings rather than the report's writing style. Evaluate only the findings that appear in both reports.\n\n    2. Reference Report:\n    {text1}\n\n    3. Candidate Report:\n    {text2}\n\n    4. Reporting Your Assessment:\n\n    Follow this specific format for your output, even if no errors are found:\n    ```\n    [Explanation]:\n    <Explanation>\n\n    [Clinically Significant Errors]:\n    (a) <Error Type>: <The number of errors>. <Error 1>; <Error 2>; ...; <Error n>\n    ....\n    (f) <Error Type>: <The number of errors>. <Error 1>; <Error 2>; ...; <Error n>\n\n    [Clinically Insignificant Errors]:\n    (a) <Error Type>: <The number of errors>. <Error 1>; <Error 2>; ...; <Error n>\n    ....\n    (f) <Error Type>: <The number of errors>. <Error 1>; <Error 2>; ...; <Error n>\n\n    [Matched Findings]:\n    <The number of matched findings>. <Finding 1>; <Finding 2>; ...; <Finding n>\n    ```\n"  # noqa: E501
    return prompt


def clean_responses(response: str) -> str:
    """green_score.utils.clean_responses; its `("a" or "b") in response` test reads as the first string only."""
    if "[Explanation]:" in response:
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1]
        if "[Explanation]:\n    <Explanation>\n" in response:
            response = response.split("[Explanation]:")[1]
        else:
            response = response.split("[Explanation]:")[-1]
    if "<|assistant|>" in response:
        response = response.split("<|assistant|>")[-1]
    return response.replace("</s>", "").replace("<unk>", "")


def parse_error_counts(text: str, category: str) -> tuple[int, list[int]]:
    """green_score.green.GREEN.parse_error_counts (for_reward=False)."""
    category_text = re.search(rf"\[{category}\]:\s*(.*?)(?:\n\s*\n|\Z)", text, re.DOTALL)
    sum_counts, sub_counts = 0, [0 for _ in range(6)]
    if not category_text:
        return sum_counts, sub_counts
    if category_text.group(1).startswith("No"):
        return sum_counts, sub_counts
    if category == "Matched Findings":
        counts = re.findall(r"^\b\d+\b(?=\.)", category_text.group(1))
        if len(counts) > 0:
            sum_counts = int(counts[0])
        return sum_counts, sub_counts
    sub_categories = [s.split(" ", 1)[0] + " " for s in SUB_CATEGORIES]
    matches = sorted(re.findall(r"\([a-f]\) .*", category_text.group(1)))
    if len(matches) == 0:
        matches = sorted(re.findall(r"\([1-6]\) .*", category_text.group(1)))
        sub_categories = [f"({i})" + " " for i in range(1, len(SUB_CATEGORIES) + 1)]
    for position, sub_category in enumerate(sub_categories):
        for match in range(len(matches)):
            if matches[match].startswith(sub_category):
                count = re.findall(r"(?<=: )\b\d+\b(?=\.)", matches[match])
                if len(count) > 0:
                    sub_counts[position] = int(count[0])
    return sum(sub_counts), sub_counts


def compute_green(response: str) -> float:
    """green_score.green.GREEN.compute_green."""
    _, sig_errors = parse_error_counts(response, CATEGORIES[0])
    matched_findings, _ = parse_error_counts(response, CATEGORIES[2])
    if matched_findings == 0:
        return 0
    return matched_findings / (matched_findings + sum(sig_errors))


class Scorer:
    def __init__(self, model_id: str, revision: str, device: str, batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float16,
                                                          device_map={"": device}, trust_remote_code=True).eval()
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, add_eos_token=True, use_fast=True,
                                                 trust_remote_code=True, padding_side="left")
        self.tok.chat_template = CHAT_TEMPLATE
        self.tok.pad_token = self.tok.eos_token
        self.tok.clean_up_tokenization_spaces = True
        assert self.tok.padding_side == "left"

    def texts(self, prompts: list[str]) -> list[str]:
        return [self.tok.apply_chat_template([{"from": "human", "value": p}, {"from": "gpt", "value": ""}],
                                             tokenize=False, add_generation_prompt=True) for p in prompts]

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[dict]:
        """-> per prompt the cleaned completion and whether it ended without eos, for the whole budget and the official
        one (max_length 2048 counting the padded prompt)."""
        enc = self.tok(self.texts(prompts), return_tensors="pt", padding=True, truncation=True,
                       max_length=MAX_LENGTH).to(self.device)
        n_in = enc["input_ids"].shape[1]
        with self.torch.inference_mode():
            out = self.model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                      eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id,
                                      max_new_tokens=max_new_tokens, max_length=None, do_sample=False,
                                      temperature=None, top_p=None)
        off = out[:, :MAX_LENGTH]
        eos = self.tok.eos_token_id
        cut = (out[:, n_in:] != eos).all(dim=1).tolist()
        cut_off = (off[:, n_in:] != eos).all(dim=1).tolist()
        full_txt = self.tok.batch_decode(out, skip_special_tokens=True)
        off_txt = self.tok.batch_decode(off, skip_special_tokens=True)
        return [{"response": clean_responses(f), "cut": c, "response_official": clean_responses(o), "cut_official": co}
                for f, c, o, co in zip(full_txt, cut, off_txt, cut_off)]


def load_pairs(path: str) -> list[dict]:
    """GREEN_KEEP_ANSWER=1: the prediction keeps its <answer> block (the reference never does)."""
    from finetune.vlm.report_metrics import strip_answer_block
    keep = os.environ.get("GREEN_KEEP_ANSWER") == "1"
    rows = [json.loads(line) for line in open(path)]
    return [{"uid": r["uid"], "volume": r["volume"], "study_uid": r.get("study_uid"),
             "ref": strip_answer_block(r["gold"]), "hyp": r["pred"].strip() if keep else strip_answer_block(r["pred"])}
            for r in rows]


def shard_path(args, reports: str, shard: int) -> Path:
    return Path(args.out_dir) / f"{Path(reports).stem}_s{shard}of{args.num_shards}.jsonl"


def counts(resp: str) -> dict:
    sig_total, sig = parse_error_counts(resp, CATEGORIES[0])
    _, ins = parse_error_counts(resp, CATEGORIES[1])
    matched, _ = parse_error_counts(resp, CATEGORIES[2])
    return {"green": compute_green(resp), "matched": matched, "sig_errors": sig, "insig_errors": ins}


def run_shard(args, reports: str, scorer: Scorer | None) -> Scorer | None:
    out = shard_path(args, reports, args.shard)
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(reports)[args.shard::args.num_shards]
    done = set()
    if out.is_file():                             # a restart keeps complete lines only
        lines = out.read_text().splitlines(keepends=True)
        keep = [ln for ln in lines if ln.endswith("\n")]
        if len(keep) != len(lines):
            out.write_text("".join(keep))
        done = {json.loads(ln)["uid"] for ln in keep}
    todo = [p for p in pairs if p["uid"] not in done]
    print(f"[green] {Path(reports).stem} shard {args.shard}/{args.num_shards}: {len(pairs)} rows, {len(todo)} to do",
          flush=True)
    if not todo:
        return scorer
    scorer = scorer or Scorer(args.model, args.revision, args.device, args.batch_size)
    for p in todo:
        p["prompt"] = make_prompt(p["ref"], p["hyp"])
    todo.sort(key=lambda p: len(p["prompt"]))
    t0, n = time.time(), 0
    with open(out, "a") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            for p, g in zip(batch, scorer.generate([b["prompt"] for b in batch], args.max_new_tokens)):
                off = counts(g["response_official"])
                f.write(json.dumps({"uid": p["uid"], "volume": p["volume"], "study_uid": p["study_uid"],
                                    **counts(g["response"]), "cut": bool(g["cut"]), "response": g["response"],
                                    **{f"{k}_official": v for k, v in off.items()},
                                    "cut_official": bool(g["cut_official"])}) + "\n")
            f.flush()
            n += len(batch)
            if (i // args.batch_size) % 10 == 0:
                rate = n / (time.time() - t0)
                print(f"[green] {n}/{len(todo)} {rate:.2f} rows/s eta {(len(todo) - n) / rate / 60:.1f} min", flush=True)
    print(f"[done] {out}", flush=True)
    return scorer


def merge(args, reports: str) -> None:
    import numpy as np
    want = {p["uid"] for p in load_pairs(reports)}
    rows, missing = [], []
    for s in range(args.num_shards):
        p = shard_path(args, reports, s)
        if not p.is_file():
            missing.append(s)
            continue
        rows.extend(json.loads(ln) for ln in open(p))
    got = [r["uid"] for r in rows]
    if missing or len(got) != len(set(got)) or set(got) != want:
        raise SystemExit(f"[fatal] {reports}: missing shards {missing}, {len(got)} rows, {len(set(got))} unique, "
                         f"{len(want)} wanted")

    def block(suffix: str) -> dict:
        green = np.array([r["green" + suffix] for r in rows], dtype=float)
        sig = np.array([r["sig_errors" + suffix] for r in rows], dtype=float)
        matched = np.array([r["matched" + suffix] for r in rows], dtype=float)
        return {"green": float(green.mean()), "green_std": float(green.std()), "matched_mean": float(matched.mean()),
                "sig_errors_mean": float(sig.sum(axis=1).mean()),
                "sig_errors_mean_by_category": dict(zip(SUB_CATEGORIES, sig.mean(axis=0).tolist())),
                "n_no_match": int((matched == 0).sum()), "n_cut": int(sum(r["cut" + suffix] for r in rows))}

    res = {"reports": str(reports), "n": len(rows), "model": args.model, "revision": args.revision,
           "max_new_tokens": args.max_new_tokens, "budget": block(""), "official_budget": block("_official")}
    print(json.dumps({k: ({a: b for a, b in v.items() if a != "sig_errors_mean_by_category"} if isinstance(v, dict) else v)
                      for k, v in res.items()}), flush=True)
    (Path(args.out_dir) / f"{Path(reports).stem}.green.json").write_text(json.dumps(res, indent=2))


def selftest(args) -> None:
    """tests/test_repro.py of the GREEN repo (--selftest <path>): the expected completions, with its own normalisation."""
    import ast
    tree = ast.parse(Path(args.selftest).read_text())
    want = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("refs", "hyps",
                                                                                   "expected_green_score_list"):
            want[node.targets[0].id] = ast.literal_eval(node.value)
    scorer = Scorer(args.model, args.revision, args.device, args.batch_size)
    prompts = [make_prompt(r, h) for r, h in zip(want["refs"], want["hyps"])]
    norm = lambda s: s.strip().replace("</s>", "").replace(":\n", "")  # noqa: E731
    got = scorer.generate(prompts, args.max_new_tokens)
    same = 0
    for i, (g, exp) in enumerate(zip(got, want["expected_green_score_list"])):
        resp, cut = g["response"], g["cut"]
        ok = norm(resp) == norm(exp) and norm(g["response_official"]) == norm(exp)
        same += ok
        print(f"[{i}] {'same' if ok else 'DIFFERENT'} cut={cut} green {compute_green(resp):.4f} expected "
              f"{compute_green(exp):.4f}", flush=True)
        if not ok:
            print("  got     :", repr(norm(resp)[:400]))
            print("  expected:", repr(norm(exp)[:400]))
    print(f"[selftest] {same}/{len(prompts)} completions identical")
    enc = scorer.tok(scorer.texts(prompts[:1]), add_special_tokens=True)
    ids = enc["input_ids"][0]
    print("[selftest] first ids", ids[:6], "last ids", ids[-6:], "n", len(ids))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", nargs="+", default=[], help="predictions jsonl of finetune/cube_vl/eval.py")
    ap.add_argument("--out-dir", default=str(REPO / "finetune/results_report/green"))
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--selftest", default="", help="path of the GREEN repo's tests/test_repro.py")
    args = ap.parse_args()
    if args.selftest:
        selftest(args)
    elif args.merge:
        for r in args.reports:
            merge(args, r)
    else:
        scorer = None
        for r in args.reports:
            scorer = run_shard(args, r, scorer)


if __name__ == "__main__":
    main()
