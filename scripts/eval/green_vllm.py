#!/home/jovyan/data-1/.conda/envs/woo/bin/python
"""GREEN completions by vLLM (user 11/08 ~12:2x KST: "green 뽑을때 병렬화 등 gpu 리소스 최대한 써서 뽑아"): green_max.py's HF workers ran at
3.9 rows/s on 24 processes (generate copies the whole KV cache every step and keeps computing finished rows), vLLM pages the cache
and batches continuously. Same model and revision (StanfordAIMI/GREEN-radllama2-7b @ 832389d5, float16), greedy, 1,280 new tokens.
Only the generation moves: the prompt ids and the decoding are score_green.py's, done here in the woo env with its tokenizer, so
three steps:
    prep  (woo)   the rows still to do (or --uids-from: rows already scored, for the check against HF) -> <work>/vllm_items.jsonl
                  {file, uid, ids}: Scorer's chat template, add_eos_token, truncation at 2048, no padding
    run   (vLLM env, one process per GPU)  items[gpu::n_gpus] -> <work>/vllm_out_g<gpu>.jsonl {file, uid, comp, finish}, resumable
    post  (woo)   -> <work>/r<round>_wv<gpu>.jsonl rows in green_max's worker format, decoded as Scorer.generate (prompt + completion,
                  skip_special_tokens) and cut at the official budget, max_length 2048 counting the padded prompt of the row's batch in
                  score_green (its shard's rows sorted by prompt characters, 8 at a time); green_max.py fill/merge as usual

    python scripts/eval/green_vllm.py prep --reports <jsonl>...
    CUDA_VISIBLE_DEVICES=g /tmp/cube_vllm/bin/python scripts/eval/green_vllm.py run --gpu g --n-gpus 8
    python scripts/eval/green_vllm.py post --round 9
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MODEL = "StanfordAIMI/GREEN-radllama2-7b"
REVISION = "832389d56bbd45a36bbd61dfa4f0be76e99f1dad"
SNAPSHOT = Path("/home/jovyan/data-1/.cache/huggingface/hub/models--StanfordAIMI--GREEN-radllama2-7b/snapshots") / REVISION
MAX_NEW = 1280
EOS = 2


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S KST", time.gmtime(time.time() + 9 * 3600))


def hf_tok():
    """score_green.Scorer.__init__'s tokenizer, without the model."""
    from transformers import AutoTokenizer
    from finetune.vlm.score_green import CHAT_TEMPLATE
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, add_eos_token=True, use_fast=True, trust_remote_code=True,
                                        padding_side="left")
    tok.chat_template = CHAT_TEMPLATE
    tok.pad_token = tok.eos_token
    tok.clean_up_tokenization_spaces = True
    return tok


def lines(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines(keepends=True) if ln.endswith("\n")]


def prep(args) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import green_max as G
    from finetune.vlm.score_green import MAX_LENGTH, load_pairs, make_prompt
    tok, work, out_dir = hf_tok(), Path(args.work_dir), Path(args.out_dir)
    work.mkdir(parents=True, exist_ok=True)
    want = None
    if args.uids_from:                              # check mode: these (file, uid) only, scored before or not
        want = {(r["file"], r["uid"]) for r in map(json.loads, open(args.uids_from))}
    have = G.worker_rows(out_dir / "max_work") if want is None else {}
    items = []
    for rep in args.reports:
        stem, pairs = Path(rep).stem, load_pairs(rep)
        if want is not None:
            todo = [p for p in pairs if (stem, p["uid"]) in want]
        else:
            done = set(have.get(stem, {}))
            for k in range(G.NUM_SHARDS):
                done |= {json.loads(ln)["uid"] for ln in G.complete_lines(G.shard_file(out_dir, stem, k))}
            todo = [p for p in pairs if p["uid"] not in done]
        texts = [tok.apply_chat_template([{"from": "human", "value": make_prompt(p["ref"], p["hyp"])}, {"from": "gpt", "value": ""}],
                                         tokenize=False, add_generation_prompt=True) for p in todo]
        ids = tok(texts, truncation=True, max_length=MAX_LENGTH)["input_ids"] if texts else []
        items += [{"file": stem, "uid": p["uid"], "ids": i} for p, i in zip(todo, ids)]
        print(f"[prep] {stem}: {len(todo)} rows", flush=True)
    items.sort(key=lambda r: -len(r["ids"]))         # dealt round-robin from the longest, so every GPU gets the same mix
    path = work / "vllm_items.jsonl"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in items))
    tmp.replace(path)
    print(f"[prep] {now()} {len(items)} rows -> {path}", flush=True)
    return 0


def run(args) -> int:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    work = Path(args.work_dir)
    items = [r for i, r in enumerate(lines(work / "vllm_items.jsonl")) if i % args.n_gpus == args.gpu]
    out = work / f"vllm_out_g{args.gpu}.jsonl"
    done = {(r["file"], r["uid"]) for r in lines(out)}
    if out.is_file():                               # drop a torn last line before appending
        out.write_text("".join(json.dumps(r) + "\n" for r in lines(out)))
    todo = [r for r in items if (r["file"], r["uid"]) not in done]
    print(f"[run g{args.gpu}] {now()} {len(todo)} of {len(items)} rows to do", flush=True)
    if not todo:
        return 0
    llm = LLM(model=str(SNAPSHOT), tokenizer=str(SNAPSHOT), dtype="float16", max_model_len=args.max_model_len, seed=0,
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, max_num_seqs=args.max_num_seqs, skip_tokenizer_init=True)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW, stop_token_ids=[EOS], detokenize=False)
    t0, n = time.time(), 0
    with open(out, "a") as f:
        for i in range(0, len(todo), args.chunk):
            chunk = todo[i:i + args.chunk]
            res = llm.generate([TokensPrompt(prompt_token_ids=r["ids"]) for r in chunk], sp, use_tqdm=False)
            for r, o in zip(chunk, res):
                c = o.outputs[0]
                f.write(json.dumps({"file": r["file"], "uid": r["uid"], "comp": list(c.token_ids), "finish": c.finish_reason}) + "\n")
            f.flush()
            n += len(chunk)
            rate = n / (time.time() - t0)
            print(f"[run g{args.gpu}] {now()} {n}/{len(todo)} rows, {rate:.2f} rows/s, eta {(len(todo) - n) / rate / 60:.1f} min", flush=True)
    return 0


def padded_lengths(tok, rep: str) -> dict:
    """The official budget counts the batch's left padding: score_green's batches of a whole run of each of its 32 shards (rows
    sorted by prompt characters, stable, then 8 at a time, padded to the longest) -> uid -> padded prompt length."""
    from finetune.vlm.score_green import MAX_LENGTH, load_pairs, make_prompt
    pairs = load_pairs(rep)
    prompts = [make_prompt(p["ref"], p["hyp"]) for p in pairs]
    texts = [tok.apply_chat_template([{"from": "human", "value": q}, {"from": "gpt", "value": ""}], tokenize=False, add_generation_prompt=True)
             for q in prompts]
    n = [len(i) for i in tok(texts, truncation=True, max_length=MAX_LENGTH)["input_ids"]]
    out = {}
    for s in range(32):
        idx = sorted(range(s, len(pairs), 32), key=lambda i: len(prompts[i]))
        for b in range(0, len(idx), 8):
            m = max(n[i] for i in idx[b:b + 8])
            out.update({pairs[i]["uid"]: m for i in idx[b:b + 8]})
    return out


def post(args) -> int:
    from finetune.vlm.score_green import MAX_LENGTH, clean_responses, counts, load_pairs
    tok, work = hf_tok(), Path(args.work_dir)
    ids = {(r["file"], r["uid"]): r["ids"] for r in lines(work / "vllm_items.jsonl")}
    meta, padded = {}, {}
    for f in {k[0] for k in ids}:                   # volume / study_uid as score_green writes them
        rep = str(Path(args.predictions) / f"{f}.jsonl")
        meta.update({(f, p["uid"]): p for p in load_pairs(rep)})
        padded.update({(f, u): m for u, m in padded_lengths(tok, rep).items()})
    total = 0
    for g in range(args.n_gpus):
        rows = lines(work / f"vllm_out_g{g}.jsonl")
        out = work / f"r{args.round}_wv{g}.jsonl"
        recs = []
        for r in rows:
            key = (r["file"], r["uid"])
            if key not in ids:                          # scored by an earlier prep of this work dir, posted and filled then
                continue
            p_ids, comp = ids[key], r["comp"]
            room = MAX_LENGTH - padded[key]             # as out[:, :2048] of a padded HF batch
            eos_at = comp.index(EOS) if EOS in comp else (len(comp) if r["finish"] == "stop" else None)
            full, off = p_ids + comp, p_ids + comp[:max(room, 0)]
            resp, resp_off = (clean_responses(t) for t in tok.batch_decode([full, off], skip_special_tokens=True))
            m, o = meta[key], counts(resp_off)
            recs.append({"file": r["file"], "uid": r["uid"], "volume": m["volume"], "study_uid": m["study_uid"], **counts(resp),
                         "cut": eos_at is None, "response": resp, **{f"{k}_official": v for k, v in o.items()},
                         "cut_official": not (eos_at is not None and eos_at < room)})
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text("".join(json.dumps(x) + "\n" for x in recs))
        tmp.replace(out)
        total += len(recs)
    print(f"[post] {now()} {total} rows -> {work}/r{args.round}_wv*.jsonl", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("prep", "run", "post"))
    ap.add_argument("--reports", nargs="+", default=[])
    ap.add_argument("--out-dir", default=str(ROOT / "finetune/results_report/green"))
    ap.add_argument("--work-dir", default=str(ROOT / "finetune/results_report/green/max_work"))
    ap.add_argument("--predictions", default=str(ROOT / "finetune/results_report/predictions"))
    ap.add_argument("--uids-from", default="", help="check mode: a jsonl of {file, uid}")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n-gpus", type=int, default=8)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=3400)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=2000, help="rows per generate call (resume granularity)")
    ap.add_argument("--round", type=int, default=9)
    args = ap.parse_args()
    return {"prep": prep, "run": run, "post": post}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
