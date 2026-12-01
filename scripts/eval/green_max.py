#!/home/jovyan/data-1/.conda/envs/woo/bin/python
"""GREEN with the GPUs full (user 11/08 ~12:2x KST: "green 뽑을때 병렬화 등 gpu 리소스 최대한 써서 뽑아").

The scoring is finetune/vlm/score_green.py's (Scorer, make_prompt, counts and both budgets are imported, not copied); only
the scheduling differs. score_green runs one process per shard with batches of 8 from one file at a time. Here the rows
still to do of all report files form one pool, sorted by prompt tokens and cut into batches by a token budget (rows x
(longest prompt + max_new_tokens) <= --token-budget, at most --max-batch rows), dealt round-robin to --workers-per-gpu
processes on each GPU. Greedy decoding makes the batch size a matter of float16 rounding only, and sorting the whole pool
pads less than score_green's batches do. A worker loads the model once and appends its rows (score_green's row plus "file")
to its own file in the work dir, one flush per batch; a batch that runs out of memory is split in two, and a worker that
dies leaves its rows to the next round. `fill` then writes every row into score_green's 32-shard files (shard = the row's
position in its report mod 32, score_green's partition), so `score_green --merge --num-shards 32` reads old and new rows
alike; `run` ends with that merge (<out-dir>/<stem>.green.json).

    python scripts/eval/green_max.py run --reports <predictions jsonl>... --gpus 0 1 2 3 4 5 6 7
    python scripts/eval/green_max.py status      # rows written in the last round
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from finetune.vlm.score_green import DEFAULT_MODEL, DEFAULT_REVISION  # noqa: E402

NUM_SHARDS = 32                                     # score_green's partition of every file scored so far


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S KST", time.gmtime(time.time() + 9 * 3600))


def complete_lines(path: Path) -> list[str]:
    """A killed writer can leave half a line: complete lines only."""
    if not path.is_file():
        return []
    return [ln for ln in path.read_text().splitlines(keepends=True) if ln.endswith("\n")]


def worker_rows(work: Path) -> dict[str, dict[str, dict]]:
    """file stem -> uid -> row, over the workers of every round."""
    got: dict[str, dict[str, dict]] = {}
    for p in sorted(work.glob("r*_w*.jsonl")):
        for ln in complete_lines(p):
            row = json.loads(ln)
            got.setdefault(row["file"], {})[row["uid"]] = row
    return got


def shard_file(out_dir: Path, stem: str, k: int) -> Path:
    return out_dir / f"{stem}_s{k}of{NUM_SHARDS}.jsonl"


def plan(args, rnd: int) -> tuple[int, Path]:
    from transformers import AutoTokenizer
    from finetune.vlm.score_green import CHAT_TEMPLATE, MAX_LENGTH, load_pairs, make_prompt
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, add_eos_token=True, use_fast=True,
                                        trust_remote_code=True, padding_side="left")
    tok.chat_template = CHAT_TEMPLATE
    out_dir, work = Path(args.out_dir), Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    have = worker_rows(work)
    items = []
    for fi, rep in enumerate(args.reports):
        stem, pairs = Path(rep).stem, load_pairs(rep)
        if len({p["uid"] for p in pairs}) != len(pairs):
            raise SystemExit(f"[fatal] {rep}: duplicate uids")
        done = set(have.get(stem, {}))
        for k in range(NUM_SHARDS):
            done |= {json.loads(ln)["uid"] for ln in complete_lines(shard_file(out_dir, stem, k))}
        todo = [p for p in pairs if p["uid"] not in done]
        texts = [tok.apply_chat_template([{"from": "human", "value": make_prompt(p["ref"], p["hyp"])},
                                          {"from": "gpt", "value": ""}], tokenize=False, add_generation_prompt=True)
                 for p in todo]
        lens = [min(len(ids), MAX_LENGTH) for ids in tok(texts)["input_ids"]] if texts else []
        items += [(n, fi, p["uid"]) for n, p in zip(lens, todo)]
        print(f"[plan] {stem}: {len(pairs)} rows, {len(todo)} to do", flush=True)
    items.sort()
    batches, cur = [], []
    for n, fi, uid in items:                        # ascending: n is the longest prompt of the batch so far
        if cur and (len(cur) >= args.max_batch or (len(cur) + 1) * (n + args.max_new_tokens) > args.token_budget):
            batches.append(cur)
            cur = []
        cur.append([fi, uid])
    if cur:
        batches.append(cur)
    nw = len(args.gpus) * args.workers_per_gpu
    workers = [batches[w::nw][::-1] for w in range(nw)]   # longest first, so an out-of-memory split shows early
    path = work / f"plan_r{rnd}.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"round": rnd, "time": now(), "reports": list(args.reports), "gpus": args.gpus,
                               "workers_per_gpu": args.workers_per_gpu, "token_budget": args.token_budget,
                               "max_batch": args.max_batch, "max_new_tokens": args.max_new_tokens, "workers": workers}))
    tmp.replace(path)
    sizes = [len(b) for b in batches]
    print(f"[plan] {now()} round {rnd}: {len(items)} rows in {len(batches)} batches of {min(sizes, default=0)}-"
          f"{max(sizes, default=0)} rows, {nw} workers -> {path}", flush=True)
    return len(items), path


def run_batch(scorer, batch: list, max_new: int) -> list:
    """[(key, pair)] -> [((key, pair), completion)]; out of memory -> two halves."""
    import torch
    from finetune.vlm.score_green import make_prompt
    try:
        return list(zip(batch, scorer.generate([make_prompt(p["ref"], p["hyp"]) for _, p in batch], max_new)))
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    torch.cuda.empty_cache()                        # outside the except block, so the failed attempt's tensors are gone
    h = len(batch) // 2
    print(f"[oom] {now()} batch of {len(batch)} -> {h} + {len(batch) - h}", flush=True)
    return run_batch(scorer, batch[:h], max_new) + run_batch(scorer, batch[h:], max_new)


def worker(args) -> int:
    import torch
    from finetune.vlm.score_green import Scorer, counts, load_pairs
    P = json.loads(Path(args.plan).read_text())
    reports, mine, max_new = P["reports"], P["workers"][args.wid], P["max_new_tokens"]
    stems = [Path(r).stem for r in reports]
    out = Path(args.plan).parent / f"r{P['round']}_w{args.wid}.jsonl"
    done = set()
    if out.is_file():                               # a restart keeps complete lines only, as score_green
        lines = out.read_text().splitlines(keepends=True)
        keep = [ln for ln in lines if ln.endswith("\n")]
        if len(keep) != len(lines):
            out.write_text("".join(keep))
        done = {(r["file"], r["uid"]) for r in map(json.loads, keep)}
    pairs = {}
    for fi in sorted({fi for b in mine for fi, _ in b}):
        pairs.update({(fi, p["uid"]): p for p in load_pairs(reports[fi])})
    todo = [b for b in ([(fi, uid) for fi, uid in b if (stems[fi], uid) not in done] for b in mine) if b]
    n_rows = sum(map(len, todo))
    print(f"[w{args.wid}] {now()} {len(todo)} batches, {n_rows} rows, GPU {os.environ.get('CUDA_VISIBLE_DEVICES')}",
          flush=True)
    if not todo:
        return 0
    scorer = Scorer(args.model, args.revision, "cuda:0")
    t0, n = time.time(), 0
    with open(out, "a") as f:
        for i, b in enumerate(todo):
            for ((fi, _), p), g in run_batch(scorer, [(k, pairs[k]) for k in b], max_new):
                off = counts(g["response_official"])
                f.write(json.dumps({"file": stems[fi], "uid": p["uid"], "volume": p["volume"], "study_uid": p["study_uid"],
                                    **counts(g["response"]), "cut": bool(g["cut"]), "response": g["response"],
                                    **{f"{k}_official": v for k, v in off.items()},
                                    "cut_official": bool(g["cut_official"])}) + "\n")
            f.flush()
            torch.cuda.empty_cache()                # hand the batch's cache back: other workers share this GPU
            n += len(b)
            if i % 5 == 0 or i == len(todo) - 1:
                rate = n / (time.time() - t0)
                print(f"[w{args.wid}] {now()} {n}/{n_rows} rows, {rate:.2f} rows/s, eta {(n_rows - n) / rate / 60:.1f} min,"
                      f" peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    print(f"[w{args.wid}] {now()} done {n} rows", flush=True)
    return 0


def fill(args) -> None:
    from finetune.vlm.score_green import load_pairs
    out_dir, new_all = Path(args.out_dir), worker_rows(Path(args.work_dir))
    for rep in args.reports:
        stem = Path(rep).stem
        pos = {p["uid"]: i for i, p in enumerate(load_pairs(rep))}
        by_shard: dict[int, list[dict]] = {}
        for uid, row in new_all.get(stem, {}).items():
            if uid in pos:
                by_shard.setdefault(pos[uid] % NUM_SHARDS, []).append(row)
            else:
                print(f"[fill] {stem}: uid {uid} is not in the report, left out", flush=True)
        added = 0
        for k in range(NUM_SHARDS):
            path = shard_file(out_dir, stem, k)
            lines = path.read_text().splitlines(keepends=True) if path.is_file() else []
            keep = [ln for ln in lines if ln.endswith("\n")]
            have = {json.loads(ln)["uid"] for ln in keep}
            add = sorted((r for r in by_shard.get(k, []) if r["uid"] not in have), key=lambda r: pos[r["uid"]])
            if path.is_file() and not add and len(keep) == len(lines):
                continue
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text("".join(keep) + "".join(json.dumps({a: v for a, v in r.items() if a != "file"}) + "\n"
                                                   for r in add))
            tmp.replace(path)
            added += len(add)
        print(f"[fill] {stem}: {added} rows into its {NUM_SHARDS} shard files", flush=True)


def merge_all(args) -> int:
    from finetune.vlm.score_green import merge
    ns = argparse.Namespace(out_dir=args.out_dir, num_shards=NUM_SHARDS, model=args.model, revision=args.revision,
                            max_new_tokens=args.max_new_tokens)
    bad = 0
    for rep in args.reports:
        try:
            merge(ns, rep)
        except SystemExit as e:                     # an incomplete file: say so, merge the others
            print(e, flush=True)
            bad += 1
    return bad


def run(args) -> int:
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    first = 1 + max([int(p.stem.split("_r")[1]) for p in work.glob("plan_r*.json")] or [0])
    for rnd in range(first, first + args.rounds):
        n, plan_path = plan(args, rnd)
        if n == 0:
            break
        procs = []
        for wid in range(len(args.gpus) * args.workers_per_gpu):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpus[wid % len(args.gpus)]))
            with open(work / f"r{rnd}_w{wid}.log", "a") as lf:
                procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "worker", "--plan", str(plan_path),
                                               "--wid", str(wid), "--model", args.model, "--revision", args.revision],
                                              env=env, stdout=lf, stderr=subprocess.STDOUT))
            time.sleep(args.stagger)
        rcs = [p.wait() for p in procs]
        print(f"[run] {now()} round {rnd} ended, {sum(rc != 0 for rc in rcs)} of {len(rcs)} workers failed", flush=True)
    fill(args)
    bad = merge_all(args)
    print(f"[run] {now()} merged, {bad} of {len(args.reports)} files incomplete", flush=True)
    return 1 if bad else 0


def status(args) -> int:
    work = Path(args.work_dir)
    plans = sorted(work.glob("plan_r*.json"), key=lambda p: int(p.stem.split("_r")[1]))
    if not plans:
        print("no plan yet")
        return 0
    P = json.loads(plans[-1].read_text())
    want = sum(len(b) for w in P["workers"] for b in w)
    got = sum(len(complete_lines(work / f"r{P['round']}_w{w}.jsonl")) for w in range(len(P["workers"])))
    print(f"round {P['round']} (planned {P['time']}): {got} / {want} rows written")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "plan", "worker", "fill", "merge", "status"))
    ap.add_argument("--reports", nargs="+", default=[], help="predictions jsonl, as score_green --reports")
    ap.add_argument("--out-dir", default=str(ROOT / "finetune/results_report/green"))
    ap.add_argument("--work-dir", default="", help="default: <out-dir>/max_work")
    ap.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    ap.add_argument("--workers-per-gpu", type=int, default=3)
    ap.add_argument("--token-budget", type=int, default=57344, help="rows x (longest prompt + max_new_tokens) per batch")
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--stagger", type=float, default=5.0, help="seconds between worker starts")
    ap.add_argument("--plan", default="")
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    args = ap.parse_args()
    args.work_dir = args.work_dir or str(Path(args.out_dir) / "max_work")
    if args.cmd == "plan":
        work = Path(args.work_dir)
        return 0 if plan(args, 1 + max([int(p.stem.split("_r")[1]) for p in work.glob("plan_r*.json")] or [0]))[0] >= 0 else 1
    return {"run": run, "worker": worker, "fill": lambda a: fill(a) or 0, "merge": merge_all, "status": status}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
