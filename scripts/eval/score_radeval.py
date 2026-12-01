"""RadEval report metrics (github.com/jbdel/RadEval, PyPI RadEval 2.2.1) for Merlin test findings and INSPECT test impressions (user 11/08 ~04:3x KST:
"BLEU, ROUGE-L, BERTScore, RadGraph-F1, and GREEN using the RadEval framework"). RadEval 2.2.1 needs python >= 3.11 and transformers >= 5 with its own
torch, so this runs in its own venv, /home/jovyan/data-1/.venvs/radeval, never in the woo env.

Both texts go in with the <answer> block removed (the rule of every report metric here, finetune/vlm/report_metrics.py strip_answer_block); an empty
prediction stays empty. The metric settings are RadEval's own adapters, unchanged: BLEU = coco-caption BLEU-4 over the whole corpus ('closest'),
ROUGE-L = rouge_score F with stemming averaged over rows, BERTScore = distilbert-base-uncased layer 5 F1 rescaled with the baseline, RadGraph =
F1RadGraph radgraph-xl (simple / partial / complete reward). GREEN is not run here but by finetune/vlm/score_green.py: the same model
(GREEN-radllama2-7b), prompt (make_prompt, 300 words each) and official max_length 2048 as RadEval's GREEN class, which records only that budget;
ours keeps the 1,280-new-token budget beside it from the same greedy pass (on Merlin the official budget cuts many analyses before the matched-findings
count, which then scores 0: checked 11/08 on two rows).

BERTScore and RadGraph are per row, so they run sharded by row: each shard writes <out>/parts/<ds>_<tag>_<metric>_s<i>of<n>.jsonl (uid -> row score)
and skips a part that is already complete. --merge averages the rows of each metric that has parts (one with rows missing is left out, with its count
of missing rows), adds BLEU and ROUGE over all rows (CPU) and writes <out>/<ds>_<tag>.radeval.json.
    CUDA_VISIBLE_DEVICES=0 .venvs/radeval/bin/python scripts/eval/score_radeval.py --ds merlin_report_test --tags a b --metrics bertscore radgraph --shard 0 --num-shards 8
    .venvs/radeval/bin/python scripts/eval/score_radeval.py --ds merlin_report_test --tags a b --merge --num-shards 8

RadGraph-F1 with the <answer> block (metric radgraph_ans, user ~15:4x KST 11/09: "RadGraph-F1을 answer 블럭도 포함시켜서 새컬럼 하나 넣어줘"): both
texts keep the block's labels as text and lose only its two tags (with the tags in, RadGraph-XL leaves most findings inside the block unlabelled: 4
MR-RATE references checked 11/09). RadGraph reads one report at a time, so each distinct text is annotated once: a shard takes the distinct texts of
--tags whose hash falls on it and appends their graphs to <out>/parts/<ds>_radgraph_ans_ann_s<i>of<n>.jsonl (a rerun skips the texts there);
--merge scores every row with RadGraph's own compute_reward (a row with an empty side scores 0, as in F1RadGraph) into
radgraph_ans_{simple,partial,complete}. A tag with no block in either text takes its radgraph values (the same inputs).
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 .venvs/radeval/bin/python scripts/eval/score_radeval.py --ds mrrate_study_report_list_val --tags a b --metrics radgraph_ans --shard 0 --num-shards 12
"""
import argparse
import functools
import gc
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import re
import sys
import time
from pathlib import Path


class _CaseAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """RadEval 2.2.1's vendored RadGraph (allennlp, dygie) imports itself as 'RadEval.*' in 741 places while the installed package is 'radeval': serve
    'RadEval.x' as the very module object 'radeval.x', so the package files stay untouched and nothing is imported twice."""

    def find_spec(self, name, path=None, target=None):
        if name == "RadEval" or name.startswith("RadEval."):
            return importlib.util.spec_from_loader(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return importlib.import_module("radeval" + spec.name[len("RadEval"):])

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _CaseAlias())

REPO = Path(__file__).resolve().parents[2]
PRED = REPO / "finetune/results_report/predictions"
OUT = REPO / "finetune/results_report/radeval"
ROW_METRICS = ("bertscore", "radgraph")
TEXT_METRICS = ("radgraph_ans",)                                         # one graph per distinct text, rows scored at --merge
_ANSWER_BLOCK = re.compile(r"\s*<answer>.*?</answer>\s*", re.S)        # as finetune/vlm/report_metrics.py
_ANSWER_TAG = re.compile(r"\s*</?answer>\s*")


def strip_answer_block(text):
    return _ANSWER_BLOCK.sub(" ", text or "").strip()


def keep_answer_block(text):
    """radgraph_ans: the <answer> block's labels stay as text, only its two tags go."""
    return _ANSWER_TAG.sub(" ", text or "").strip()


def load(ds, tag, keep_answer=False):
    f = keep_answer_block if keep_answer else strip_answer_block
    rows = [json.loads(line) for line in open(PRED / f"{ds}_{tag}.jsonl")]
    return [(r["uid"], f(r["gold"]), f(r.get("pred", ""))) for r in rows]


def scorer(metric):
    if metric == "bertscore":
        from radeval.metrics.bertscore.adapter import BertScoreMetric
        return BertScoreMetric()
    from radeval.metrics._radgraph_adapter import RadGraphMetric
    return RadGraphMetric()


def num(x):
    """A row score as a float; None for no score (None or NaN), which the merge leaves out and counts."""
    return None if x is None or x != x else float(x)


def part(ds, tag, metric, s, n):
    return OUT / "parts" / f"{ds}_{tag}_{metric}_s{s}of{n}.jsonl"


def ann_part(ds, s, n):
    return OUT / "parts" / f"{ds}_radgraph_ans_ann_s{s}of{n}.jsonl"


def text_key(text):
    return hashlib.sha1(text.encode()).hexdigest()


def read_graphs(paths):
    """Text hash -> RadGraph annotation (None: RadGraph could not read that report) from annotation parts; a line cut by a kill is skipped."""
    out = {}
    for p in paths:
        for line in open(p):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            out[d["key"]] = d["ann"]
    return out


@functools.lru_cache(maxsize=None)
def graphs_of(ds):
    return read_graphs(sorted((OUT / "parts").glob(f"{ds}_radgraph_ans_ann_s*of*.jsonl")))


def run_text_shard(args):
    """radgraph_ans: the RadGraph-XL graph of each distinct text of --tags whose hash falls on this shard (a row with an empty side needs none),
    appended line by line."""
    todo = {}
    for tag in args.tags:
        for _, ref, hyp in load(args.ds, tag, keep_answer=True):
            if ref and hyp:
                todo.update((k, t) for k, t in ((text_key(ref), ref), (text_key(hyp), hyp)) if int(k, 16) % args.num_shards == args.shard)
    out = ann_part(args.ds, args.shard, args.num_shards)
    done = read_graphs([out]) if out.is_file() else {}
    todo = sorted((k, t) for k, t in todo.items() if k not in done)
    print(f"[radgraph_ans s{args.shard}/{args.num_shards}] {args.ds}: {len(todo)} texts to annotate, {len(done)} there", flush=True)
    if not todo:
        return
    from radeval.metrics.radgraph import RadGraph
    rg = RadGraph(model_type="radgraph-xl")
    out.parent.mkdir(parents=True, exist_ok=True)
    cut = out.is_file() and out.stat().st_size and not out.read_bytes().endswith(b"\n")
    t0 = time.time()
    with open(out, "a") as f:
        if cut:
            f.write("\n")
        for i, (k, t) in enumerate(todo, 1):
            f.write(json.dumps({"key": k, "ann": rg([t]).get("0")}) + "\n")
            f.flush()
            if i % 250 == 0 or i == len(todo):
                print(f"[radgraph_ans s{args.shard}/{args.num_shards}] {args.ds}: {i} / {len(todo)} texts, {time.time() - t0:.0f} s", flush=True)


def merge_text_metric(ds, tag, res):
    """radgraph_ans of one tag into res; 1 = rows without a graph (the metric is left out, with their count)."""
    rows, plain = load(ds, tag, keep_answer=True), load(ds, tag)
    if rows == plain:                                                   # no <answer> block in either text: radgraph's own inputs
        for k in ("simple", "partial", "complete"):
            if f"radgraph_{k}" in res:
                res[f"radgraph_ans_{k}"], res[f"radgraph_ans_{k}_n"] = res[f"radgraph_{k}"], res[f"radgraph_{k}_n"]
        return 0
    graphs = graphs_of(ds)
    if not graphs:
        return 0
    from radeval.metrics.radgraph._vendor.rewards import compute_reward
    vals, missing = [], 0
    for _, ref, hyp in rows:
        if not (ref and hyp):
            vals.append((0., 0., 0.))
            continue
        h, r = graphs.get(text_key(hyp)), graphs.get(text_key(ref))
        if h is None or r is None:
            missing += 1
        else:
            vals.append(compute_reward(h, r, "all"))
    if missing:
        res["radgraph_ans_missing_rows"] = missing
        return 1
    for i, k in enumerate(("simple", "partial", "complete")):
        res[f"radgraph_ans_{k}"], res[f"radgraph_ans_{k}_n"] = sum(float(v[i]) for v in vals) / len(vals), len(vals)
    return 0


def run_shard(args):
    import torch
    for metric in args.metrics:
        if metric in TEXT_METRICS:
            run_text_shard(args)
            continue
        m = None
        for tag in args.tags:
            rows = load(args.ds, tag)[args.shard::args.num_shards]
            out = part(args.ds, tag, metric, args.shard, args.num_shards)
            if out.is_file() and sum(1 for _ in open(out)) == len(rows):
                continue
            m = m or scorer(metric)
            t0 = time.time()
            res = m.compute([r[1] for r in rows], [r[2] for r in rows], per_sample=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".tmp")
            with open(tmp, "w") as f:
                for i, (uid, _, _) in enumerate(rows):
                    f.write(json.dumps({"uid": uid, **{k: num(v[i]) for k, v in res.items()}}) + "\n")
            tmp.replace(out)
            print(f"[{metric} s{args.shard}/{args.num_shards}] {args.ds} {tag}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()


def merge(args):
    from importlib.metadata import version
    from radeval.metrics.bleu.adapter import BleuMetric
    from radeval.metrics.rouge.adapter import RougeMetric
    bad = 0
    for tag in args.tags:
        rows = load(args.ds, tag)
        refs, hyps = [r[1] for r in rows], [r[2] for r in rows]
        res = {"ds": args.ds, "tag": tag, "n": len(rows), "n_empty_pred": sum(not h for h in hyps), "radeval": version("RadEval")}
        res.update(BleuMetric().compute(refs, hyps, detailed=True))
        rouge = RougeMetric().compute(refs, hyps, per_sample=True)
        res.update({k: sum(v) / len(v) for k, v in rouge.items()})
        for metric in ROW_METRICS:
            got = {}
            for s in range(args.num_shards):
                p = part(args.ds, tag, metric, s, args.num_shards)
                if p.is_file():
                    for line in open(p):
                        r = json.loads(line)
                        got[r["uid"]] = r
            if not got:
                continue
            if len(got) < len(rows):
                res[f"{metric}_missing_rows"] = len(rows) - len(got)
                bad += 1
                continue
            for k in [k for k in got[rows[0][0]] if k != "uid"]:
                vals = [got[u][k] for u, _, _ in rows if got[u][k] is not None]
                res[k] = sum(vals) / len(vals)
                res[f"{k}_n"] = len(vals)
        bad += merge_text_metric(args.ds, tag, res)
        out = OUT / f"{args.ds}_{tag}.radeval.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(out)
        print(out, {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items() if k not in ("ds", "tag")}, flush=True)
    return 1 if bad else 0


BASE_SETS = ("merlin_report_test", "inspect_report_test", "amosmm_report_val", "mrrate_study_report_list_val",
             "ctrate_report_list_val")


def report_set(name: str) -> str:
    """A base report manifest, or one of its degraded 200-row sets (<base>_d200_<set>, build_degraded_report_eval.py)."""
    if not any(name == b or name.startswith(b + "_d200_") for b in BASE_SETS):
        raise argparse.ArgumentTypeError(f"{name}: not one of {BASE_SETS} or their _d200_ sets")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, type=report_set)   # AMOS-MM: user 11/08 ~14:1x KST; MR-RATE ~22:0x; CT-RATE 11/09 ~16:2x
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--metrics", nargs="+", default=list(ROW_METRICS), choices=ROW_METRICS + TEXT_METRICS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    globals()["OUT"] = Path(args.out)
    if args.merge:
        return merge(args)
    run_shard(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
