"""BLEU / ROUGE for generated radiology reports, with shard-mergeable sufficient statistics.

Self-contained on purpose: none of sacrebleu / rouge-score / nltk / evaluate is installed in the
`woo` env, and the nodes run offline, so importing one of them would make this script unrunnable
rather than merely less standard. The definitions below are the usual ones — swap in the libraries
later if exact parity with a published table is needed, and expect small shifts from tokenization
rather than from the formulas.

The point of ``bleu_stats`` / ``rouge_stats`` is that shards merge EXACTLY. Corpus BLEU is not an
average of per-shard BLEUs, so a 4-way split can only be recombined by carrying the clipped n-gram
match counts and the two corpus lengths; ROUGE is a per-sample mean, so it carries a sum and a
count. Averaging four shard-level BLEU scores would give a different, wrong number.
"""
from __future__ import annotations

import math
import re
from collections import Counter

MAX_N = 4
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def tokenize(text: str) -> list[str]:
    """Lowercase, drop punctuation, split on whitespace.

    Radiology reports are full of '.', ',', '-' and section colons that carry no content; leaving
    them in inflates n-gram overlap for any model that learns the sentence rhythm without learning
    the findings.
    """
    return _WS.sub(" ", _PUNCT.sub(" ", text.lower())).strip().split()


def _ngrams(toks: list[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def bleu_stats(hyp: list[str], ref: list[str]) -> dict:
    """Clipped n-gram matches and lengths for ONE pair — the mergeable part of corpus BLEU."""
    st = {"hyp_len": len(hyp), "ref_len": len(ref),
          "match": [0] * MAX_N, "total": [0] * MAX_N}
    for n in range(1, MAX_N + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        st["total"][n - 1] = max(len(hyp) - n + 1, 0)
        st["match"][n - 1] = sum(min(c, r[g]) for g, c in h.items())
    return st


def merge_bleu_stats(stats: list[dict]) -> dict:
    out = {"hyp_len": 0, "ref_len": 0, "match": [0] * MAX_N, "total": [0] * MAX_N}
    for s in stats:
        out["hyp_len"] += s["hyp_len"]
        out["ref_len"] += s["ref_len"]
        for i in range(MAX_N):
            out["match"][i] += s["match"][i]
            out["total"][i] += s["total"][i]
    return out


def bleu_from_stats(st: dict) -> dict[str, float]:
    """BLEU-1..4 from merged stats. Brevity penalty on corpus lengths, as in the standard metric."""
    bp = 1.0 if st["hyp_len"] > st["ref_len"] else (
        math.exp(1 - st["ref_len"] / st["hyp_len"]) if st["hyp_len"] > 0 else 0.0)
    out, logs = {}, []
    for n in range(MAX_N):
        p = st["match"][n] / st["total"][n] if st["total"][n] else 0.0
        # a zero at any order zeroes every higher-order BLEU; keep it, that is the definition,
        # and it is informative here (a model emitting 5 words scores 0 on BLEU-4 for a reason)
        logs.append(math.log(p) if p > 0 else float("-inf"))
        out[f"bleu{n + 1}"] = bp * math.exp(sum(logs) / (n + 1)) if all(
            x != float("-inf") for x in logs) else 0.0
    out["brevity_penalty"] = bp
    out["len_ratio"] = st["hyp_len"] / st["ref_len"] if st["ref_len"] else 0.0
    return out


def _f1(match: int, hyp_n: int, ref_n: int) -> float:
    if not match:
        return 0.0
    p, r = match / hyp_n, match / ref_n
    return 2 * p * r / (p + r)


def _lcs(a: list[str], b: list[str]) -> int:
    """LCS length, O(len(a)*len(b)) time but only O(min) memory — reports run to ~400 tokens, so
    the full table would be ~160k ints per pair and this is called once per sample."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_stats(hyp: list[str], ref: list[str]) -> dict[str, float]:
    """Per-sample ROUGE-1/2/L F1. Merged across shards by summing and dividing by n."""
    out = {}
    for n in (1, 2):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        match = sum(min(c, r[g]) for g, c in h.items())
        out[f"rouge{n}"] = _f1(match, max(sum(h.values()), 1), max(sum(r.values()), 1))
    out["rougeL"] = _f1(_lcs(hyp, ref), max(len(hyp), 1), max(len(ref), 1))
    return out


def score_pair(hyp_text: str, ref_text: str) -> tuple[dict, dict]:
    """-> (bleu sufficient stats, per-sample rouge F1s) for one generated/reference report."""
    h, r = tokenize(hyp_text), tokenize(ref_text)
    return bleu_stats(h, r), rouge_stats(h, r)


_ANSWER_BLOCK = re.compile(r"\s*<answer>.*?</answer>\s*", re.S)


def strip_answer_block(text: str) -> str:
    """Remove the trailing "<answer> ... </answer>" findings list a report_list model emits.

    Every REPORT metric (BLEU/ROUGE here, RadBERT clinical F1 in ctrate_labeler) scores the report
    text with the list removed, on both prediction and reference. NV-Reason-CT excludes its
    auxiliary label list from report scoring for the same reason: the list is scored on its own by
    finetune/vlm/score_findings_list.py, and leaving it in would let exact finding-name strings
    inflate n-gram overlap and hand RadBERT the answer, so a list-trained model's numbers would not
    be comparable with any earlier run's. A no-op on text without a block.
    """
    return _ANSWER_BLOCK.sub(" ", text or "").strip()
