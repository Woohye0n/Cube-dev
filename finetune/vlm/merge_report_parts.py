"""Merge per-shard report-eval parts into one result + one predictions file.

    python -m finetune.vlm.merge_report_parts --tag q35_sft_s11734
    python -m finetune.vlm.merge_report_parts --tag q35_sft_s11734 --datasets ctrate_report_list_val

finetune/cube_vl/eval.py --merge calls merge_one at the end of a run; this is the same code, callable on
its own, so a completed dataset never has to be regenerated just to get its number.

Shards are combined on sufficient statistics, not on scores: corpus BLEU is not the mean of
per-shard BLEUs (see report_metrics), so the n-gram counts are pooled and ROUGE is a weighted mean.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from finetune.vlm.report_metrics import bleu_from_stats, merge_bleu_stats

RES = Path("finetune/results_report")
PART, PREDS = RES / "parts", RES / "predictions"
DEFAULT_DS = ["ctrate_report_val", "mrrate_report_val", "merlin_report_test", "inspect_report_test"]


def infer_shards(ds: str, tag: str) -> int:
    """Highest shard index on disk + 1. Guessing low is the dangerous direction: the merge would
    succeed on a prefix of the shards and report a plausible-looking half-corpus number."""
    found = [int(m.group(1)) for p in PART.glob(f"{ds}_{tag}_s*.json")
             if (m := re.fullmatch(rf"{re.escape(ds)}_{re.escape(tag)}_s(\d+)\.json", p.name))]
    return max(found) + 1 if found else 0


def merge_one(ds: str, tag: str, nshards: int, extra: dict | None = None) -> dict | None:
    """-> the merged result, written with the concatenated predictions (each via tmp + os.replace), or None with
    nothing written: no parts, missing parts, a missing shard predictions file (else the new json would sit next to
    the OLD concatenated predictions) or no rows. extra: fields added to the merged json."""
    nshards = nshards or infer_shards(ds, tag)
    if not nshards:
        print(f"  {ds:<22} no parts — skipped"); return None
    parts = [PART / f"{ds}_{tag}_s{s}.json" for s in range(nshards)]
    have = [p for p in parts if p.is_file()]
    if len(have) != nshards:
        print(f"  {ds:<22} {len(have)}/{nshards} parts — skipped")
        return None
    # concatenated predictions: the clinical labeler and rescore_report both read this one file
    shard_preds = [PREDS / f"{ds}_{tag}_s{s}.jsonl" for s in range(nshards)]
    lack = [p.name for p in shard_preds if not p.is_file()]
    if lack:
        print(f"  {ds:<22} {len(lack)}/{nshards} shard predictions missing (e.g. {lack[0]}) — not merged")
        return None
    ds_ = [json.loads(p.read_text()) for p in parts]
    n = sum(d["n"] for d in ds_)
    if not n:
        print(f"  {ds:<22} 0 rows in {nshards} parts — not merged")
        return None
    bl = bleu_from_stats(merge_bleu_stats([d["bleu_stats"] for d in ds_]))
    # .get: a shard can hold no row of a small dataset (its part has rouge_sum {}); that crashed the merge with KeyError
    rg = {k: sum(d["rouge_sum"].get(k, 0.0) for d in ds_) / n for k in ("rouge1", "rouge2", "rougeL")}
    m = {**ds_[0], "n": n,
         "n_skipped": sum(d["n_skipped"] for d in ds_),
         "n_truncated": sum(d["n_truncated"] for d in ds_),
         "n_empty": sum(d["n_empty"] for d in ds_),
         "mean_pred_chars": round(sum(d["mean_pred_chars"] * d["n"] for d in ds_) / n, 1),
         "mean_gold_chars": round(sum(d["mean_gold_chars"] * d["n"] for d in ds_) / n, 1),
         "scores": {**bl, **rg}, "shard": None, "merged_from": [p.name for p in parts], **(extra or {})}
    for k in ("bleu_stats", "rouge_sum", "seconds"):
        m.pop(k, None)
    out_json, out_preds = RES / f"{ds}_{tag}.json", PREDS / f"{ds}_{tag}.jsonl"
    tmp_json, tmp_preds = out_json.with_name(out_json.name + ".tmp"), out_preds.with_name(out_preds.name + ".tmp")
    tmp_json.write_text(json.dumps(m, indent=2))
    with open(tmp_preds, "w") as out:
        for p in shard_preds:
            out.write(p.read_text())
    os.replace(tmp_preds, out_preds)
    os.replace(tmp_json, out_json)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. qf_sft_latest")
    ap.add_argument("--shards", type=int, default=0,
                help="0 = infer from the parts on disk (a 32-shard run merged with a "
                     "hardcoded 16 silently keeps only the first half)")
    ap.add_argument("--datasets", nargs="*", default=DEFAULT_DS)
    args = ap.parse_args()

    rows = [(ds, m) for ds in args.datasets if (m := merge_one(ds, args.tag, args.shards))]
    # a dataset with parts on disk that did not merge (parts / shard predictions missing, no rows) fails the run
    failed = [ds for ds in args.datasets if ds not in dict(rows) and infer_shards(ds, args.tag)]
    if not rows:
        raise SystemExit("[fatal] nothing merged")
    hdr = (f"{'dataset':<22}{'n':>7}{'B-1':>8}{'B-4':>8}{'R-1':>8}{'R-2':>8}{'R-L':>8}"
           f"{'len':>7}{'trunc':>8}{'empty':>7}")
    print("\n" + hdr); print("-" * len(hdr))
    for ds, m in rows:
        s = m["scores"]
        print(f"{ds:<22}{m['n']:>7,}{100*s['bleu1']:>7.2f}%{100*s['bleu4']:>7.2f}%"
              f"{100*s['rouge1']:>7.2f}%{100*s['rouge2']:>7.2f}%{100*s['rougeL']:>7.2f}%"
              f"{s['len_ratio']:>7.2f}{m['n_truncated']:>8,}{m['n_empty']:>7,}")
    print(f"\n-> finetune/results_report/*_{args.tag}.json")
    if failed:
        raise SystemExit(f"[fatal] not merged although their parts are on disk: {', '.join(failed)}")


if __name__ == "__main__":
    main()
