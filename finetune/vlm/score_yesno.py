"""Score per-abnormality Yes/No predictions — NV-Reason-CT Table 3's interface.

The paper's 0.6140 CT-RATE macro-F1 comes from asking each of the 18 abnormalities separately with
a uniform template and reading the answer. That is a DIFFERENT measurement from both our RadBERT
extraction over a generated report and the direct `<answer>` list parse, and the paper reports all
three for itself (0.6140 binary QA / 0.5923 extracted / 0.6010 direct), so they are not
interchangeable. This scorer covers the first.

Expects the jsonl an eval run writes over finetune/vlm/data/ctrate_yesno_test.jsonl: one row per
(volume, finding) carrying `finding`, `label` and the model's `pred`.

    python -m finetune.vlm.score_yesno --reports <preds>.jsonl

All 18 findings are averaged.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from finetune.vlm.build_manifests import CTRATE_LABELS  # noqa: E402
from cube.data.ctrate_splits import add_version_arg, filter_v2  # noqa: E402

#: Anchored at the start: the target form is "Yes. X is present." / "No. X is not present.", and a
#: bare "no" inside a longer sentence must not flip a yes. Anything unrecognised is counted, not
#: guessed at -- a model that has not learned the format should show up as unparsed, not as "No".
_YES = re.compile(r"^\s*(yes|y)\b", re.I)
_NO = re.compile(r"^\s*(no|n)\b", re.I)


def parse_answer(text: str) -> int | None:
    if _YES.match(text or ""):
        return 1
    if _NO.match(text or ""):
        return 0
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="+", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--unparsed-as", choices=("skip", "negative"), default="negative",
                    help="how to treat an answer that is neither yes nor no. 'negative' matches a "
                         "strict reading (a non-answer asserted nothing); 'skip' drops the cell and "
                         "reports how many, which flatters a model that often fails to answer")
    add_version_arg(ap)
    args = ap.parse_args()

    raw = []
    for pat in args.reports:
        for f in sorted(glob.glob(pat)):
            raw.extend(json.loads(line) for line in open(f))
    if not raw:
        raise SystemExit(f"[fatal] no rows matched {args.reports}")

    # Older prediction files (written before eval_report carried these fields through) can still
    # be scored: the finding is in the prompt and the label is the first word of the gold answer,
    # both written by build_manifests' own templates. This runs BEFORE de-duplication — keyed on
    # (volume, finding), a row with no finding yet would collapse a volume's 18 questions into one.
    canon = {l.lower(): l for l in CTRATE_LABELS}
    derived = 0
    for r in raw:
        if "finding" not in r:
            m = re.search(r"Is there (.+?) in this chest CT\?", r.get("prompt", ""))
            if m and m.group(1).lower() in canon:
                r["finding"] = canon[m.group(1).lower()]
                derived += 1
        if "label" not in r and r.get("gold"):
            g = parse_answer(r["gold"])
            if g is not None:
                r["label"] = g
    if derived:
        print(f"  finding / label recovered from prompt / gold: {derived} rows")

    rows, seen = [], set()
    for r in raw:
        k = (r["volume"], r.get("finding"))
        if k in seen:
            continue
        seen.add(k); rows.append(r)
    missing = [r for r in rows if "finding" not in r or "label" not in r]
    if missing:
        raise SystemExit(f"[fatal] {len(missing)} rows have no recoverable finding/label — not "
                         f"ctrate_yesno_*_test predictions?")
    rows = filter_v2(rows, key=lambda r: r["volume"], version=args.ctrate_version)

    labels = list(CTRATE_LABELS)
    n_unparsed = 0
    per = {}
    tp_a = fp_a = fn_a = 0
    for lab in labels:
        sub = [r for r in rows if r["finding"] == lab]
        tp = fp = fn = tn = 0
        for r in sub:
            p = parse_answer(r.get("pred", ""))
            if p is None:
                n_unparsed += 1
                if args.unparsed_as == "skip":
                    continue
                p = 0
            g = int(r["label"])
            if g and p: tp += 1
            elif p:     fp += 1
            elif g:     fn += 1
            else:       tn += 1
        n = tp + fp + fn + tn
        prec = tp / (tp + fp) if tp + fp else 0.0
        recl = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        per[lab] = {"precision": prec, "recall": recl,
                    "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
                    "balanced_accuracy": (recl + spec) / 2,
                    "accuracy": (tp + tn) / n if n else 0.0,
                    "support": tp + fn, "n": n}
        tp_a += tp; fp_a += fp; fn_a += fn
    scored = [l for l in labels if per[l]["support"] > 0]
    mp = tp_a / (tp_a + fp_a) if tp_a + fp_a else 0.0
    mr = tp_a / (tp_a + fn_a) if tp_a + fn_a else 0.0

    def macro(key):
        return sum(per[l][key] for l in scored) / len(scored) if scored else 0.0

    out = {"n_rows": len(rows), "n_volumes": len({r["volume"] for r in rows}),
           "n_unparsed": n_unparsed, "unparsed_as": args.unparsed_as,
           "ctrate_version": args.ctrate_version,
           "excluded_labels": [],               # always [] (18 labels); kept: one result schema
           "n_labels_scored": len(scored), "n_labels_averaged": len(labels),
           "macro_f1": macro("f1"), "micro_f1": (2 * mp * mr / (mp + mr)) if mp + mr else 0.0,
           "macro_balanced_accuracy": macro("balanced_accuracy"),
           "macro_accuracy": macro("accuracy"), "per_label": per}

    print(f"\n  n={out['n_rows']:,} cells / {out['n_volumes']:,} volumes  "
          f"labels {len(scored)} / {len(labels)}")
    if n_unparsed:
        print(f"  answers not read as yes / no: {n_unparsed:,} ({n_unparsed/len(rows)*100:.1f}%) "
              f"-> {args.unparsed_as}")
    print(f"  macro F1 {out['macro_f1']:.4f}  micro F1 {out['micro_f1']:.4f}  "
          f"macro BA {out['macro_balanced_accuracy']:.4f}  "
          f"macro Acc {out['macro_accuracy']:.4f}\n")
    print(f"  {'finding':36} {'P':>6} {'R':>6} {'F1':>6} {'support':>8}")
    for lab in sorted(scored, key=lambda l: -per[l]["support"]):
        m = per[lab]
        print(f"  {lab:36} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} {m['support']:8d}")

    if args.out_json:
        out["reports"] = args.reports
        Path(args.out_json).write_text(json.dumps(out, indent=2))
        print(f"\n  -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
