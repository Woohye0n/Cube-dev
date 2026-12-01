"""Score the `<answer> ... </answer>` finding list a report_list model emits — no extractor needed.

The RadBERT path (finetune.vlm.ctrate_labeler) infers labels from prose, so its output mixes what
the model said with what the extractor understood. When the model enumerates its own findings, the
set is stated outright and can be compared directly. NV-Reason-CT reports both for itself and they
land close (0.5923 extracted vs 0.6010 direct), so the two are not interchangeable but neither is
the odd one out.

Metrics match finetune/train_cls_full.py and experiments/nvct/score_nvct.py exactly -- per-label
2TP/(2TP+FP+FN) averaged over labels, the definition in NV-Reason-CT Eq. (1) -- so a number here is
comparable to our supervised classifier and to the paper without a conversion.

    python -m finetune.vlm.score_findings_list \
        --reports finetune/results_report/predictions/ctrate_report_val_<tag>.jsonl

Every label of the inventory is averaged (CT-RATE: all 18).
"""
from __future__ import annotations

import argparse
import csv
import difflib
import glob
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from finetune.vlm.build_manifests import (ANSWER_CLOSE, ANSWER_OPEN,  # noqa: E402
                                          CTRATE_LABELS, MRRATE_MIN_PREVALENCE,
                                          MRRATE_NO_FINDING, NO_FINDING, _mrrate_label_sets,
                                          _mrrate_split_of)
from cube.data.ctrate_splits import add_version_arg, filter_v2  # noqa: E402

CTRATE_GOLD_CSV = REPO / "datasets/CT-RATE/multi_abnormality_labels/valid_predicted_labels.csv"
_BLOCK = re.compile(re.escape(ANSWER_OPEN) + r"(.*?)" + re.escape(ANSWER_CLOSE), re.S)


class Dataset:
    """What differs between CT-RATE and MR-RATE: the inventory, the key, the negative token.

    Kept as one object so adding a third corpus is a constructor call rather than another branch
    through the scorer.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        if name == "ctrate":
            self.labels = tuple(CTRATE_LABELS)
            self.no_finding = NO_FINDING
            self.gold: dict[str, set[str]] = {}
            self.group_of: dict[str, str] | None = None
        elif name == "mrrate":
            sets, inventory = _mrrate_label_sets()
            if not sets:
                raise SystemExit("[fatal] MR-RATE label CSV not found")
            self.labels = tuple(inventory)
            self.no_finding = MRRATE_NO_FINDING
            self.gold = {k: set(v) for k, v in sets.items()}
            self.group_of = _mrrate_split_of()
        else:
            raise ValueError(name)
        self.canon = {l.lower(): l for l in self.labels}

    def key(self, record: dict) -> str:
        """The id the gold table is indexed by."""
        if self.name == "ctrate":
            # shared stem: the report_list manifests name .npy.zst, and a ".npy" replace on that
            # produced "x.nii.gz.zst", which matched no row of the gold CSV
            from cube.data.ctrate_splits import stem
            return stem(record["volume"]) + ".nii.gz"
        # MR-RATE: one report per study, so the gold key is the study, not the series file.
        uid = record.get("study_uid")
        return uid or Path(record["volume"]).parent.parent.name

    def load_gold(self, csv_path: str) -> None:
        if self.name != "ctrate":
            return
        rows = list(csv.DictReader(open(csv_path)))
        self.gold = {r["VolumeName"]: {c for c in self.labels
                                       if str(r.get(c, "0")).strip() == "1"} for r in rows}


def parse_block(text: str, canon: dict[str, str], no_finding: str,
                fuzzy: bool = True) -> tuple[set[str], str]:
    """The stated finding set, plus why it is what it is.

    Returns ("", set()) shaped as (labels, status) where status is one of: ok, empty (an explicit
    no-finding), missing (no block at all), malformed (tag count wrong). A missing block is NOT the
    same as an empty one -- the first is a formatting failure and the second is a negative
    prediction, and averaging them together would hide a model that simply never learned the format.
    """
    n_open, n_close = text.count(ANSWER_OPEN), text.count(ANSWER_CLOSE)
    if n_open == 0 and n_close == 0:
        return set(), "missing"
    if n_open != 1 or n_close != 1:
        return set(), "malformed"
    m = _BLOCK.search(text)
    if not m:
        return set(), "malformed"
    inner = m.group(1).strip()
    if not inner or inner.lower() == no_finding.lower():
        return set(), "empty"
    out = set()
    for part in (p.strip() for p in inner.split(",")):
        if not part:
            continue
        key = part.lower()
        if key in canon:
            out.add(canon[key])
        elif key == no_finding.lower():
            continue
        elif fuzzy:
            # A generated name can differ by an article or plural. Accept only a close match, so a
            # genuinely different finding is dropped rather than snapped onto the nearest label.
            near = difflib.get_close_matches(key, list(canon), n=1, cutoff=0.88)
            if near:
                out.add(canon[near[0]])
    return out, "ok"


def score(rows: list[dict], ds: Dataset, labels: list[str], by_study: bool = False) -> dict:
    """Per-label 2TP/(2TP+FP+FN), macro-averaged -- NV-Reason-CT Eq. (1), the same definition
    train_cls_full.py and score_nvct.py use, so numbers move between them without conversion.

    ``by_study`` unions the predictions of every volume belonging to one gold key before scoring.
    For MR-RATE that is the honest unit: a study's 7-odd sequences share one report, so scoring per
    volume lets a sequence-rich study count seven times. Union, not vote, because the sequences are
    different views of one exam and a finding visible on SWI alone is still present.
    """
    parsed, stats = [], {"ok": 0, "empty": 0, "missing": 0, "malformed": 0}
    for r in rows:
        s, status = parse_block(r["pred"], ds.canon, ds.no_finding)
        stats[status] += 1
        parsed.append((ds.key(r), s))

    if by_study:
        merged: dict[str, set[str]] = {}
        for k, s in parsed:
            merged.setdefault(k, set()).update(s)
        units = sorted(merged.items())
    else:
        units = [(k, s) for k, s in parsed]

    preds = [s for _, s in units]
    golds = [ds.gold.get(k, set()) for k, _ in units]
    n = len(units)

    per, tp_a, fp_a, fn_a = {}, 0, 0, 0
    for lab in labels:
        tp = sum(1 for p, g in zip(preds, golds) if lab in p and lab in g)
        fp = sum(1 for p, g in zip(preds, golds) if lab in p and lab not in g)
        fn = sum(1 for p, g in zip(preds, golds) if lab not in p and lab in g)
        tn = n - tp - fp - fn
        prec = tp / (tp + fp) if tp + fp else 0.0
        recl = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        per[lab] = {"precision": prec, "recall": recl,
                    "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
                    "balanced_accuracy": (recl + spec) / 2,
                    "accuracy": (tp + tn) / n, "support": tp + fn,
                    "prevalence": (tp + fn) / n}
        tp_a += tp; fp_a += fp; fn_a += fn
    mp = tp_a / (tp_a + fp_a) if tp_a + fp_a else 0.0
    mr = tp_a / (tp_a + fn_a) if tp_a + fn_a else 0.0

    # A label with no positives in the scored set has an UNDEFINED F1, not a zero one. Counting it
    # as 0 is what made a perfect synthetic prediction score macro-F1 0.838: 15 of MR-RATE's 37
    # labels had no positive in the sample. train_cls_full.py already skips them (`if npos == 0:
    # continue`), so this matches, and n_labels_scored reports how many survived.
    scored = [l for l in labels if per[l]["support"] > 0]

    def macro(key: str, subset: list[str]) -> float:
        sub = [l for l in subset if per[l]["support"] > 0]
        return sum(per[l][key] for l in sub) / len(sub) if sub else 0.0

    # A macro over 37 labels of which 18 sit under 1% prevalence says more about the rare tail than
    # about the model, so the common subset is reported beside it rather than instead of it.
    common = [l for l in scored if per[l]["prevalence"] >= MRRATE_MIN_PREVALENCE]
    return {"n_units": n, "n_rows": len(rows), "by_study": by_study, "format": stats,
            "mean_labels_pred": sum(len(p) for p in preds) / max(n, 1),
            "mean_labels_gold": sum(len(g) for g in golds) / max(n, 1),
            "macro_f1": macro("f1", labels),
            "macro_balanced_accuracy": macro("balanced_accuracy", labels),
            "macro_accuracy": macro("accuracy", labels),
            "micro_f1": (2 * mp * mr / (mp + mr)) if mp + mr else 0.0,
            "n_labels_averaged": len(labels), "n_labels_scored": len(scored),
            "n_labels_no_support": len(labels) - len(scored),
            "common_labels": common, "n_common_labels": len(common),
            "macro_f1_common": macro("f1", common),
            "macro_balanced_accuracy_common": macro("balanced_accuracy", common),
            "per_label": per}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="+", required=True, help="jsonl path(s) or glob(s)")
    ap.add_argument("--dataset", choices=("ctrate", "mrrate"), default="ctrate")
    ap.add_argument("--gold-csv", default=str(CTRATE_GOLD_CSV), help="ctrate only")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--by-study", action="store_true",
                    help="union a study's sequences before scoring. Default ON for mrrate, where "
                         "one report covers ~7 volumes; meaningless for ctrate")
    ap.add_argument("--per-volume", action="store_true",
                    help="mrrate: score each volume separately instead (inflates sequence-rich "
                         "studies; use only to compare against a volume-level number)")
    ap.add_argument("--split", default="", help="mrrate: restrict to one official split")
    add_version_arg(ap)
    args = ap.parse_args()
    ds = Dataset(args.dataset)
    by_study = (args.dataset == "mrrate") and not args.per_volume

    rows, seen = [], set()
    for pat in args.reports:
        for f in sorted(glob.glob(pat)):
            for line in open(f):
                r = json.loads(line)
                if r["volume"] in seen:
                    continue
                seen.add(r["volume"]); rows.append(r)
    if not rows:
        raise SystemExit(f"[fatal] no rows matched {args.reports}")
    if args.dataset == "ctrate":
        rows = filter_v2(rows, key=lambda r: r["volume"], version=args.ctrate_version)
        ds.load_gold(args.gold_csv)
    elif args.split:
        if ds.group_of is None:
            raise SystemExit("[fatal] --split needs splits.csv")
        before = len(rows)
        rows = [r for r in rows if ds.group_of.get(ds.key(r)) == args.split]
        print(f"  [mrrate] split={args.split}: {before} -> {len(rows)} rows")

    keep = [r for r in rows if ds.key(r) in ds.gold]
    if len(keep) != len(rows):
        print(f"  [warn] {len(rows) - len(keep)} rows have no gold entry — dropped")
    if not keep:
        raise SystemExit("[fatal] nothing matched the gold table")

    labels = list(ds.labels)
    s = score(keep, ds, labels, by_study=by_study)

    f = s["format"]
    unit = "study" if s["by_study"] else "volume"
    print(f"\n  {args.dataset}  n={s['n_units']} {unit}"
          + (f" (rows {s['n_rows']})" if s["by_study"] else "")
          + f"  labels scored {s['n_labels_scored']} / {s['n_labels_averaged']}"
          + (f" ({s['n_labels_no_support']} without positives left out)"
             if s["n_labels_no_support"] else ""))
    print(f"  format: ok {f['ok']}  no finding {f['empty']}  no block {f['missing']}  "
          f"malformed {f['malformed']}")
    if f["missing"] + f["malformed"] > 0.02 * s["n_rows"]:
        print(f"  ** warning: {f['missing'] + f['malformed']} answers do not parse -- the list format may not have "
              f"been learnt; they count as empty predictions and lower the recall.")
    print(f"  labels per answer {s['mean_labels_pred']:.2f} / gold {s['mean_labels_gold']:.2f}")
    print(f"  macro F1 {s['macro_f1']:.4f}  micro F1 {s['micro_f1']:.4f}  "
          f"macro BA {s['macro_balanced_accuracy']:.4f}  macro Acc {s['macro_accuracy']:.4f}")
    if s["n_common_labels"] < s["n_labels_averaged"]:
        print(f"  the {s['n_common_labels']} labels with prevalence >= {MRRATE_MIN_PREVALENCE:.0%}: "
              f"macro F1 {s['macro_f1_common']:.4f}  macro BA "
              f"{s['macro_balanced_accuracy_common']:.4f}")
    print()
    print(f"  {'finding':46} {'P':>6} {'R':>6} {'F1':>6} {'support':>8}")
    for lab in sorted(labels, key=lambda l: -s["per_label"][l]["support"]):
        m = s["per_label"][lab]
        print(f"  {lab:46} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} "
              f"{m['support']:8d}")

    if args.out_json:
        s["reports"] = args.reports
        s["dataset"] = args.dataset
        s["ctrate_version"] = args.ctrate_version
        s["split"] = args.split or None
        s["excluded_labels"] = []            # always []; kept: one result schema
        Path(args.out_json).write_text(json.dumps(s, indent=2))
        print(f"\n  -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
