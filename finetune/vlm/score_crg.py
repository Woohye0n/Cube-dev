"""CRG score of generated reports (Hamamci et al., MIDL 2025 short paper, arXiv 2505.17167).

    python -m finetune.vlm.score_crg --reports finetune/results_report/predictions/ctrate_report_list_val_<tag>.jsonl \
        --dataset ctrate --labels radbert --out-json finetune/results_report/crg_ctrate_radbert_<tag>.json
    python -m finetune.vlm.score_crg --reports .../mrrate_study_report_list_val_<tag>.jsonl --dataset mrrate \
        --labels answer --out-json finetune/results_report/crg_mrrate_answer_<tag>.json

Counts are pooled over every (report, label) of the test set, so no report-level average and no macro over labels:
    T = TP + FP + FN + TN, A = TP + FN, w_TP = w_FN = (T - A) / (2 A), w_FP = 1,
    S_max = A w_TP, s = TP w_TP - FN w_FN - FP w_FP, CRG = S_max / (2 S_max - s).
An empty report and a report listing every label both score 1/3. crg_from_counts reproduces Table 2 of the paper from
its own counts (--selftest; CT2Rep 0.359, CT-CHAT 0.368, Merlin 0.352, and RadFM 0.336 against its printed 0.335).

--labels radbert = the paper's method: the CT-RATE labeler on the report text without the <answer> block (ctrate_labeler,
threshold 0.5), the 18 columns of valid_predicted_labels.csv as gold. --labels answer = the <answer> block by
score_findings_list's parser; the only route for MR-RATE, which has no labeler for prose (37 labels, by study). This
is CRG-1 of the paper (binary classes): its CRG-2 needs structured labels (type, laterality) that we do not have.

CT-RATE is scored on the v2 rows (3,002, as every CT-RATE metric here) and on all 3,039 rows (the paper's T = 54,702).
The micro F1 from the pooled counts is checked against the eval's scorer JSON when --check-json is given.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

PAPER_TABLE2 = {"RadFM": (550, 9985, 1766, 42401, 0.335), "CT2Rep": (1561, 8974, 1804, 42363, 0.359),
                "CT-CHAT": (2224, 8311, 3081, 41086, 0.368), "Merlin": (1504, 9031, 2694, 41473, 0.352)}


def crg_from_counts(tp: float, fn: float, fp: float, tn: float) -> float:
    a, t = tp + fn, tp + fn + fp + tn
    w = (t - a) / (2 * a)
    s_max = a * w
    return s_max / (2 * s_max - (tp * w - fn * w - fp))


def summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {"n_reports": len(y_true), "n_labels": y_true.shape[1], "T": tp + fn + fp + tn, "A": tp + fn, "TP": tp,
            "FN": fn, "FP": fp, "TN": tn, "crg": crg_from_counts(tp, fn, fp, tn),
            "micro_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn), "labels_per_report_pred": float(y_pred.sum(1).mean()),
            "labels_per_report_gold": float(y_true.sum(1).mean())}


def radbert_labels(texts: list[str], device: str, batch_size: int):
    import torch
    from transformers import AutoTokenizer

    from finetune.vlm.ctrate_labeler import BACKBONE, DEFAULT_CKPT, LABEL_COLS, RadBertClassifier, label_texts
    tok = AutoTokenizer.from_pretrained(BACKBONE, do_lower_case=True)
    model = RadBertClassifier(len(LABEL_COLS))
    state = torch.load(DEFAULT_CKPT, map_location="cpu")
    state = state.get("state_dict", state) if isinstance(state, dict) else state
    miss, unexp = model.load_state_dict(state, strict=False)
    unexp = [k for k in unexp if not k.endswith("embeddings.position_ids")]
    if miss or unexp:
        raise SystemExit(f"[fatal] labeler checkpoint mismatch: missing {list(miss)[:3]} unexpected {unexp[:3]}")
    model.to(device).eval()
    y, _ = label_texts(model, tok, texts, torch.device(device), batch_size, 0.5)
    return np.asarray(y, dtype=np.int8)


def ctrate_arrays(rows: list[dict], labels: str, device: str, batch_size: int):
    """-> y_true, y_pred [n, 18] in the labeler's column order, row keys."""
    import csv

    from finetune.vlm.ctrate_labeler import GOLD_CSV, LABEL_COLS, volume_key
    from finetune.vlm.report_metrics import strip_answer_block
    from finetune.vlm.score_findings_list import Dataset, parse_block
    gold = {r["VolumeName"]: r for r in csv.DictReader(open(GOLD_CSV))}
    keep = [r for r in rows if volume_key(r["volume"]) in gold]
    if len(keep) != len(rows):
        print(f"[warn] {len(rows) - len(keep)} rows without gold labels dropped", flush=True)
    keys = [volume_key(r["volume"]) for r in keep]
    y_true = np.array([[int(gold[k][c]) for c in LABEL_COLS] for k in keys], dtype=np.int8)
    if labels == "radbert":
        y_pred = radbert_labels([strip_answer_block(r["pred"]) for r in keep], device, batch_size)
    else:
        ds = Dataset("ctrate")
        y_pred = np.zeros_like(y_true)
        for i, r in enumerate(keep):
            s, _ = parse_block(r["pred"], ds.canon, ds.no_finding)
            y_pred[i] = [int(c in s) for c in LABEL_COLS]
    return y_true, y_pred, keep


def mrrate_arrays(rows: list[dict]):
    from finetune.vlm.score_findings_list import Dataset, parse_block
    ds = Dataset("mrrate")
    pred: dict[str, set] = {}
    for r in rows:                                # score_findings_list.score's default: the union per study
        s, _ = parse_block(r["pred"], ds.canon, ds.no_finding)
        pred.setdefault(ds.key(r), set()).update(s)
    keys = sorted(pred)
    labs = list(ds.labels)
    y_true = np.array([[int(l in ds.gold.get(k, set())) for l in labs] for k in keys], dtype=np.int8)
    y_pred = np.array([[int(l in pred[k]) for l in labs] for k in keys], dtype=np.int8)
    return y_true, y_pred, keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", default="")
    ap.add_argument("--dataset", choices=("ctrate", "mrrate"), default="ctrate")
    ap.add_argument("--labels", choices=("radbert", "answer"), default="answer")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-npz", default="", help="per-report labels, for paired resampling")
    ap.add_argument("--check-json", default="", help="the eval's scorer JSON: its micro F1 must equal the pooled one")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        for name, (tp, fn, fp, tn, pub) in PAPER_TABLE2.items():
            print(f"{name}: {crg_from_counts(tp, fn, fp, tn):.4f} (paper {pub})")
        print("empty report:", crg_from_counts(0, 100, 0, 900), " every label:", crg_from_counts(100, 0, 900, 0))
        return

    rows = [json.loads(line) for line in open(args.reports)]
    res: dict = {"reports": args.reports, "dataset": args.dataset, "labels": args.labels}
    if args.dataset == "ctrate":
        from cube.data.ctrate_splits import filter_v2
        y_true, y_pred, keep = ctrate_arrays(rows, args.labels, args.device, args.batch_size)
        v2 = {r["uid"] for r in filter_v2(keep, key=lambda r: r["volume"], quiet=True)}
        mask = np.array([r["uid"] in v2 for r in keep])
        res["all_rows"] = summary(y_true, y_pred)
        res["v2"] = summary(y_true[mask], y_pred[mask])
        main_block, ids = res["v2"], [r["uid"] for r in keep]
    else:
        y_true, y_pred, ids = mrrate_arrays(rows)
        mask = np.ones(len(ids), dtype=bool)
        res["study"] = summary(y_true, y_pred)
        main_block = res["study"]
    if args.check_json:
        d = json.loads(Path(args.check_json).read_text())
        ref = d["scores"]["f1_micro"] if "scores" in d else d["micro_f1"]
        res["check_micro_f1"] = {"json": ref, "here": main_block["micro_f1"]}
        if abs(ref - main_block["micro_f1"]) > 1e-9:
            raise SystemExit(f"[fatal] micro F1 {main_block['micro_f1']:.6f} != {ref:.6f} of {args.check_json}")
    print(json.dumps({k: v for k, v in res.items() if k not in ("reports",)}))
    if args.out_npz:
        np.savez_compressed(args.out_npz, ids=np.array(ids), y_true=y_true, y_pred=y_pred, v2=mask)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
