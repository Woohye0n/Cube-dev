"""CT-RATE clinical-efficacy F1: label generated reports with the OFFICIAL RadBERT classifier.

    python -m finetune.vlm.ctrate_labeler \
        --reports finetune/results_report/predictions/ctrate_report_val_lin_sft_latest.jsonl \
        --out-json finetune/results_report/ctrate_clinical_lin_sft_latest.json

BLEU/ROUGE say whether the generated text looks like the reference; this says whether it carries
the same findings. It is the number CT2Rep / CT-CHAT / CT-AGRG report, so it is the only one in
this repo that is directly comparable to a published table — and that comparability is the whole
reason to use the official labeler rather than keyword matching. (Keyword matching is not close:
"pleural effusion" appears in 1,489 of the 3,039 gold reports but only 328 of those are positive,
because chest CT reports enumerate normal findings — 6.5 negations per report.)

Pipeline, transcribed from CT-CLIP text_classifier/{classifier,infer,model_trainer}.py:
  RadBERT-RoBERTa-4m encoder -> Linear(hidden, 18) on pooler_output -> sigmoid -> threshold 0.5
  tokenizer do_lower_case=True, max_length=512, padding='max_length'
The gold side is NOT re-labelled by default: CT-RATE ships valid_predicted_labels.csv, produced by
this same classifier on the reference reports, and that file is the target. --verify-gold re-labels
the reference reports and reports agreement with the CSV — if that is not ~100%, the checkpoint or
tokenization here does not match the one that made the CSV, and the model's F1 is not comparable to
anything. Run it once after downloading the checkpoint.

The checkpoint is gated: see scripts/eval/fetch_ctrate_labeler.sh.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
BACKBONE = "zzxslp/RadBERT-RoBERTa-4m"
DEFAULT_CKPT = REPO / "checkpoints/ctrate_labeler/RadBertClassifier.pth"
GOLD_CSV = REPO / "datasets/CT-RATE/multi_abnormality_labels/valid_predicted_labels.csv"
# order matters: it is the column order of the checkpoint's output layer AND of the gold CSV
LABEL_COLS = ['Medical material', 'Arterial wall calcification', 'Cardiomegaly',
              'Pericardial effusion', 'Coronary artery wall calcification', 'Hiatal hernia',
              'Lymphadenopathy', 'Emphysema', 'Atelectasis', 'Lung nodule', 'Lung opacity',
              'Pulmonary fibrotic sequela', 'Pleural effusion', 'Mosaic attenuation pattern',
              'Peribronchial thickening', 'Consolidation', 'Bronchiectasis',
              'Interlobular septal thickening']


class RadBertClassifier(nn.Module):
    """Verbatim shape from CT-CLIP text_classifier/classifier.py — the state_dict keys
    (``model.*`` / ``classifier.*``) only load if this matches exactly."""

    def __init__(self, n_classes: int = 18) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.config = AutoConfig.from_pretrained(BACKBONE)
        self.model = AutoModel.from_pretrained(BACKBONE, config=self.config)
        self.classifier = nn.Linear(self.model.config.hidden_size, n_classes)

    def forward(self, input_ids, attn_mask):
        out = self.model(input_ids=input_ids, attention_mask=attn_mask)
        return self.classifier(out.pooler_output)


from cube.data.ctrate_splits import add_version_arg, filter_v2  # noqa: E402


def volume_key(path: str) -> str:
    """Manifest volume path -> the gold CSV's VolumeName.

    .../valid_1/valid_1_a/valid_1_a_1.npy  ->  valid_1_a_1.nii.gz
    (verified to hit 3,039/3,039 rows for both the .npy and the .npy.zst manifests)
    """
    # Via the shared stem, not a ".npy" -> ".nii.gz" replace: the report_list / yesno manifests point
    # at the recompressed .npy.zst, which that replace turned into "x.nii.gz.zst" and matched nothing.
    from cube.data.ctrate_splits import stem
    return stem(path) + ".nii.gz"


@torch.no_grad()
def label_texts(model, tok, texts: list[str], device, batch_size: int, threshold: float):
    out = np.zeros((len(texts), len(LABEL_COLS)), dtype=np.int8)
    probs = np.zeros_like(out, dtype=np.float32)
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", max_length=512,
                  padding="max_length", truncation=True)
        logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        p = torch.sigmoid(logits.float()).cpu().numpy()
        probs[i:i + len(chunk)] = p
        out[i:i + len(chunk)] = (p >= threshold).astype(np.int8)
        if (i // batch_size) % 20 == 0:
            print(f"  [label] {min(i + len(chunk), len(texts))}/{len(texts)}", flush=True)
    return out, probs


def prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Per-class and averaged precision / recall / F1 over all 18 labels (CT-RATE is scored on its 18 labels
    only)."""
    from sklearn.metrics import f1_score, precision_score, recall_score
    kw = dict(zero_division=0)
    per = {}
    for j, c in enumerate(LABEL_COLS):
        per[c] = {"precision": float(precision_score(y_true[:, j], y_pred[:, j], **kw)),
                  "recall": float(recall_score(y_true[:, j], y_pred[:, j], **kw)),
                  "f1": float(f1_score(y_true[:, j], y_pred[:, j], **kw)),
                  "support": int(y_true[:, j].sum()),
                  "predicted": int(y_pred[:, j].sum())}
    out = {"exact_match": float((y_true == y_pred).all(axis=1).mean()), "per_class": per,
           "n_labels_averaged": len(LABEL_COLS),
           "labels_averaged": list(LABEL_COLS)}
    # All four averages, because the CT-RATE report-generation tables quote all four side by side
    # (arXiv 2603.12469 Table 1: "CE Micro / CE Macro / CE Weighted / CE Sample"). They diverge
    # widely here — the 18 classes are very imbalanced, so micro is dominated by the common
    # findings and macro by the rare ones. Reporting only one invites comparison against the wrong
    # column of a published table.
    for avg in ("micro", "macro", "weighted", "samples"):
        out[f"precision_{avg}"] = float(precision_score(y_true, y_pred, average=avg, **kw))
        out[f"recall_{avg}"] = float(recall_score(y_true, y_pred, average=avg, **kw))
        out[f"f1_{avg}"] = float(f1_score(y_true, y_pred, average=avg, **kw))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True,
                    help="predictions jsonl from eval_report (fields: volume, gold, pred)")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--gold-csv", default=str(GOLD_CSV))
    ap.add_argument("--out-json", required=True)
    add_version_arg(ap)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.5, help="CT-CLIP's ModelTrainer default")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--verify-gold", action="store_true",
                    help="also label the REFERENCE reports and report agreement with the gold CSV")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        raise SystemExit(
            f"[fatal] labeler checkpoint missing: {ckpt}\n"
            f"        CT-RATE is a gated HF dataset — run: bash scripts/eval/fetch_ctrate_labeler.sh")

    rows = filter_v2([json.loads(l) for l in open(args.reports)],
                     key=lambda r: r["volume"], version=args.ctrate_version)
    gold_lab = {r["VolumeName"]: r for r in csv.DictReader(open(args.gold_csv))}
    keep, missing = [], 0
    for r in rows:
        if volume_key(r["volume"]) in gold_lab:
            keep.append(r)
        else:
            missing += 1
    if not keep:
        raise SystemExit(f"[fatal] none of {len(rows)} volumes are in {args.gold_csv}")
    print(f"[data] {len(keep):,} report(s) with gold labels ({missing} unmatched)", flush=True)

    from transformers import AutoTokenizer
    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(BACKBONE, do_lower_case=True)
    model = RadBertClassifier(len(LABEL_COLS))
    state = torch.load(ckpt, map_location="cpu")
    state = state.get("state_dict", state) if isinstance(state, dict) else state
    miss, unexp = model.load_state_dict(state, strict=False)
    # position_ids is a buffer newer transformers dropped from RoBERTa; the 2024 checkpoint still
    # carries it and it is regenerated at runtime. Everything else being unexpected would mean a
    # different architecture, and then the head is not the one that made the gold CSV.
    unexp = [k for k in unexp if not k.endswith("embeddings.position_ids")]
    print(f"[ckpt] {ckpt} missing={len(miss)} unexpected={len(unexp)}", flush=True)
    if unexp or miss:
        raise SystemExit(f"[fatal] labeler checkpoint does not match RadBertClassifier "
                         f"(missing={list(miss)[:3]}, unexpected={list(unexp)[:3]})")
    model.to(device).eval()

    y_true = np.array([[int(gold_lab[volume_key(r["volume"])][c]) for c in LABEL_COLS]
                       for r in keep], dtype=np.int8)
    # The findings list is removed first: RadBERT reading "<answer> Lung nodule, ... </answer>"
    # would be handed the answer, and the paper scores reports without it. The list itself is
    # scored directly by score_findings_list.py.
    from finetune.vlm.report_metrics import strip_answer_block
    y_pred, probs = label_texts(model, tok, [strip_answer_block(r["pred"]) for r in keep], device,
                                args.batch_size, args.threshold)
    out = {"reports": args.reports, "ckpt": str(ckpt), "n": len(keep), "n_unmatched": missing,
           "ctrate_version": args.ctrate_version,
           "threshold": args.threshold, "backbone": BACKBONE,
           "n_empty_pred": int(sum(1 for r in keep if not r["pred"].strip())),
           "excluded_labels": [],               # always [] (18 labels); kept: one result schema
           "scores": prf(y_true, y_pred),
           "mean_labels_gold": float(y_true.sum(1).mean()),
           "mean_labels_pred": float(y_pred.sum(1).mean())}

    if args.verify_gold:
        # Re-labelling the reference reports must reproduce the shipped CSV. Anything below ~99%
        # means this checkpoint/tokenizer is not the one that produced it, and every F1 above is
        # measured against a moving target.
        g_pred, _ = label_texts(model, tok, [strip_answer_block(r["gold"]) for r in keep], device,
                                args.batch_size, args.threshold)
        out["gold_verification"] = {
            "label_agreement": float((g_pred == y_true).mean()),
            "exact_match": float((g_pred == y_true).all(axis=1).mean()),
            "f1_macro_vs_csv": prf(y_true, g_pred)["f1_macro"]}
        print(f"[verify-gold] agreement={out['gold_verification']['label_agreement']:.4f} "
              f"(expect ~1.0)", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    s = out["scores"]
    print(f"\n{'class':<38}{'P':>8}{'R':>8}{'F1':>8}{'n_pos':>8}")
    print("-" * 70)
    for c, v in sorted(s["per_class"].items(), key=lambda kv: -kv[1]["support"]):
        print(f"{c:<38}{v['precision']:>8.3f}{v['recall']:>8.3f}{v['f1']:>8.3f}{v['support']:>8,}")
    print("-" * 70)
    for avg in ("micro", "macro", "weighted", "samples"):
        print(f"{avg.upper():<38}{s[f'precision_{avg}']:>8.3f}{s[f'recall_{avg}']:>8.3f}"
              f"{s[f'f1_{avg}']:>8.3f}")
    print(f"\nexact-match (all 18 correct): {s['exact_match']:.4f}   -> {args.out_json}")


if __name__ == "__main__":
    main()
