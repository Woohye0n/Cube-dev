"""Results of run_downstream.sh -> <dir>/summary.md / summary.json.

    python -m finetune.summarize <dir> [--title TEXT]

Per task the test score of best.pt (the validation-best checkpoint), from <dir>/<task>_<spacing>mm/results.json
(segmentation) and <dir>/<task>/results.json (classification):
  segmentation    Dice x 100, mean_fg = the mean over the classes, and each class at the validation-best checkpoint;
  classification  binary tasks by the positive (last) class: its AUC and the argmax prediction's F1 / precision /
                  recall (confusion rows = truth, columns = prediction);
  ROOD-MRI        <dir>/rood_1mm/rood_best/summary.json of finetune.segmentation.rood: clean Dice, severity s = the mean
                  over the 11 transforms at s, the mean of the 55 sets, Overall and Degradation, and per transform.
Folders without results are listed as not finished.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SEG = [("brats21_1mm", "BraTS21 1 mm"), ("hippocampus_1mm", "MSD Hippocampus 1 mm"), ("heart_1mm", "MSD Heart 1 mm"),
       ("mmwhs_1mm", "MM-WHS 1 mm"), ("amos_2mm", "AMOS 2 mm"), ("lits_2mm", "LiTS 2 mm"), ("lung_2mm", "MSD Lung 2 mm"),
       ("hvs_2mm", "MSD HVS 2 mm")]
CLS = [("inspect", "INSPECT 2 mm")]
ROOD = "rood_1mm"
NON_CLASS = {"mean_fg", "n", "time", "event", "step", "by_modality"}


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.2f}"


def positive(m: dict) -> dict:
    """The last class of a binary task: its AUC and the argmax prediction's F1 / precision / recall."""
    pos = list(m["auc"])[-1]
    (_, fp), (fn, tp) = m["confusion"]
    return {"pos_class": pos, "pos_auc": m["auc"][pos], "pos_f1": 2 * tp / (2 * tp + fp + fn),
            "pos_precision": tp / (tp + fp) if tp + fp else 0.0, "pos_recall": tp / (tp + fn)}


def rood_row(s: dict) -> dict:
    tr = list(s["transforms"].values())
    return {"step": s["step"], "clean": s["clean"], "severity": [sum(t["dice"][i] for t in tr) / len(tr) for i in range(5)],
            "mean_degraded": s["mean_degraded"], "overall": s["overall"], "degradation": s["degradation"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    d = a.dir
    lines = [f"# {a.title or d.name}: downstream", "",
             "Test scores x 100 of best.pt (the validation-best checkpoint).", "", "## Segmentation (Dice)", "",
             "| Task | best step | best | per class |", "|---|---|---|---|"]
    out = {}
    for key, name in SEG:
        f = d / key / "results.json"
        if not f.is_file():
            lines.append(f"| {name} | – | not finished | – |")
            continue
        b = json.loads(f.read_text())["best"]
        classes = {k: v for k, v in b["test"].items() if k not in NON_CLASS and isinstance(v, (int, float))}
        out[key] = {"step": b["step"], **{k: v for k, v in b["test"].items() if k != "time"}}
        per = ", ".join(f"{k} {pct(v)}" for k, v in classes.items())
        lines.append(f"| {name} | {b['step']} | {pct(b['test']['mean_fg'])} | {per} |")

    lines += ["", "## Classification (positive class; F1 / precision / recall of the argmax prediction)", "",
              "| Task | best step | AUC | F1 | precision | recall |", "|---|---|---|---|---|---|"]
    for key, name in CLS:
        f = d / key / "results.json"
        if not f.is_file():
            lines.append(f"| {name} | – | not finished | – | – | – |")
            continue
        b = json.loads(f.read_text())["best"]
        out[key] = v = {"step": b["step"], **b["test"], **positive(b["test"])}
        lines.append(f"| {name} ({v['pos_class']}) | {b['step']} | {pct(v['pos_auc'])} | {pct(v['pos_f1'])} | "
                     f"{pct(v['pos_precision'])} | {pct(v['pos_recall'])} |")

    lines += ["", "## ROOD-MRI hippocampus by severity (Dice on the 28 Clean_0 subjects; s1-s5 = mean over the 11 "
              "transforms; Overall higher = better, Degradation lower = more robust)", "",
              "| checkpoint | step | clean | s1 | s2 | s3 | s4 | s5 | mean of 55 | Overall | Degradation |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = d / ROOD / "rood_best" / "summary.json"
    if not f.is_file():
        lines.append("| best.pt | – | not finished | – | – | – | – | – | – | – | – |")
    else:
        s = json.loads(f.read_text())
        out[ROOD] = r = rood_row(s)
        lines.append(f"| best.pt | {r['step']} | {pct(r['clean'])} | " + " | ".join(pct(x) for x in r["severity"]) +
                     f" | {pct(r['mean_degraded'])} | {pct(r['overall'])} | {pct(r['degradation'])} |")
        lines += ["", f"ROOD-MRI per transform, best.pt (step {s['step']}):", "",
                  "| transform | s1 | s2 | s3 | s4 | s5 | Overall | Degradation |", "|---|---|---|---|---|---|---|---|"]
        for t, v in s["transforms"].items():
            lines.append(f"| {t} | " + " | ".join(pct(x) for x in v["dice"]) +
                         f" | {pct(v['overall'])} | {pct(v['degradation'])} |")
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    (d / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
