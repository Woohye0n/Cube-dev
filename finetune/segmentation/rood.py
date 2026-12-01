"""ROOD-MRI robustness of a finished rood run (Boone et al., NeuroImage 2023): one checkpoint scored on the clean test
(Clean_0, 28 subjects) and on the 55 degraded test sets (11 transforms x 5 severities) exactly as the run's test
(8-way mirror TTA, Dice on the 1 mm grid), then ROOD-MRI's metrics with severity weights w_s = (2/3)^s:
  Overall     = (clean Dice + sum_s w_s Dice_s) / (1 + sum_s w_s)     higher = better
  Degradation = sum_s w_s (clean Dice - Dice_s) / sum_s w_s           lower = more robust
per transform on the subject means, then the mean over the 11 transforms.

    [torchrun --nproc_per_node N] -m finetune.segmentation.rood --run-dir <run> [--ckpt best.pt]
        -> <run>/rood_<ckpt>/evaluations/<set>_step<S>.json (sets already scored are skipped), summary.json, summary.md
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import torch
import torch.distributed as dist

from finetune.common import Log, atomic_json, dist_env

from .evaluate import evaluate
from .model import CubeSegmenter
from .tasks import TASKS

SEVERITIES = range(1, 6)
W = {s: (2 / 3) ** s for s in SEVERITIES}


def scores(per: dict) -> dict:
    """per = {set: {subject: Dice}} with "test" = Clean_0."""
    subjects = sorted(per["test"])
    mean = lambda d: sum(d[s] for s in subjects) / len(subjects)
    clean = mean(per["test"])
    res = {"subjects": len(subjects), "clean": clean, "transforms": {}}
    for t in sorted({k.rsplit("_", 1)[0] for k in per if k != "test"}):
        m = {s: mean(per[f"{t}_{s}"]) for s in SEVERITIES}
        res["transforms"][t] = {"dice": [m[s] for s in SEVERITIES],
                                "overall": (clean + sum(W[s] * m[s] for s in SEVERITIES)) / (1 + sum(W.values())),
                                "degradation": sum(W[s] * (clean - m[s]) for s in SEVERITIES) / sum(W.values())}
    tr = list(res["transforms"].values())
    res["mean_degraded"] = sum(sum(v["dice"]) for v in tr) / (len(SEVERITIES) * len(tr))
    res["overall"] = sum(v["overall"] for v in tr) / len(tr)
    res["degradation"] = sum(v["degradation"] for v in tr) / len(tr)
    return res


def report(res: dict, run: Path, ckpt: str, step: int) -> str:
    pc = lambda x: f"{100 * x:.2f}"
    lines = [f"# ROOD-MRI hippocampus: {run.name} {ckpt} (step {step}), {res['subjects']} test subjects", "",
             "| clean Dice | mean Dice, 55 degraded sets | Overall | Degradation |", "|---|---|---|---|",
             f"| {pc(res['clean'])} | {pc(res['mean_degraded'])} | {pc(res['overall'])} | {pc(res['degradation'])} |",
             "", "| transform | Dice s1 | s2 | s3 | s4 | s5 | Overall | Degradation |",
             "|---|---|---|---|---|---|---|---|"]
    for t, v in res["transforms"].items():
        lines.append(f"| {t} | " + " | ".join(pc(d) for d in v["dice"]) + f" | {pc(v['overall'])} | "
                     f"{pc(v['degradation'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", dest="run", type=Path, required=True)   # not --run: torchrun owns that prefix
    ap.add_argument("--ckpt", default="best.pt", help="a checkpoint of the run")
    ap.add_argument("--limit", type=int, default=0, help="smoke tests: first N subjects per set")
    a = ap.parse_args()
    rank, world, local_rank = dist_env()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    eval_group = None
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
        eval_group = dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=2))
    cfg = json.loads((a.run / "config.json").read_text())
    task = TASKS[cfg["task"]]
    if task.name != "rood":
        raise SystemExit(f"{a.run} is a {task.name} run")
    cache = Path(cfg["cache"])
    dataset = json.loads((cache / "dataset.json").read_text())
    if dataset["fingerprint"] != cfg["dataset"]:
        raise ValueError("the cache differs from the run's")
    ck = torch.load(a.run / a.ckpt, map_location="cpu", weights_only=False)
    if ck["signature"] != cfg["signature"]:
        raise ValueError(f"{a.ckpt} does not belong to {a.run}")
    step = int(ck["step"])
    model = CubeSegmenter(None, cfg["crop"], task.channels, len(task.classes) + 1, cfg["seed"])
    model.encoder.load_state_dict(ck["encoder"], strict=True)
    model.decoder.load_state_dict(ck["decoder"], strict=True)
    model.to(device)
    out = a.run / f"rood_{Path(a.ckpt).stem}"
    log = Log(out, rank, f"rood_{Path(a.ckpt).stem}")
    sets = ["test"] + sorted(dataset["ood_sets"])
    try:
        for name in sets:
            if (out / "evaluations" / f"{name}_step{step}.json").exists():
                continue
            cases = dataset["splits"]["test"] if name == "test" else dataset["ood_sets"][name]
            evaluate(model, task, cases[: a.limit] if a.limit else cases, cache, cfg["spacing_mm"], device,
                     cfg["crop"], cfg["sw_batch"], True, rank, world, log, name, step, eval_group)
        if rank == 0:
            per = {}
            for name in sets:
                d = json.loads((out / "evaluations" / f"{name}_step{step}.json").read_text())
                per[name] = {r["case"].split("__")[0]: r["hippocampus"] for r in d["cases"]}
            res = scores(per)
            atomic_json(out / "summary.json", {"run": str(a.run), "checkpoint": a.ckpt, "step": step, **res})
            (out / "summary.md").write_text(report(res, a.run, a.ckpt, step))
            print(report(res, a.run, a.ckpt, step), flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
