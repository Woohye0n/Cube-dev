"""Fine-tune the Cube encoder with a linear head on one classification task (every weight trained).

    torchrun --nproc_per_node N -m finetune.classification.train --task adni --output <dir>
    TASK=adni GPUS=0,1 bash run_classification.sh                          (the launcher: cache check, logs)

Recipe: global batch 16 (N GPUs x 16 / N), AdamW (0.9, 0.98), weight decay 0.05, peak lr 1e-4, linear warmup over 10 %
then polynomial decay (0.9), gradient norm clipped at 1, bf16 autocast, cross entropy weighted n / (K n_c) by the
training class counts; the schedule per task in tasks.py. Validation is scored at every 10 % of the schedule, the
test once at the end on best.pt, both the same way: whole volume, the mean softmax of the identity and the flips of
the task's flip axes (each, and all of them together when there are several): accuracy, balanced accuracy, macro F1,
one-vs-rest AUC per class and their mean (macro AUC, the selection metric on validation; ties -> the earlier step).

Output in --output: config.json, events_rank0.jsonl, validation.jsonl, evaluations/<split>_step<N>.json (per case
probabilities), best.pt (validation-best macro AUC), results.json (its test); latest.pt
(+ optimizer, for --resume) is deleted after a completed run unless --keep-latest.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from finetune.common import (CUBE_ENCODER, GLOBAL_BATCH, Log, StepBatchSampler, amp_context, append_jsonl, atomic_json,
                             dist_env, evaluation_steps, file_sha256, learning_rate, load_encoder_state, object_sha256,
                             read_jsonl, save_checkpoint, state_sha256)

from .data import EvalDataset, TrainDataset
from .model import CubeClassifier
from .tasks import TASKS, cache_dir


def metrics_of(labels, probs, classes) -> dict:
    y, p = np.asarray(labels), np.asarray(probs, dtype=np.float64)
    pred = p.argmax(1)
    k = len(classes)
    aucs = {name: float(roc_auc_score(y == i, p[:, i])) if 0 < (y == i).sum() < len(y) else None
            for i, name in enumerate(classes)}
    valid = [v for v in aucs.values() if v is not None]
    return {"acc": float((pred == y).mean()), "balanced_acc": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0)),
            "macro_auc": float(np.mean(valid)) if valid else None, "auc": aucs,
            "confusion": [[int(((y == i) & (pred == j)).sum()) for j in range(k)] for i in range(k)], "n": int(len(y))}


@torch.no_grad()
def evaluate(model, cache, cases, labels, classes, flip_axes, device, rank, world, batch, log, split, step,
             eval_group=None):
    model.eval()
    mine = cases[rank::world]
    loader = DataLoader(EvalDataset(cache, mine, labels), batch_size=batch, num_workers=4, pin_memory=device.type == "cuda")
    log.event("evaluation_start", phase=split, step=step, cases=len(cases), assigned=len(mine))
    views = [[]] + [[2 + a] for a in flip_axes] + ([[2 + a for a in flip_axes]] if len(flip_axes) > 1 else [])
    rows = []
    for b in loader:
        x = b["image"].to(device, non_blocking=True)
        with amp_context(device):
            pr = sum(F.softmax(model(x.flip(v) if v else x).float(), 1) for v in views) / len(views)
        rows += [{"case": c, "label": int(lab), "prob": q} for c, lab, q in zip(b["case"], b["label"].tolist(),
                                                                               pr.cpu().tolist())]
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows, group=eval_group)
        rows = sum(gathered, [])
    rows.sort(key=lambda r: r["case"])
    if [r["case"] for r in rows] != sorted(cases):
        raise RuntimeError("evaluation omitted or duplicated cases")
    m = metrics_of([r["label"] for r in rows], [r["prob"] for r in rows], classes)
    if rank == 0:
        atomic_json(Path(log.root) / "evaluations" / f"{split}_step{step}.json", {"step": step, "metrics": m,
                                                                                  "cases": rows})
    log.event("evaluation_end", split=split, step=step, metrics=m)
    return m


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=None, help="default finetune/data/cache/<task>_2mm")
    p.add_argument("--weights", default=str(CUBE_ENCODER), help="encoder weights; 'none' = random initialisation")
    p.add_argument("--steps", type=int, default=None, help="default: the task's")
    p.add_argument("--warmup", type=int, default=None, help="default: the task's")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--batch-per-gpu", type=int, default=0, help=f"0 = {GLOBAL_BATCH} / GPUs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cpu: code tests only (gloo, no autocast)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-latest", action="store_true")
    p.add_argument("--stop-after", type=int, default=0, help="smoke tests: evaluate and pause after N updates")
    p.add_argument("--max-eval-cases", type=int, default=0, help="smoke tests: first N validation / test cases")
    return p.parse_args(argv)


def run(a, log: Log, rank: int, world: int, local_rank: int) -> None:
    task = TASKS[a.task]
    cache = a.cache or cache_dir(task)
    steps, warmup = a.steps or task.steps, task.warmup if a.warmup is None else a.warmup
    bpg = a.batch_per_gpu or GLOBAL_BATCH // world
    if not 0 <= warmup < steps or bpg < 1:
        raise ValueError("invalid schedule / batch")
    cuda = a.device == "cuda"
    if cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(hours=1))
    eval_group = dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=1)) if world > 1 else None
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dataset = json.loads((cache / "dataset.json").read_text())
    if json.loads((cache / "READY.json").read_text())["fingerprint"] != dataset["fingerprint"]:
        raise ValueError(f"{cache}: preparation incomplete")
    if dataset["task"] != task.name or tuple(dataset["classes"]) != task.classes:
        raise ValueError(f"{cache} is the cache of {dataset['task']}")
    splits, labels, classes = dataset["splits"], dataset["labels"], task.classes
    eval_cases = {s: splits[s][: a.max_eval_cases] if a.max_eval_cases else splits[s] for s in ("val", "test")}
    counts = np.bincount([labels[c] for c in splits["train"]], minlength=len(classes))
    class_w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32, device=device)
    eval_at = evaluation_steps(steps)
    scratch = a.weights.lower() == "none"
    model = CubeClassifier(None if scratch else load_encoder_state(a.weights), task.size, len(classes),
                           a.seed).to(device)
    encoder_before = state_sha256(model.encoder) if rank == 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.weight_decay)
    identity = {"task": task.name, "dataset": dataset["fingerprint"],
                "weights_sha256": None if scratch else file_sha256(a.weights), "steps": steps, "warmup": warmup,
                "lr": a.lr, "weight_decay": a.weight_decay, "global_batch": world * bpg, "seed": a.seed,
                "head_init": state_sha256(model.head), "class_weights": class_w.tolist()}
    signature = object_sha256(identity)
    start, best = 0, (-1.0, 0)
    latest = a.output / "latest.pt"
    if latest.exists():
        if not a.resume:
            raise FileExistsError(f"{latest} exists: --resume or another --output")
        ck = torch.load(latest, map_location=device, weights_only=False)
        if ck["signature"] != signature:
            raise ValueError("--resume with settings that differ from the saved run")
        model.encoder.load_state_dict(ck["encoder"], strict=True)
        model.head.load_state_dict(ck["head"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        start, best = ck["step"], tuple(ck["best"])
    if rank == 0:
        atomic_json(a.output / "config.json", {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, **identity, "signature": signature,
            "cache": str(cache), "batch_per_gpu": bpg, "world_size": world, "evaluation_steps": eval_at,
            "train_class_counts": counts.tolist(), "split_counts": {k: len(v) for k, v in splits.items()},
            "encoder_sha256": encoder_before, "gpu": torch.cuda.get_device_name(device) if cuda else "cpu",
            "torch": torch.__version__, "hostname": platform.node()})
    log.event("initialized", phase="train", step=start, total_steps=steps)
    train_model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if cuda else None,
                                                      broadcast_buffers=False) if world > 1 else model
    ds = TrainDataset(cache, splits["train"], labels, a.seed, steps * world * bpg, task.flip_axes)
    loader = DataLoader(ds, batch_sampler=StepBatchSampler(start, steps, rank, world, bpg), num_workers=a.workers,
                        pin_memory=cuda, **({"persistent_workers": True, "prefetch_factor": 2} if a.workers else {}))
    it = iter(loader)
    last, acc, count = time.monotonic(), np.zeros(4), 0

    def checkpoint(path, with_optimizer=True):
        extra = {"optimizer": optimizer.state_dict()} if with_optimizer else {}
        save_checkpoint(path, {"encoder": model.encoder, "head": model.head}, step=step, best=best,
                        signature=signature, **extra)

    for step in range(start + 1, steps + 1):
        train_model.train()
        t0 = time.monotonic()
        b = next(it)
        x, y = b["image"].to(device, non_blocking=True), b["label"].to(device, non_blocking=True)
        data_s = time.monotonic() - t0
        lr = learning_rate(step, steps, warmup, a.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with amp_context(device):
            logits = train_model(x).float()
        loss = F.cross_entropy(logits, y, weight=class_w)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        acc += [loss.item(), float((logits.argmax(1) == y).float().mean()), float(grad), data_s]
        count += 1
        if step % a.log_every == 0 or step == start + 1 or step == steps:
            v = torch.tensor([*acc, time.monotonic() - last], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(v)
                v /= world
            v = v.cpu().numpy()
            sps = v[4] / count
            log.event("train", phase="train", step=step, total_steps=steps, loss=float(v[0] / count),
                      train_acc=float(v[1] / count), grad_norm=float(v[2] / count), lr=lr,
                      data_seconds=float(v[3] / count), seconds_per_step=float(sps),
                      eta_hours=float((steps - step) * sps / 3600),
                      gpu_gb=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0.0)
            acc[:], count, last = 0, 0, time.monotonic()
        evaluating = step in eval_at or (a.stop_after and step == a.stop_after)
        if evaluating:
            vm = evaluate(model, cache, eval_cases["val"], labels, classes, task.flip_axes, device, rank, world,
                          a.eval_batch, log, "val", step, eval_group)
            new_best = vm["macro_auc"] is not None and vm["macro_auc"] > best[0]
            best = (vm["macro_auc"], step) if new_best else best
            if rank == 0:
                append_jsonl(a.output / "validation.jsonl", "val", step=step, **vm)
                if new_best:
                    checkpoint(a.output / "best.pt", with_optimizer=False)
                checkpoint(latest)
            acc[:], count, last = 0, 0, time.monotonic()
        if a.stop_after and step >= a.stop_after and step < steps:
            log.event("paused", phase="paused", step=step)
            return
    if world > 1:
        dist.barrier()
    ck = torch.load(a.output / "best.pt", map_location=device, weights_only=False)
    if ck["signature"] != signature:
        raise ValueError("best.pt belongs to another run")
    model.encoder.load_state_dict(ck["encoder"])
    model.head.load_state_dict(ck["head"])
    metrics = evaluate(model, cache, eval_cases["test"], labels, classes, task.flip_axes, device, rank, world,
                       a.eval_batch, log, "test", int(ck["step"]), eval_group)
    if rank == 0:
        if state_sha256(model.encoder) == encoder_before:
            raise RuntimeError("the encoder did not change")
        val = {int(e["step"]): e for e in read_jsonl(a.output / "validation.jsonl")}
        strip = lambda e: {k: v for k, v in e.items() if k not in ("time", "event", "step")}
        atomic_json(a.output / "results.json", {
            "task": task.name, "steps": steps, "signature": signature,
            "best": {"step": int(ck["step"]), "val": strip(val[int(ck["step"])]), "test": metrics,
                     "checkpoint": "best.pt"},
            "curve": {str(s): strip(val[s]) for s in sorted(val)},
            "metric": f"{' / '.join(classes)}; whole volume, flip TTA over axes {list(task.flip_axes)}; selection = "
                      "macro one-vs-rest AUC on validation, ties -> the earlier step; test once, on best.pt"})
        if not a.keep_latest:
            latest.unlink(missing_ok=True)
    log.event("completed", phase="completed", step=steps, best=best, test=metrics)


def main() -> None:
    a = parse_args()
    rank, world, local_rank = dist_env()
    log = Log(a.output, rank, a.task)
    try:
        run(a, log, rank, world, local_rank)
    except BaseException as exc:
        log.event("failed", phase="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
