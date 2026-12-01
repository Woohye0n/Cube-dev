"""Fine-tune the Cube encoder with a fresh decoder on one segmentation task (every weight trained).

    torchrun --nproc_per_node N -m finetune.segmentation.train --task brats21 --output <dir> [--spacing 2]
    TASK=brats21 GPUS=0,1,2,3 bash run_segmentation.sh                    (the launcher: cache check, logs)

Recipe (every task): global batch 16 crops of 160^3 (N GPUs x 16 / N), AdamW (0.9, 0.98), weight decay 0.05, peak lr
1e-4 for encoder and decoder, linear warmup over 1,875 updates then polynomial decay (0.9) to 18,750, gradient norm
clipped at 1, bf16 autocast. Loss = cross entropy + soft Dice over the foreground classes (regions: binary cross
entropy + soft Dice per region). Validation at every 10 % of the schedule (and every eval_every updates of the task);
the test once at the end, on best.pt, with 8-way mirror TTA.

Output in --output: config.json; events_rank0.jsonl; validation.jsonl (one line per evaluation);
evaluations/<split>_step<N>.json (per case); best.pt (validation-best weights); results.json (the test of best.pt). latest.pt (+ optimizer, for --resume) is deleted after a completed run unless --keep-latest.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from finetune.common import (CUBE_ENCODER, GLOBAL_BATCH, Log, StepBatchSampler, amp_context, append_jsonl, atomic_json,
                             dist_env, evaluation_steps, file_sha256, learning_rate, load_encoder_state, object_sha256,
                             read_jsonl, save_checkpoint, state_sha256)

from .data import PatchDataset
from .evaluate import evaluate
from .model import CubeSegmenter
from .tasks import TASKS, cache_dir


def segmentation_loss(logits, target, regions: bool):
    logits = logits.float()
    axes = (2, 3, 4)
    if regions:
        ce = F.binary_cross_entropy_with_logits(logits, target)
        prob, onehot = logits.sigmoid(), target
    else:
        ce = F.cross_entropy(logits, target)
        prob = logits.softmax(1)
        onehot = F.one_hot(target, logits.shape[1]).movedim(-1, 1).float()
    score = (2 * (prob * onehot).sum(axes) + 1e-5) / (prob.sum(axes) + onehot.sum(axes) + 1e-5)
    dice = 1 - (score.mean() if regions else score[:, 1:].mean())
    return ce + dice, ce, dice


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=sorted(TASKS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--spacing", type=float, default=None, help="mm (default: the task's)")
    p.add_argument("--cache", type=Path, default=None, help="default finetune/data/cache/<task>_<spacing>mm")
    p.add_argument("--weights", default=str(CUBE_ENCODER), help="encoder weights; 'none' = random initialisation")
    p.add_argument("--steps", type=int, default=18750)
    p.add_argument("--warmup", type=int, default=1875)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--crop", type=int, default=160)
    p.add_argument("--batch-per-gpu", type=int, default=0, help=f"0 = {GLOBAL_BATCH} / GPUs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=None, help="extra evaluations (default: the task's)")
    p.add_argument("--sw-batch", type=int, default=None, help="windows per forward (default: the task's)")
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="cpu: code tests only (gloo, no autocast)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-latest", action="store_true")
    p.add_argument("--save-predictions", action="store_true", help="ct tasks: the final test's native-grid NIfTI")
    p.add_argument("--stop-after", type=int, default=0, help="smoke tests: evaluate and pause after N updates")
    p.add_argument("--max-eval-cases", type=int, default=0, help="smoke tests: first N validation / test cases")
    return p.parse_args(argv)


def run(a, log: Log, rank: int, world: int, local_rank: int) -> None:
    task = TASKS[a.task]
    spacing = a.spacing or task.spacing
    cache = a.cache or cache_dir(task, spacing)
    bpg = a.batch_per_gpu or GLOBAL_BATCH // world
    eval_every = task.eval_every if a.eval_every is None else a.eval_every
    sw_batch = a.sw_batch or task.sw_batch
    if not 0 <= a.warmup < a.steps or bpg < 1:
        raise ValueError("invalid schedule / batch")
    cuda = a.device == "cuda"
    if cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(hours=2))
    eval_group = dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=2)) if world > 1 else None
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dataset = json.loads((cache / "dataset.json").read_text())
    if json.loads((cache / "READY.json").read_text())["fingerprint"] != dataset["fingerprint"]:
        raise ValueError(f"{cache}: preparation incomplete")
    if dataset["task"] != task.name or float(dataset["spacing_mm"]) != float(spacing):
        raise ValueError(f"{cache} is {dataset['task']} at {dataset['spacing_mm']} mm")
    splits = dataset["splits"]
    eval_cases = {s: splits[s][: a.max_eval_cases] if a.max_eval_cases else splits[s] for s in ("val", "test")}
    eval_at = evaluation_steps(a.steps, eval_every)
    scratch = a.weights.lower() == "none"
    model = CubeSegmenter(None if scratch else load_encoder_state(a.weights), a.crop, task.channels,
                          len(task.classes) + (0 if task.regions else 1), a.seed,
                          permute=task.protocol == "mri").to(device)
    encoder_before = state_sha256(model.encoder) if rank == 0 else None
    decoder_init = state_sha256(model.decoder)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=a.weight_decay)
    identity = {"task": task.name, "dataset": dataset["fingerprint"], "spacing_mm": float(spacing),
                "weights_sha256": None if scratch else file_sha256(a.weights), "steps": a.steps, "warmup": a.warmup,
                "lr": a.lr, "weight_decay": a.weight_decay, "crop": a.crop, "global_batch": world * bpg,
                "seed": a.seed, "evaluation_steps": eval_at, "val_tta": task.val_tta, "decoder_init": decoder_init}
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
        model.decoder.load_state_dict(ck["decoder"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        start, best = ck["step"], tuple(ck["best"])
    if rank == 0:
        atomic_json(a.output / "config.json", {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, **identity, "signature": signature,
            "cache": str(cache), "batch_per_gpu": bpg, "world_size": world, "sw_batch": sw_batch,
            "split_counts": {k: len(v) for k, v in splits.items()},
            "trainable_parameters": sum(p.numel() for p in model.parameters()), "encoder_sha256": encoder_before,
            "gpu": torch.cuda.get_device_name(device) if cuda else "cpu", "torch": torch.__version__,
            "hostname": platform.node()})
    log.event("initialized", phase="train", step=start, total_steps=a.steps, evaluation_steps=eval_at)
    train_model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if cuda else None,
                                                      broadcast_buffers=False) if world > 1 else model
    ds = PatchDataset(cache, splits["train"], a.crop, a.seed, a.steps * world * bpg, task)
    loader = DataLoader(ds, batch_sampler=StepBatchSampler(start, a.steps, rank, world, bpg), num_workers=a.workers,
                        pin_memory=cuda, **({"persistent_workers": True, "prefetch_factor": 2} if a.workers else {}))
    it = iter(loader)
    last, acc, count = time.monotonic(), np.zeros(5), 0

    def checkpoint(path, with_optimizer=True):
        extra = {"optimizer": optimizer.state_dict()} if with_optimizer else {}
        save_checkpoint(path, {"encoder": model.encoder, "decoder": model.decoder}, step=step, best=best,
                        signature=signature, **extra)

    for step in range(start + 1, a.steps + 1):
        train_model.train()
        t0 = time.monotonic()
        batch = next(it)
        x, y = batch["image"].to(device, non_blocking=True), batch["label"].to(device, non_blocking=True)
        data_s = time.monotonic() - t0
        lr = learning_rate(step, a.steps, a.warmup, a.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with amp_context(device):
            loss, ce, dice = segmentation_loss(train_model(x), y, task.regions)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == start + 1 and not any(p.grad is not None for p in model.encoder.parameters()):
            raise RuntimeError("the encoder received no gradients")
        acc += [loss.item(), ce.item(), dice.item(), float(grad), data_s]
        count += 1
        if step % a.log_every == 0 or step == start + 1 or step == a.steps:
            v = torch.tensor([*acc, time.monotonic() - last], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(v)
                v /= world
            v = v.cpu().numpy()
            sps = v[5] / count
            log.event("train", phase="train", step=step, total_steps=a.steps, loss=float(v[0] / count),
                      ce=float(v[1] / count), dice_loss=float(v[2] / count), grad_norm=float(v[3] / count), lr=lr,
                      data_seconds=float(v[4] / count), seconds_per_step=float(sps),
                      eta_hours=float((a.steps - step) * sps / 3600),
                      gpu_gb=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0.0)
            acc[:], count, last = 0, 0, time.monotonic()
        evaluating = step in eval_at or (a.stop_after and step == a.stop_after)
        if evaluating:
            vm, _ = evaluate(model, task, eval_cases["val"], cache, spacing, device, a.crop, sw_batch, task.val_tta,
                             rank, world, log, "val", step, eval_group)
            if vm["mean_fg"] is None:
                raise ValueError("validation produced no Dice")
            new_best = vm["mean_fg"] > best[0]
            best = (vm["mean_fg"], step) if new_best else best
            if rank == 0:
                append_jsonl(a.output / "validation.jsonl", "val", step=step, **vm)
                if new_best:
                    checkpoint(a.output / "best.pt", with_optimizer=False)
            acc[:], count, last = 0, 0, time.monotonic()
        pausing = a.stop_after > 0 and step >= a.stop_after
        if rank == 0 and (step % a.save_every == 0 or evaluating or pausing):
            checkpoint(latest)
            log.event("checkpoint", step=step, best=best)
        if pausing and step < a.steps:
            log.event("paused", phase="paused", step=step)
            return
    if world > 1:
        dist.barrier()
    ck = torch.load(a.output / "best.pt", map_location=device, weights_only=False)
    if ck["signature"] != signature:
        raise ValueError("best.pt belongs to another run")
    model.encoder.load_state_dict(ck["encoder"])
    model.decoder.load_state_dict(ck["decoder"])
    metrics, rows = evaluate(model, task, eval_cases["test"], cache, spacing, device, a.crop, sw_batch, True, rank,
                             world, log, "test", ck["step"], eval_group, save_predictions=a.save_predictions)
    if rank == 0:
        if state_sha256(model.encoder) == encoder_before:
            raise RuntimeError("the encoder did not change")
        val = {int(e["step"]): e for e in read_jsonl(a.output / "validation.jsonl")}
        strip = lambda e: {k: v for k, v in e.items() if k not in ("time", "event", "step")}
        atomic_json(a.output / "results.json", {
            "task": task.name, "spacing_mm": float(spacing), "steps": a.steps, "signature": signature,
            "best": {"step": int(ck["step"]), "val": strip(val[int(ck["step"])]), "test": metrics,
                     "checkpoint": "best.pt"},
            "cases": rows,
            "metric": "Dice per class (tasks.py protocol), mean over cases; mean_fg = mean over classes; test with "
                      "8-way mirror TTA; ties -> the earlier step"})
        if not a.keep_latest:
            latest.unlink(missing_ok=True)
    log.event("completed", phase="completed", step=a.steps, best=best, test=metrics)


def main() -> None:
    a = parse_args()
    rank, world, local_rank = dist_env()
    log = Log(a.output, rank, f"{a.task}")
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
