"""Sliding-window evaluation of a segmentation task: Gaussian-weighted crop^3 windows at overlap 0.5, optionally the mean
of the 8 mirrorings (TTA), then Dice per class and case.

  mri protocol  Dice on the cached grid (BraTS: logits of a 2 mm run upsampled x2 to the 1 mm grid; regions = logit > 0;
                otherwise the argmax); a class absent from the ground truth is left out of that case.
  ct protocol   the logits resampled trilinearly (float64) to the native CT grid before the argmax; Dice per class,
                left out only when ground truth and prediction are both empty.
Per class the mean over cases, mean_fg = the mean over classes; tasks with CT and MR cases also per modality.
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from monai.inferers import sliding_window_inference

from finetune.common import amp_context, atomic_json

from .data import load_case
from .tasks import Task


@torch.no_grad()
def native_prediction_torch(logits: torch.Tensor, meta: dict, slab: int = 16) -> torch.Tensor:
    """Argmax on the native grid of trilinearly resampled logits; float64 coordinates, weights and sums (SciPy order 1),
    rounded to float32 before the argmax; outside the cached grid = background."""
    k, device = logits.shape[0], logits.device
    src_shape = tuple(logits.shape[1:])
    shape = tuple(meta["native_shape"])
    transform = np.linalg.inv(np.asarray(meta["iso_affine"], dtype=np.float64)) @ np.asarray(meta["native_affine"],
                                                                                              dtype=np.float64)
    matrix = torch.as_tensor(transform, dtype=torch.float64, device=device)
    source = logits.float().contiguous().reshape(k, -1)
    pred = torch.empty(shape, dtype=torch.uint8, device=device)
    yy = torch.arange(shape[1], dtype=torch.float64, device=device)[None, :, None]
    zz = torch.arange(shape[2], dtype=torch.float64, device=device)[None, None, :]
    for start in range(0, shape[0], slab):
        stop = min(shape[0], start + slab)
        xx = torch.arange(start, stop, dtype=torch.float64, device=device)[:, None, None]
        coords = [(matrix[d, 3] + matrix[d, 0] * xx + matrix[d, 1] * yy + matrix[d, 2] * zz)
                  .expand(stop - start, shape[1], shape[2]) for d in range(3)]
        inside = torch.ones(coords[0].shape, dtype=torch.bool, device=device)
        for d, c in enumerate(coords):
            inside &= (c >= 0) & (c <= src_shape[d] - 1)
        coords = [c.clamp(0, src_shape[d] - 1) for d, c in enumerate(coords)]
        lower = [c.floor().long() for c in coords]
        fraction = [c - low for c, low in zip(coords, lower)]
        upper = [(low + 1).clamp(max=src_shape[d] - 1) for d, low in enumerate(lower)]
        result = torch.zeros((k, *inside.shape), dtype=torch.float64, device=device)
        for corner in itertools.product((0, 1), repeat=3):
            index = [upper[d] if corner[d] else lower[d] for d in range(3)]
            offset = (index[0] * src_shape[1] + index[1]) * src_shape[2] + index[2]
            value = source[:, offset.reshape(-1)].double().reshape_as(result)
            for d in range(3):                                  # SciPy's order: axis weights in dimension order
                value *= fraction[d] if corner[d] else (1 - fraction[d])
            result += value
        labels = result.float().argmax(dim=0).to(torch.uint8)
        labels.masked_fill_(~inside, 0)
        pred[start:stop] = labels
    return pred


def native_prediction_scipy(logits: np.ndarray, meta: dict) -> np.ndarray:
    from scipy.ndimage import affine_transform
    transform = np.linalg.inv(np.asarray(meta["iso_affine"])) @ np.asarray(meta["native_affine"])
    shape = tuple(meta["native_shape"])
    best = np.full(shape, -np.inf, dtype=np.float32)
    pred = np.zeros(shape, dtype=np.uint8)
    for cls in range(logits.shape[0]):
        restored = affine_transform(logits[cls], transform[:3, :3], offset=transform[:3, 3], output_shape=shape,
                                    order=1, mode="constant", cval=-1e4, prefilter=False)
        take = restored > best
        pred[take], best[take] = cls, restored[take]
    return pred


def dice(p, g, absent_if_no_truth: bool):
    """2 |p & g| / (|p| + |g|) of boolean arrays / tensors; None = left out of the means."""
    gs, ps = int(g.sum()), int(p.sum())
    if (absent_if_no_truth and not gs) or not gs + ps:
        return None
    return 2 * int((p & g).sum()) / (ps + gs)


def aggregate(rows: list, classes) -> dict:
    def block(rs):
        res = {}
        for name in classes:
            vals = [r[name] for r in rs if r[name] is not None]
            res[name] = float(np.mean(vals)) if vals else None
        vals = [res[n] for n in classes if res[n] is not None]
        res["mean_fg"] = float(np.mean(vals)) if vals else None
        res["n"] = len(rs)
        return res
    res = block(rows)
    mods = sorted({r["modality"] for r in rows})
    if len(mods) > 1:
        for mod in mods:
            res[mod.upper()] = block([r for r in rows if r["modality"] == mod])
    return res


def partition(cases, cache: Path, crop: int, world: int):
    """Largest-first assignment of cases to ranks by their number of sliding windows."""
    stride = max(1, int(crop * 0.5))
    costs = {}
    for case in cases:
        shape = json.loads((cache / "cases" / case / "meta.json").read_text())["shape"]
        costs[case] = math.prod(max(1, math.ceil((n - crop) / stride) + 1) for n in shape)
    groups, loads = [[] for _ in range(world)], [0] * world
    for case in sorted(cases, key=lambda c: (-costs[c], c)):
        r = min(range(world), key=lambda r: (loads[r], r))
        groups[r].append(case)
        loads[r] += costs[case]
    return groups


@torch.no_grad()
def evaluate(model, task: Task, cases, cache: Path, spacing: float, device, crop: int, sw_batch: int, tta: bool,
             rank: int, world: int, log, split: str, step: int, eval_group=None, save_predictions: bool = False):
    model.eval()
    cache = Path(cache)
    groups = partition(cases, cache, crop, world)
    log.event("evaluation_start", phase=split, step=step, cases=len(cases), assigned=len(groups[rank]))

    def predictor(x):
        with amp_context(device):
            out = model(x).float()
            if tta:
                for mask in range(1, 8):
                    axes = [2 + d for d in range(3) if mask & (1 << d)]
                    out += model(x.flip(axes)).float().flip(axes)
                out /= 8
            return out

    rows = []
    for case in groups[rank]:
        t0 = time.monotonic()
        folder = cache / "cases" / case
        image, meta = load_case(folder, task)
        x = torch.from_numpy(image)[None]
        stitch = device
        if task.protocol == "ct" and device.type == "cuda":
            # the volume, the logits and the window counts with headroom; else stitch on the CPU
            if x.numel() * 4 * 5 * 2 + (8 << 30) > torch.cuda.mem_get_info(device)[0]:
                stitch = torch.device("cpu")
        x = x.to(stitch)
        logits = sliding_window_inference(x, (crop,) * 3, sw_batch, predictor, overlap=0.5, mode="gaussian",
                                          padding_mode="constant", cval=0.0, sw_device=device, device=stitch,
                                          progress=False)[0]
        row = {"case": case, "modality": meta.get("modality", task.protocol)}
        if task.protocol == "ct":
            target = np.load(folder / "native_label.npy")
            if logits.is_cuda:
                pred = native_prediction_torch(logits, meta)
                truth = torch.from_numpy(target).to(logits.device)
            else:
                pred, truth = native_prediction_scipy(logits.numpy(), meta), target
            row.update({name: dice(pred == c, truth == c, False) for c, name in enumerate(task.classes, start=1)})
            if save_predictions:
                import nibabel as nib
                dest = Path(log.root) / f"{split}_predictions"
                dest.mkdir(exist_ok=True)
                p = pred.cpu().numpy() if isinstance(pred, torch.Tensor) else pred
                nib.save(nib.Nifti1Image(p, np.asarray(meta["native_affine"])), dest / f"{case}.nii.gz")
        elif task.regions:
            if spacing == 2:
                logits = F.interpolate(logits[None], scale_factor=2, mode="trilinear", align_corners=False)[0]
            es = meta["eval_shape"]
            logits = logits[:, :es[0], :es[1], :es[2]]
            if tuple(logits.shape[1:]) != tuple(es):
                raise RuntimeError(f"{case}: logits {tuple(logits.shape)} vs evaluation grid {es}")
            pred = (logits > 0).cpu().numpy()
            target = np.load(folder / "eval_regions.npy").astype(bool)
            row.update({name: dice(pred[i], target[i], True) for i, name in enumerate(task.classes)})
        else:
            target = np.load(folder / "label.npy")
            logits = logits[:, :target.shape[0], :target.shape[1], :target.shape[2]]
            if tuple(logits.shape[1:]) != target.shape:
                raise RuntimeError(f"{case}: logits {tuple(logits.shape)} vs label {target.shape}")
            pred = logits.argmax(0).to(torch.uint8).cpu().numpy()
            row.update({name: dice(pred == c, target == c, True) for c, name in enumerate(task.classes, start=1)})
        row["seconds"] = time.monotonic() - t0
        rows.append(row)
        del x, logits
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows, group=eval_group)
        rows = sum(gathered, [])
    rows.sort(key=lambda r: r["case"])
    if sorted(r["case"] for r in rows) != sorted(cases):
        raise RuntimeError("evaluation omitted or duplicated cases")
    metrics = aggregate(rows, task.classes)
    if rank == 0:
        atomic_json(Path(log.root) / "evaluations" / f"{split}_step{step}.json",
                    {"step": step, "metrics": metrics, "cases": rows})
    log.event("evaluation_end", split=split, step=step, metrics=metrics)
    return metrics, rows
