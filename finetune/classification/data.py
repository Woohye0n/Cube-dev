"""Volumes of a classification cache (finetune/classification/prepare.py), scaled to [0, 1] by their own p0.5 / p99.5.

Training order: global sample index i -> epoch i // n, slot i % n of that epoch's permutation (seeded by the epoch), so
every scan is seen once per epoch in an order that does not depend on the GPU count. Augmentation (RNG from the index):
affine p 0.5 (rotation +-10 deg, scale +-10 %, translation +-8 voxels, zero padding = background), a flip per axis of
the task's flip_axes p 0.5, then on the non-background voxels Gaussian noise p 0.1, contrast p 0.15 and gamma p 0.3.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from monai.transforms import RandAffine
from torch.utils.data import Dataset

from finetune.common import scale_to_unit


def load_volume(cache: Path, case: str) -> np.ndarray:
    folder = Path(cache) / "cases" / case
    meta = json.loads((folder / "meta.json").read_text())
    raw = np.load(folder / "image.npy").astype(np.float32) * np.float32(meta["image_scale"][0])   # (1, R, A, S)
    return scale_to_unit(raw, meta["percentiles"])


class TrainDataset(Dataset):
    def __init__(self, cache, cases, labels, seed: int, length: int, flip_axes=(0,)):
        self.cache, self.cases, self.labels = Path(cache), list(cases), dict(labels)
        self.seed, self.length, self.flip_axes = int(seed), int(length), tuple(flip_axes)
        self.affine = RandAffine(prob=0.5, rotate_range=(math.pi / 18,) * 3, scale_range=(0.1,) * 3,
                                 translate_range=(8,) * 3, mode="bilinear", padding_mode="zeros", cache_grid=True,
                                 spatial_size=None)

    def __len__(self):
        return self.length

    def case_of(self, index: int) -> str:
        epoch, slot = divmod(int(index), len(self.cases))
        perm = np.random.default_rng(np.random.SeedSequence([self.seed, 7, epoch])).permutation(len(self.cases))
        return self.cases[int(perm[slot])]

    def __getitem__(self, index):
        case = self.case_of(index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(index)]))
        x = load_volume(self.cache, case)
        self.affine.set_random_state(seed=int(rng.integers(2**32)))
        x = np.asarray(self.affine(x))
        for ax in self.flip_axes:
            if rng.random() < 0.5:
                x = np.flip(x, 1 + ax)
        head = np.broadcast_to(np.abs(x) > 1e-6, x.shape)
        if rng.random() < 0.1:
            x = x + head * rng.normal(0, rng.uniform(0, 0.1), x.shape).astype(np.float32)
        if rng.random() < 0.15:
            f = rng.uniform(0.75, 1.25)
            m = x[head].mean() if head.any() else 0.0
            x = np.where(head, (x - m) * f + m, x)
        if rng.random() < 0.3 and head.any():
            g = rng.uniform(0.7, 1.5)
            v = x[head]
            lo, span = float(v.min()), max(float(np.ptp(v)), 1e-7)
            mean, std = float(v.mean()), float(v.std())
            w = ((v - lo) / span) ** g * span + lo
            w = (w - w.mean()) / max(float(w.std()), 1e-7) * std + mean
            x = x.copy()
            x[head] = w
        return {"image": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                "label": int(self.labels[case]), "case": case}


class EvalDataset(Dataset):
    def __init__(self, cache, cases, labels):
        self.cache, self.cases, self.labels = Path(cache), list(cases), dict(labels)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        case = self.cases[i]
        return {"image": torch.from_numpy(np.ascontiguousarray(load_volume(self.cache, case))),
                "label": int(self.labels[case]), "case": case}
