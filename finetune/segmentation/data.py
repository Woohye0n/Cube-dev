"""Training crops and evaluation volumes of a segmentation cache (finetune/segmentation/prepare.py).

The case, crop and augmentation of a sample depend only on its global index (common.StepBatchSampler), so a run is the
same at any GPU count and resumes exactly. One crop in three is centred on a foreground voxel (ct protocol: of a class
drawn first). Augmentation: affine p 0.2 (rotation +-30 deg, scale +-30 %), mirroring per axis p 0.5, Gaussian noise
p 0.1, Gaussian blur p 0.2, brightness p 0.15, contrast p 0.15, gamma p 0.3 (per channel).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from monai.transforms import RandAffined
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

from finetune.common import scale_to_unit

from .tasks import Task


def crop_pad(array, start, size, fill=0):
    """The size^3 box of a 3D array at start (may lie partly outside: filled with fill)."""
    out = np.full((size,) * 3, fill, dtype=array.dtype)
    lo = np.maximum(start, 0)
    hi = np.minimum(np.asarray(start) + size, array.shape)
    src = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    dst = tuple(slice(int(a - s), int(b - s)) for a, b, s in zip(lo, hi, start))
    out[dst] = array[src]
    return out


def load_case(folder: Path, task: Task) -> tuple[np.ndarray, dict]:
    """The whole cached volume (C, ...) as the network sees it, and the case's meta."""
    meta = json.loads((folder / "meta.json").read_text())
    img = np.load(folder / "image.npy")
    if task.protocol == "ct":
        return img[None], meta
    raw = img.astype(np.float32) * np.asarray(meta["image_scale"], dtype=np.float32)[:, None, None, None]
    return scale_to_unit(raw, meta["percentiles"]), meta


class PatchDataset(Dataset):
    def __init__(self, cache, cases, crop: int, seed: int, length: int, task: Task, augment: bool = True,
                 fg_prob: float = 0.33):
        self.cache, self.cases, self.crop, self.seed = Path(cache), list(cases), int(crop), int(seed)
        self.length, self.task, self.augment, self.fg_prob = int(length), task, augment, fg_prob
        self.affine = RandAffined(keys=("image", "label"), spatial_size=(crop,) * 3, prob=0.2,
                                  rotate_range=(math.pi / 6,) * 3, scale_range=(0.3,) * 3,
                                  mode=("bilinear", "nearest"), padding_mode="zeros", cache_grid=True)

    def __len__(self):
        return self.length

    def foreground(self, root: Path, rng):
        if self.task.protocol == "ct":
            with np.load(root / "foreground.npz") as fg:
                available = [k for k in fg.files if len(fg[k])]
                if not available:
                    return None
                coords = fg[available[int(rng.integers(len(available)))]]
                return coords[int(rng.integers(len(coords)))]
        fg = np.load(root / "foreground.npy")
        return fg[int(rng.integers(len(fg)))].astype(int) if len(fg) else None

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(index)]))
        case = self.cases[int(rng.integers(len(self.cases)))]
        root = self.cache / "cases" / case
        ct = self.task.protocol == "ct"
        img = np.load(root / "image.npy", mmap_mode="r")
        img = img[None] if ct else img
        lab = np.load(root / ("regions.npy" if self.task.regions else "label.npy"), mmap_mode="r")
        start = [int(rng.integers(min(0, n - self.crop), max(0, n - self.crop) + 1)) for n in img.shape[1:]]
        if rng.random() < self.fg_prob:
            center = self.foreground(root, rng)
            if center is not None:
                start = (center - self.crop // 2).tolist()
        if ct:                                        # cached normalised: pad with 0
            x = crop_pad(img[0], start, self.crop).astype(np.float32)[None]
        else:                                         # raw units, padded before scaling
            meta = json.loads((root / "meta.json").read_text())
            scale = np.asarray(meta["image_scale"], dtype=np.float32)
            x = scale_to_unit(np.stack([crop_pad(np.asarray(img[c], dtype=np.float32) * scale[c], start, self.crop,
                                                 fill=self.task.pad_raw) for c in range(img.shape[0])]),
                              meta["percentiles"])
        if self.task.regions:
            y = np.stack([crop_pad(lab[c], start, self.crop, fill=0) for c in range(lab.shape[0])])
        else:
            y = crop_pad(np.asarray(lab), start, self.crop, fill=0)[None].astype(np.float32)
        if self.augment:
            self.affine.set_random_state(seed=int(rng.integers(2**32)))
            t = self.affine({"image": x, "label": y})
            x = np.asarray(t["image"])
            y = ((np.asarray(t["label"]) > 0.5).astype(np.uint8) if self.task.regions
                 else np.rint(np.asarray(t["label"])).astype(np.float32))
            for axis in range(1, 4):
                if rng.random() < 0.5:
                    x, y = np.flip(x, axis), np.flip(y, axis)
            if rng.random() < 0.1:
                x = x + rng.normal(0, rng.uniform(0, 0.1), x.shape).astype(np.float32)
            if rng.random() < 0.2:
                sigma = rng.uniform(0.5, 1.0)
                x = np.stack([gaussian_filter(xc, sigma=sigma) for xc in x])
            if rng.random() < 0.15:
                x = x * rng.uniform(0.75, 1.25)
            if rng.random() < 0.15:
                f = rng.uniform(0.75, 1.25)
                x = np.stack([np.clip((xc - xc.mean()) * f + xc.mean(), xc.min(), xc.max()) for xc in x])
            if rng.random() < 0.3:
                g = rng.uniform(0.7, 1.5)
                chans = []
                for xc in x:
                    mean, std, lo = xc.mean(), xc.std(), xc.min()
                    span = max(float(np.ptp(xc)), 1e-7)
                    xc = ((xc - lo) / span) ** g * span + lo
                    chans.append((xc - xc.mean()) / max(float(xc.std()), 1e-7) * std + mean)
                x = np.stack(chans)
        label = (torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)) if self.task.regions
                 else torch.from_numpy(np.ascontiguousarray(y[0], dtype=np.int64)))
        return {"image": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), "label": label, "case": case}
