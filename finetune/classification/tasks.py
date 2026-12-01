"""The classification tasks: whole-volume (or nodule-centred) 2 mm RAS inputs in a fixed box, Cube's per-scan p0.5 /
p99.5 scaling, the schedule each was trained with (global batch 16), and the flips used for augmentation and TTA
(axes of (R, A, S))."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    classes: tuple
    size: int                   # the cached box, voxels per side at 2 mm
    flip_axes: tuple
    steps: int
    warmup: int
    modality: str


TASKS = {t.name: t for t in (
    # ADNI baseline T1 (one scan per subject, subject-level split 1,124 / 125 / 307), 100 epochs
    Task("adni", ("CN", "MCI", "AD"), 128, (0,), 7025, 702, "mr"),
    # the CN and AD scans of the same split
    Task("adni_cn_ad", ("CN", "AD"), 128, (0,), 3288, 329, "mr"),
    # Clean-CC-CCII (HKBU split), 40 epochs; the slice order of the source is unknown, so S is flipped too
    Task("ccii", ("Normal", "CP", "NCP"), 160, (0, 2), 5988, 599, "ct"),
    # INSPECT CTPA, pulmonary embolism from the impression (official patient-disjoint split), 10 epochs
    Task("inspect", ("no_PE", "PE"), 160, (0,), 11829, 1183, "ct"),
    # LIDC-IDRI nodule malignancy (>= 3 readers, median rating < 3 / > 3), 64^3 box on the nodule, 100 epochs
    Task("lidc", ("benign", "malignant"), 64, (0, 1, 2), 3875, 388, "ct"),
)}


def cache_dir(task: Task):
    from finetune.common import REPO
    return REPO / "finetune/data/cache" / f"{task.name}_2mm"
