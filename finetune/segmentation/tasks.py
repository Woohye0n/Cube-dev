"""The segmentation tasks: classes, cache protocol, evaluation and the raw data each cache is built from.

Two cache protocols:
  mri  RAS (nibabel as_closest_canonical) resampled to an isotropic grid; raw intensities stored as float16 / a per-scan
       scale, scaled at load time by the per-scan p0.5 / p99.5 to [0, 1] (Cube's pretraining normalisation); the
       encoder sees the pretraining axis order (S, R, A); Dice on the cached grid (BraTS: on its 1 mm grid). CT tasks
       of this family (AMOS, BTCV, MM-WHS CT) use the same per-scan scaling.
  ct   the MSD CT tasks: RAS at 2 mm, clipped to the training-foreground p0.5 / p99.5 and z-scored with the
       training-foreground mean / std (nnU-Net's CT normalisation), the RAS array fed to the encoder as is; Dice on the
       native CT grid after trilinear resampling of the logits.
Every task trains with the same recipe (common.GLOBAL_BATCH = 16 crops of 160^3, AdamW, 18,750 updates); validation is
scored at every evaluation, the test once at the end on the validation-best checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PAD_RAW = -1e30   # below every percentile: padding becomes the scan's minimum after scaling


@dataclass(frozen=True)
class Task:
    name: str
    classes: tuple                      # foreground classes (labels 1..K) or, with regions, the region names
    protocol: str = "mri"
    spacing: float = 1.0                # default cache spacing in mm
    spacings: tuple = (1.0, 2.0)
    regions: bool = False               # sigmoid outputs, one per region (BraTS)
    channels: int = 1
    pad_raw: float = PAD_RAW            # raw value of crop padding (mri protocol)
    val_tta: bool = False               # 8-way mirror TTA at validation (test always uses it)
    eval_every: int = 0                 # evaluations at the 10 tenths, plus every multiple of this
    sw_batch: int = 4
    source: dict = field(default_factory=dict)


AMOS = ("spleen", "right_kidney", "left_kidney", "gall_bladder", "esophagus", "liver", "stomach", "aorta", "postcava",
        "pancreas", "right_adrenal_gland", "left_adrenal_gland", "duodenum", "bladder", "prostate_uterus")
BTCV = ("spleen", "right_kidney", "left_kidney", "gallbladder", "esophagus", "liver", "stomach", "aorta",
        "inferior_vena_cava", "portal_splenic_vein", "pancreas", "right_adrenal_gland", "left_adrenal_gland")
MMWHS = ("myocardium_lv", "left_atrium", "left_ventricle", "right_atrium", "right_ventricle", "ascending_aorta",
         "pulmonary_artery")
MSD = "datasets/downstream_tasks/MSD"

TASKS = {t.name: t for t in (
    # BraTS 2021: flair / t1ce / t1 / t2, regions TC = {1, 4}, WT = {1, 2, 4}, ET = {4}; 900 train / 100 val (seeded
    # from the 1,000-case training manifest) / 251 test
    Task("brats21", ("TC", "WT", "ET"), regions=True, channels=4, pad_raw=0.0, source={"kind": "brats"}),
    # one model for the CT and the MR scans (32 / 4 / 4, half CT, half MR); Dice also per modality
    Task("mmwhs", MMWHS, source={"kind": "manifest", "manifest": "mmwhs"}),
    Task("hippocampus", ("anterior", "posterior"), source={"kind": "manifest", "manifest": "msd_hippocampus"}),
    Task("heart", ("left_atrium",), source={"kind": "manifest", "manifest": "msd_heart"}),
    Task("amos", AMOS, spacing=2.0, source={"kind": "manifest", "manifest": "amos"}),
    Task("btcv", BTCV, spacing=2.0, source={"kind": "manifest", "manifest": "btcv"}),
    # ROOD-MRI hippocampus (ADNI part): 96 train / 11 val subjects, test = Clean_0 (28); the 55 degraded test sets
    # (11 transforms x 5 severities) are scored by finetune.segmentation.rood
    Task("rood", ("hippocampus",), spacings=(1.0,), source={"kind": "rood", "root": "datasets/ROOD-MRI/data/adni_hp_ood"}),
    # MSD CT tasks on the native grid; LiTS and Lung evaluate every 500 updates as well
    Task("lits", ("liver", "tumor"), protocol="ct", spacing=2.0, val_tta=True, eval_every=500,
         source={"kind": "msd_ct", "raw": f"{MSD}/Task03_Liver", "labels": (0, 1, 2)}),
    Task("lung", ("tumor",), protocol="ct", spacing=2.0, val_tta=True, eval_every=500,
         source={"kind": "msd_ct", "raw": f"{MSD}/Task06_Lung", "labels": (0, 1)}),
    Task("hvs", ("vessel", "tumor"), protocol="ct", spacing=2.0, val_tta=True, sw_batch=8,
         source={"kind": "msd_ct", "raw": f"{MSD}/Task08_HepaticVessel", "labels": (0, 1, 2)}),
)}


def cache_dir(task: Task, spacing: float):
    from finetune.common import REPO
    return REPO / "finetune/data/cache" / f"{task.name}_{spacing:g}mm"
