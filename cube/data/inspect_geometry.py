"""Approximate geometry of the INSPECT CTPA volumes in datasets/npy256/ct/INSPECT (their NIfTI headers were dropped at
conversion): orientation LAS, in-plane spacing = PixelSpacing of the series whose slice count equals the volume's z
depth (datasets/INSPECT/series_zdepth.json; the thinnest slice on ties) on a 512 matrix, z extent = that series'
SliceThickness x depth, clamped to [Z_MIN, Z_MAX] mm; no matched series -> the medians below. Used by the Cube-VL
dataset (finetune/cube_vl/dataset.py) and the INSPECT classification cache (finetune/classification/prepare.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
META = REPO / "datasets/INSPECT/full"
ZDEPTH = REPO / "datasets/INSPECT/series_zdepth.json"
Z_MIN, Z_MAX, MATRIX = 200.0, 450.0, 512
PS_DEFAULT, ZEXT_DEFAULT = 0.703125, 306.0          # medians over the matched series


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def geometry(rows, z):
    """(in-plane mm, z extent mm, source) of a converted volume from its series_metadata rows and z depth."""
    hits = [r for r in rows if z is not None and num(r.get("num_slices")) == z]
    if not hits:
        return PS_DEFAULT, ZEXT_DEFAULT, "default"
    r = min(hits, key=lambda r: num(r.get("SliceThickness")) or 1e9)
    ps, th = num(r.get("PixelSpacing_0")), num(r.get("SliceThickness"))
    if not ps or not th:
        return ps or PS_DEFAULT, ZEXT_DEFAULT, "partial"
    ext = z * th
    return ps, float(np.clip(ext, Z_MIN, Z_MAX)), "series" if Z_MIN <= ext <= Z_MAX else "clamped"
