"""Apply every degradation task to one NIfTI volume and save mid-slice PNGs (clean / degraded / difference)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

import degradation as dg


def normalize_volume_01(vol: np.ndarray, floor: float = -1024.0) -> np.ndarray:
    """Floor at -1024 (out-of-field CT padding), clip to the 0.5 / 99.5 percentiles, scale to [0, 1]."""
    vol = vol.astype(np.float32, copy=False)
    finite = np.isfinite(vol)
    if not finite.any():
        return np.zeros_like(vol, dtype=np.float32)
    vol = np.maximum(vol, np.float32(floor))
    vals = vol[finite]
    lo, hi = float(np.percentile(vals, 0.5)), float(np.percentile(vals, 99.5))
    if hi <= lo:
        lo, hi = float(vals.min()), float(vals.max()) + 1e-6
    vol = (np.clip(vol, lo, hi) - lo) / (hi - lo + 1e-6)
    vol[~finite] = 0.0
    return vol.astype(np.float32, copy=False)


def load_grids(path: str, scan_size: int, spacing: float, size: int):
    """(the whole scan at [scan_size]^3 in its own axes, the model grid [size]^3 as (S, R, A), Gibbs native shape)."""
    import nibabel as nib

    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    scan = torch.from_numpy(normalize_volume_01(np.moveaxis(data, 2, 0)))[None, None]
    scan = F.interpolate(scan, size=(scan_size,) * 3, mode="trilinear", align_corners=False)[0, 0]
    can = nib.as_closest_canonical(img)
    cdata = np.asanyarray(can.dataobj)
    if cdata.ndim == 4:
        cdata = cdata[..., 0]
    zooms = [float(z) for z in can.header.get_zooms()[:3]]
    vol = torch.from_numpy(normalize_volume_01(np.moveaxis(cdata, 2, 0)))[None, None]
    new = [max(1, int(round(n * z / spacing))) for n, z in zip(vol.shape[2:], (zooms[2], zooms[0], zooms[1]))]
    vol = F.interpolate(vol, size=tuple(new), mode="trilinear", align_corners=False)[0, 0]
    out = torch.zeros((size,) * 3, dtype=vol.dtype)
    src, dst = [], []
    for n in vol.shape:
        if n >= size:
            a = (n - size) // 2
            src.append(slice(a, a + size)); dst.append(slice(0, size))
        else:
            a = (size - n) // 2
            src.append(slice(0, n)); dst.append(slice(a, a + n))
    out[tuple(dst)] = vol[tuple(src)]
    a_inv = np.linalg.inv(np.asarray(img.affine, dtype=np.float64)[:3, :3])
    native = [int(max(8, min(size, round(size * spacing * float(np.linalg.norm(a_inv @ np.asarray(e)))))))
              for e in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]
    return scan, out, native


def save_png(path: Path, clean: torch.Tensor, degraded: torch.Tensor, title: str, model_grid: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c, d = clean.float().cpu().numpy(), degraded.float().cpu().numpy()
    mids = [s // 2 for s in c.shape]
    views = [("axial" if model_grid else "axis 0", lambda v: v[mids[0]].T),
             ("coronal" if model_grid else "axis 2", lambda v: v[:, :, mids[2]]),
             ("sagittal" if model_grid else "axis 1", lambda v: v[:, mids[1], :])]
    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    for j, (name, cut) in enumerate(views):
        diff = cut(d) - cut(c)
        lim = max(float(np.abs(diff).max()), 1e-6)
        for i, (img, kw) in enumerate(((cut(c), dict(cmap="gray", vmin=0, vmax=1)),
                                       (cut(d), dict(cmap="gray", vmin=0, vmax=1)),
                                       (diff, dict(cmap="coolwarm", vmin=-lim, vmax=lim)))):
            axes[i, j].imshow(img, origin="lower", **kw)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[0, j].set_title(name)
    for i, label in enumerate(("clean", "degraded", "degraded - clean")):
        axes[i, 0].set_ylabel(label)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("volume", help="NIfTI file (.nii / .nii.gz)")
    ap.add_argument("--out", required=True, help="directory for the PNGs")
    ap.add_argument("--modality", choices=("ct", "mr"), required=True, help="the volume's modality")
    ap.add_argument("--sequence-type", default=None,
                    help="B0 / B1 acquisition family (epi | spgr_t1w | structural); default: from the path")
    ap.add_argument("--anatomy-jsonl", action="append", default=[],
                    help="CT anatomy record file(s) (.jsonl, one record per volume); needed for ct_metal")
    ap.add_argument("--anatomy-key", default=None, help="record key of this volume (default: the volume path)")
    ap.add_argument("--tasks", nargs="*", default=None, help="task names or ids (default: every task of the modality)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--scan-size", type=int, default=256, help="grid size of the whole-scan volume (CT tasks 4-6)")
    ap.add_argument("--spacing", type=float, default=2.0, help="model grid spacing in mm")
    ap.add_argument("--size", type=int, default=160, help="model grid size in voxels")
    args = ap.parse_args()

    torch.set_num_threads(int(args.threads))
    device = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    modality = args.modality
    sequence = args.sequence_type or ("ct" if modality == "ct" else dg.infer_sequence_type(args.volume))
    record = None
    if args.anatomy_jsonl:
        record = dg.AnatomyIndex(args.anatomy_jsonl).raw(args.anatomy_key or args.volume) or None
        if record is None:
            print(f"[example] no anatomy record for {args.anatomy_key or args.volume}: ct_metal is skipped")

    t0 = time.time()
    scan, model, native = load_grids(args.volume, args.scan_size, args.spacing, args.size)
    print(f"[example] {args.volume}: modality {modality}, sequence {sequence}, scan grid {tuple(scan.shape)}, "
          f"model grid {tuple(model.shape)}, native {native} [{time.time() - t0:.1f} s]")

    tasks = ([dg.task_id(t if not str(t).isdigit() else int(t)) for t in args.tasks] if args.tasks
             else dg.eligible_tasks(modality))
    for tid in tasks:
        spec = dg.TASKS[tid]
        if modality not in spec.modalities:
            print(f"[example] {spec.name}: applies to {'/'.join(spec.modalities)} only, skipped")
            continue
        if tid == dg.TASK_METAL_ARTIFACT and record is None:
            print(f"[example] {spec.name}: needs --anatomy-jsonl with this volume's record, skipped")
            continue
        clean = (scan if spec.grid == "scan" else model).to(device)
        t = time.time()
        degraded = dg.synthesize(clean, tid, modality=modality, sequence_type=sequence,
                                 anatomy=record if tid == dg.TASK_METAL_ARTIFACT else None,
                                 native_shape=native if tid == dg.TASK_GIBBS_RINGING else None, seed=args.seed)
        dt = time.time() - t
        change = float((degraded - clean).abs().mean())
        grid = f"scan grid {args.scan_size}^3" if spec.grid == "scan" else f"model grid {args.spacing:g} mm {args.size}^3"
        png = out_dir / f"{tid}_{spec.name}.png"
        save_png(png, clean, degraded, f"{spec.name} ({grid}), mean |change| {change:.4f}", spec.grid == "model")
        print(f"[example] {spec.name:16s} {grid:28s} mean|change| {change:.4f}  {dt:6.1f} s -> {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
