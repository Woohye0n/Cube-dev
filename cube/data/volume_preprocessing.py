from pathlib import Path
from typing import Any, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F


def is_nifti_path(path: str | Path) -> bool:
    name = Path(path).name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz") or name.endswith(".nii.zst")


def is_npy_path(path: str | Path) -> bool:
    name = str(path).lower()
    return name.endswith(".npy") or name.endswith(".npy.zst")


def resolve_npy_path(path: str | Path) -> Path:
    """The .npy a manifest names, or its .npy.zst replacement if the raw file is gone.

    Compressing the corpus rewrites `x.npy` as `x.npy.zst` (cube/data/npy_zst.py). Manifests
    keep naming the .npy so that a half-converted corpus stays readable from ONE manifest and no
    rewrite has to be coordinated with a running job — the loader just falls back."""
    p = Path(path)
    if p.exists():
        return p
    z = p.with_name(p.name + ".zst")
    if z.exists():
        return z
    return p          # let the caller raise the normal FileNotFoundError


def _map_dim_to_multiple(
    size: int,
    multiple: int,
    max_size: int,
    min_size: int,
) -> int:
    size = int(size)
    multiple = int(multiple)
    max_size = int(max_size)
    min_size = int(min_size)
    if size <= 0:
        raise ValueError(f"Expected a positive spatial size, got {size}")
    if multiple <= 0:
        raise ValueError(f"Expected a positive size multiple, got {multiple}")
    if max_size <= 0:
        raise ValueError(f"Expected a positive max spatial size, got {max_size}")
    if min_size <= 0:
        raise ValueError(f"Expected a positive min spatial size, got {min_size}")
    if max_size % multiple != 0:
        raise ValueError(
            f"adaptive max size must be divisible by adaptive size multiple: "
            f"max_size={max_size}, multiple={multiple}"
        )
    if min_size % multiple != 0:
        raise ValueError(
            f"adaptive min size must be divisible by adaptive size multiple: "
            f"min_size={min_size}, multiple={multiple}"
        )
    if min_size > max_size:
        raise ValueError(f"adaptive min size must be <= max size: min={min_size}, max={max_size}")
    rounded = int(((size + multiple - 1) // multiple) * multiple)
    rounded = max(min_size, rounded)
    return min(max_size, rounded)


def resolve_volume_input_size(
    orig_shape_dhw: Tuple[int, int, int],
    input_size: Optional[Tuple[int, int, int]] = None,
    adaptive_input_size: bool = False,
    adaptive_size_multiple: int = 32,
    adaptive_max_size: Optional[Tuple[int, int, int]] = None,
    adaptive_min_size: Optional[Tuple[int, int, int]] = None,
) -> Tuple[int, int, int]:
    if len(orig_shape_dhw) != 3:
        raise ValueError(f"Expected a 3D DHW shape, got {orig_shape_dhw}")
    if adaptive_input_size:
        if adaptive_max_size is None:
            raise ValueError("adaptive_max_size must be provided when adaptive_input_size=True")
        if len(adaptive_max_size) != 3:
            raise ValueError(f"Expected adaptive_max_size to have 3 dims, got {adaptive_max_size}")
        if adaptive_min_size is None:
            raise ValueError("adaptive_min_size must be provided when adaptive_input_size=True")
        if len(adaptive_min_size) != 3:
            raise ValueError(f"Expected adaptive_min_size to have 3 dims, got {adaptive_min_size}")
        return tuple(
            _map_dim_to_multiple(orig_dim, adaptive_size_multiple, max_dim, min_dim)
            for orig_dim, max_dim, min_dim in zip(orig_shape_dhw, adaptive_max_size, adaptive_min_size)
        )

    if input_size is None:
        raise ValueError("input_size must be provided when adaptive_input_size=False")
    if len(input_size) != 3:
        raise ValueError(f"Expected input_size to have 3 dims, got {input_size}")
    return tuple(int(v) for v in input_size)


def resolve_nifti_path(path: str | Path) -> Path:
    """The .nii.gz a manifest names, or its .nii.zst replacement if the gz is gone.

    Same contract as resolve_npy_path: compressing the corpus rewrites `x.nii.gz` as `x.nii.zst`
    (cube/data/nii_zst.py) but manifests keep naming the .nii.gz, so a half-converted corpus
    stays readable and no manifest rewrite has to be coordinated with a running job."""
    p = Path(path)
    if p.exists():
        return p
    name = p.name
    if name.endswith(".nii.gz"):
        z = p.with_name(name[: -len(".nii.gz")] + ".nii.zst")
        if z.exists():
            return z
    return p


def load_nifti_volume_dhw(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    path = resolve_nifti_path(path)
    if str(path).endswith(".nii.zst"):
        from .nii_zst import load_nii_zst
        img = load_nii_zst(path)
    else:
        img = nib.load(str(path), keep_file_open=False)
    vol = np.asanyarray(img.dataobj)
    if vol.ndim == 4:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D (or 4D with channel), got {vol.shape}")

    orig_shape_xyz = tuple(int(s) for s in vol.shape)
    vol = np.moveaxis(vol, 2, 0).astype(np.float32, copy=False)
    meta: dict[str, Any] = {
        "orig_shape_xyz": orig_shape_xyz,
        "orig_shape_dhw": tuple(int(s) for s in vol.shape),
        "affine": img.affine.copy(),
        "header": img.header.copy(),
    }
    return vol, meta


def load_preprocessed_npy_volume(
    path: str | Path,
    input_size: Optional[Tuple[int, int, int]] = None,
    adaptive_input_size: bool = False,
    adaptive_size_multiple: int = 32,
    adaptive_max_size: Optional[Tuple[int, int, int]] = None,
    adaptive_min_size: Optional[Tuple[int, int, int]] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    path = resolve_npy_path(path)
    if path.name.endswith(".npy.zst"):
        from .npy_zst import load_npy_zst
        array = load_npy_zst(path)
    else:
        with path.open("rb") as f:
            array = np.load(f, allow_pickle=False)

    if array.dtype == np.uint16:
        x = uint16_numpy_to_bfloat16_tensor(array).float()
        source_dtype = "uint16_raw_bfloat16_bits"
    else:
        x = torch.from_numpy(np.ascontiguousarray(array)).float()
        source_dtype = str(array.dtype)

    if x.ndim == 3:
        x = x.unsqueeze(0)
    elif x.ndim != 4:
        raise ValueError(f"Expected 3D or 4D preprocessed .npy volume, got shape {tuple(x.shape)}")

    orig_shape_dhw = tuple(int(v) for v in x.shape[-3:])
    resolved_input_size = resolve_volume_input_size(
        orig_shape_dhw,
        input_size=input_size,
        adaptive_input_size=adaptive_input_size,
        adaptive_size_multiple=adaptive_size_multiple,
        adaptive_max_size=adaptive_max_size,
        adaptive_min_size=adaptive_min_size,
    )
    meta: dict[str, Any] = {
        "orig_shape_dhw": orig_shape_dhw,
        "input_size_dhw": resolved_input_size,
        "adaptive_input_size": bool(adaptive_input_size),
        "source_format": "npy",
        "source_dtype": source_dtype,
    }
    x = x.unsqueeze(0).contiguous()
    if tuple(int(v) for v in x.shape[-3:]) != resolved_input_size:
        x = F.interpolate(x, size=resolved_input_size, mode="trilinear", align_corners=False)
    return x, meta


def normalize_volume_01(
    vol: np.ndarray,
    percentile_low: float = 0.5,
    percentile_high: float = 99.5,
    eps: float = 1e-6,
    floor: float | None = -1024.0,
) -> tuple[np.ndarray, float, float]:
    """Percentile clip to [0,1].

    ``floor`` guards against out-of-field padding. CT reconstructions outside the scanner FOV are
    written as -2048 or -3024 HU, well below air's -1024, and when enough of the volume carries it
    the 0.5th percentile lands there. The normalisation range then stretches ~2.6x (1450 -> 3807 HU
    on Merlin), which pushes actual tissue into [0.53, 1.0] — and bfloat16 spends only 128 steps on
    [0.5, 1) because its precision is exponentially distributed. Measured on Merlin: 2,615 distinct
    HU values collapse to 123 after the bf16 cast, versus 566 for an otherwise identical volume
    whose minimum is -1024. 65% of Merlin, 23% of INSPECT and 15% of CT-RATE volumes were affected.

    Clipping at air first is also the physically correct thing to do: nothing is less dense than
    vacuum, so values below -1024 carry no anatomy. Pass ``floor=None`` for non-CT inputs whose
    intensities are not in Hounsfield units — MRI is unsigned, so the floor never binds there, but
    an explicit None documents the intent.
    """
    vol = vol.astype(np.float32, copy=False)
    finite = np.isfinite(vol)
    if not finite.any():
        return np.zeros_like(vol, dtype=np.float32), 0.0, 1.0

    if floor is not None:
        # only bites when the volume actually goes below the floor, so MRI and already-clipped
        # corpora (AbdomenAtlas3) are untouched
        vol = np.maximum(vol, np.float32(floor))
    vals = vol[finite]
    lo = float(np.percentile(vals, percentile_low))
    hi = float(np.percentile(vals, percentile_high))
    if hi <= lo:
        lo = float(vals.min())
        hi = float(vals.max()) + float(eps)

    vol = np.clip(vol, lo, hi)
    vol = (vol - lo) / (hi - lo + eps)
    vol[~finite] = 0.0
    return vol.astype(np.float32, copy=False), lo, hi


def volume_to_tensor(
    vol: np.ndarray,
    input_size: Tuple[int, int, int],
) -> torch.Tensor:
    x = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0).float()
    return F.interpolate(x, size=input_size, mode="trilinear", align_corners=False)


def load_and_preprocess_volume(
    path: str | Path,
    input_size: Optional[Tuple[int, int, int]] = None,
    adaptive_input_size: bool = False,
    adaptive_size_multiple: int = 32,
    adaptive_max_size: Optional[Tuple[int, int, int]] = None,
    adaptive_min_size: Optional[Tuple[int, int, int]] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if is_npy_path(path):
        return load_preprocessed_npy_volume(
            path,
            input_size=input_size,
            adaptive_input_size=adaptive_input_size,
            adaptive_size_multiple=adaptive_size_multiple,
            adaptive_max_size=adaptive_max_size,
            adaptive_min_size=adaptive_min_size,
        )
    if not is_nifti_path(path):
        raise ValueError(f"Unsupported volume file type: {path}")
    vol, meta = load_nifti_volume_dhw(path)
    vol, norm_lo, norm_hi = normalize_volume_01(vol)
    meta["norm_lo"] = norm_lo
    meta["norm_hi"] = norm_hi
    resolved_input_size = resolve_volume_input_size(
        meta["orig_shape_dhw"],
        input_size=input_size,
        adaptive_input_size=adaptive_input_size,
        adaptive_size_multiple=adaptive_size_multiple,
        adaptive_max_size=adaptive_max_size,
        adaptive_min_size=adaptive_min_size,
    )
    meta["input_size_dhw"] = resolved_input_size
    meta["adaptive_input_size"] = bool(adaptive_input_size)
    x = volume_to_tensor(vol, resolved_input_size)
    return x, meta


def bfloat16_tensor_to_uint16_numpy(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().cpu().contiguous().to(torch.bfloat16)
    return tensor.view(torch.uint16).numpy()


def uint16_numpy_to_bfloat16_tensor(array: np.ndarray) -> torch.Tensor:
    if array.dtype != np.uint16:
        raise TypeError(f"Expected a uint16 array that stores bfloat16 raw bits, got {array.dtype}")
    return torch.from_numpy(np.ascontiguousarray(array)).view(torch.bfloat16)


def save_bfloat16_npy(
    tensor: torch.Tensor,
    path: str | Path,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = bfloat16_tensor_to_uint16_numpy(tensor)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with tmp_path.open("wb") as f:
        np.save(f, encoded, allow_pickle=False)
    tmp_path.replace(output_path)


def load_bfloat16_npy(path: str | Path) -> torch.Tensor:
    path = resolve_npy_path(path)
    if path.name.endswith(".npy.zst"):
        from .npy_zst import load_npy_zst
        array = load_npy_zst(path)
    else:
        with path.open("rb") as f:
            array = np.load(f, allow_pickle=False)
    return uint16_numpy_to_bfloat16_tensor(array)
