from typing import Optional

import torch


def make_sparse_slice_mask(
    vol: torch.Tensor,
    keep_every: int,
    offsets: int | torch.Tensor,
) -> torch.Tensor:
    if keep_every <= 0:
        raise ValueError(f"keep_every must be positive, got {keep_every}")
    if vol.ndim != 5:
        raise ValueError(f"Expected 5D tensor [B, C, D, H, W], got shape {tuple(vol.shape)}")

    b = vol.shape[0]
    if isinstance(offsets, int):
        offsets_tensor = torch.full((b,), int(offsets), device=vol.device, dtype=torch.long)
    else:
        offsets_tensor = offsets.to(device=vol.device, dtype=torch.long).view(-1)
        if offsets_tensor.numel() != b:
            raise ValueError(f"Expected {b} offsets, got {offsets_tensor.numel()}")

    mask = torch.zeros_like(vol)
    for i in range(b):
        offset = int(offsets_tensor[i].item()) % keep_every
        mask[i, :, offset::keep_every, :, :] = 1.0
    return mask


def sample_sparse_pattern(
    batch_size: int,
    keep_levels: tuple[int, ...],
    device: torch.device,
    keep_weights: Optional[tuple[float, ...]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    keep_tensor = torch.tensor(list(keep_levels), device=device, dtype=torch.long)
    if keep_weights is None:
        keep_idx = torch.randint(0, keep_tensor.numel(), (batch_size,), device=device)
    else:
        weight_tensor = torch.tensor(list(keep_weights), device=device, dtype=torch.float32)
        keep_idx = torch.multinomial(weight_tensor, num_samples=batch_size, replacement=True)
    keep_levels_per_sample = keep_tensor[keep_idx]
    offsets = torch.empty((batch_size,), device=device, dtype=torch.long)
    for keep_every in keep_levels:
        selector = keep_levels_per_sample == int(keep_every)
        if bool(selector.any().item()):
            offsets[selector] = torch.randint(
                0,
                int(keep_every),
                (int(selector.sum().item()),),
                device=device,
            )
    return keep_levels_per_sample, offsets


def build_sparse_observation_batch(
    dense_vol: torch.Tensor,
    keep_levels_per_sample: torch.Tensor,
    offsets: torch.Tensor,
    densify: bool = False,
    densify_mode: str = "nearest",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse z-slice observation for the slice-thickness task.

    ``mask`` (1 on observed z-slices, 0 elsewhere) is ALWAYS the punctured, full-grid pattern —
    downstream code (k-space data-consistency, conditioning, start-state) relies on it.

    ``observed`` can be built two ways:
      - densify=False (legacy): ``dense_vol * mask`` — a 0-PUNCTURED volume (~90% blank z-slices).
        This is a spatial out-of-distribution volume: a 3D model trained on full volumes collapses
        on it even though the kept slices are clean (see the dense-vs-punctured seg study). It also
        differs from real thick-slice acquisition, which yields a LOW-RESOLUTION dense volume, not
        a punctured one.
      - densify=True: keep only the observed z-slices, stack them into a dense low-z
        volume (no zeros), then upsample back to the original z-extent (nearest = staircase, no
        invented detail; trilinear = interpolated). This avoids the spatial-OOD collapse.
        Per-sample keep_every varies, so we densify each sample independently.

    NOT a physically faithful thick slice, despite what this docstring claimed until the clinical
    review said otherwise. Decimating z and interpolating back reproduces the SPACING of a thick-
    slice acquisition and nothing else: the kept slices are bit-identical to the source, so there
    is no partial-volume blur at boundaries and no 1/sqrt(N) noise reduction from averaging. A real
    thick slice integrates signal over the slice sensitivity profile (CT, trapezoidal) or the RF
    slice profile (MRI, Gaussian). That integration lives in ``slice_thickness_v2.py``, which is
    what the ``clinical_v2`` synthesis profile dispatches to; this v1 path still runs under the
    ``legacy`` profile, so the distinction is live, not historical.
    """
    if dense_vol.ndim != 5:
        raise ValueError(f"Expected 5D tensor [B, C, D, H, W], got shape {tuple(dense_vol.shape)}")
    if keep_levels_per_sample.numel() != dense_vol.shape[0]:
        raise ValueError(f"Expected {dense_vol.shape[0]} keep levels, got {keep_levels_per_sample.numel()}")
    if offsets.numel() != dense_vol.shape[0]:
        raise ValueError(f"Expected {dense_vol.shape[0]} offsets, got {offsets.numel()}")

    B, C, D, H, W = dense_vol.shape
    mask = torch.zeros_like(dense_vol)
    observed = torch.zeros_like(dense_vol)
    for i in range(B):
        keep_every = int(keep_levels_per_sample[i].item())
        offset = int(offsets[i].item()) % keep_every
        mask[i, :, offset::keep_every, :, :] = 1.0
        if densify and densify_mode not in ("nearest", "trilinear"):
            raise ValueError(f"legacy slice synthesis supports densify_mode nearest / trilinear, got "
                             f"{densify_mode!r} ('linear' is the clinical_v2 profile's)")
        if densify:
            kept = dense_vol[i : i + 1, :, offset::keep_every, :, :]  # [1,C,k,H,W]
            up = torch.nn.functional.interpolate(
                kept.float(), size=(D, H, W),
                mode=("nearest" if densify_mode == "nearest" else "trilinear"),
                align_corners=(None if densify_mode == "nearest" else False),
            ).to(dense_vol.dtype)
            observed[i] = up[0]
        else:
            observed[i] = dense_vol[i] * mask[i]
    return observed, mask


def build_random_sparse_observation(
    dense_vol: torch.Tensor,
    keep_levels: tuple[int, ...],
    keep_weights: Optional[tuple[float, ...]] = None,
    densify: bool = False,
    densify_mode: str = "nearest",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    keep_levels_per_sample, offsets = sample_sparse_pattern(
        batch_size=dense_vol.shape[0],
        keep_levels=keep_levels,
        device=dense_vol.device,
        keep_weights=keep_weights,
    )
    observed, mask = build_sparse_observation_batch(
        dense_vol, keep_levels_per_sample, offsets, densify=densify, densify_mode=densify_mode
    )
    return observed, mask, keep_levels_per_sample, offsets


def build_conditioned_start_state(
    observed: torch.Tensor,
    mask: torch.Tensor,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if noise is None:
        noise = torch.rand_like(observed)
    return observed + noise * (1.0 - mask)

