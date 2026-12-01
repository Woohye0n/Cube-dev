"""SimMIM and SimCLR pre-training heads over the same Swin-UNETR encoder as ``SwinJEPA``.

These exist as controlled baselines for the JEPA encoder: same corpus, same backbone, same
schedule, only the self-supervised objective differs. No public 3D SimMIM/SimCLR weights exist
for this architecture (everything released upstream is 2D ImageNet), so they are pre-trained here
rather than downloaded.

Both classes deliberately mirror ``SwinJEPA``'s call surface -- ``forward(observed, target)``
returning a dict with ``loss``, plus ``momentum_at`` / ``update_target_encoder`` -- so
``cube/training/jepa_train.py``'s loop, checkpointing and resume logic are reused unchanged.
Neither objective uses an EMA teacher, so those two hooks are no-ops and ``target_encoder`` is
the *same module object* as ``context_encoder``. Saving both keys therefore writes identical
weights, and downstream ``init_encoder(init="jepa", jepa_encoder=...)`` works with either value.

Both objectives read the CLEAN volume (``target``). The degraded ``observed`` view is what JEPA
is about; feeding it here would make these "Cube-flavoured SimMIM/SimCLR" rather than the
published methods, and the whole point of the pair is to isolate the objective.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .swin_jepa import build_swin_encoder


def _encoder_kwargs(
    in_channels: int,
    feature_size: int,
    depths: Sequence[int],
    num_heads: Sequence[int],
    window_size: int | Sequence[int],
    patch_size: int,
    drop_path_rate: float,
    use_v2: bool,
    use_checkpoint: bool,
) -> dict:
    return dict(
        in_channels=in_channels,
        feature_size=feature_size,
        depths=depths,
        num_heads=num_heads,
        window_size=window_size,
        patch_size=patch_size,
        drop_path_rate=drop_path_rate,
        use_v2=use_v2,
        use_checkpoint=use_checkpoint,
    )


class _NoEMAMixin:
    """EMA hooks the JEPA training loop calls unconditionally; neither baseline has a teacher."""

    def momentum_at(self, progress: float) -> float:  # noqa: D401 - signature fixed by the loop
        return 0.0

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        return None


class SwinSimMIM(_NoEMAMixin, nn.Module):
    """SimMIM (Xie et al., CVPR22) on the 3D Swin encoder.

    Faithful to the paper's three design points: (1) masking is applied to the patch embedding
    with a learnable mask token, (2) the masked unit is LARGE -- a 32-voxel cube here, matching
    the paper's 32x32 image patches -- and (3) the decoder is a SINGLE linear layer on the final
    encoder stage predicting the raw voxels of its own stride-32 cell. The one-layer decoder is a
    claim of the paper, not an economy, so it is kept even though a conv decoder would be cheaper
    in parameters.

    Loss is L1 on masked voxels only.
    """

    def __init__(
        self,
        *,
        in_channels: int = 1,
        feature_size: int = 48,
        depths: Sequence[int] = (3, 3, 4, 4),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_size: int | Sequence[int] = 7,
        patch_size: int = 2,
        drop_path_rate: float = 0.2,
        use_v2: bool = True,
        use_checkpoint: bool = False,
        mask_ratio: float = 0.6,
        mask_voxel_block: int = 32,
    ) -> None:
        super().__init__()
        self.feature_size = int(feature_size)
        self.patch_size = int(patch_size)
        self.mask_ratio = float(mask_ratio)
        self.mask_voxel_block = int(mask_voxel_block)
        # SwinTransformer returns 5 scales; the last is stride patch_size * 2**4 = 32 at patch 2.
        self.encoder_stride = self.patch_size * (2 ** 4)
        if self.mask_voxel_block != self.encoder_stride:
            raise ValueError(
                f"mask_voxel_block ({self.mask_voxel_block}) must equal the encoder stride "
                f"({self.encoder_stride}): the one-layer decoder predicts exactly the voxels of "
                f"its own final-stage cell, so mask blocks and feature cells must coincide"
            )
        self.out_channels = int(in_channels)

        self.context_encoder = build_swin_encoder(
            **_encoder_kwargs(in_channels, feature_size, depths, num_heads, window_size,
                              patch_size, drop_path_rate, use_v2, use_checkpoint)
        )
        # Same object, not a copy: there is no teacher here, and aliasing keeps the checkpoint's
        # `context_encoder` / `target_encoder` entries consistent for downstream loaders.
        self.target_encoder = self.context_encoder

        self.mask_token = nn.Parameter(torch.zeros(1, self.feature_size, 1, 1, 1))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        deepest_channels = self.feature_size * (2 ** 4)
        voxels_per_cell = self.encoder_stride ** 3 * self.out_channels
        self.decoder = nn.Conv3d(deepest_channels, voxels_per_cell, kernel_size=1)

    # -- masking -------------------------------------------------------------------------
    def _sample_mask(self, shape: tuple[int, int, int, int], device: torch.device) -> torch.Tensor:
        """Boolean [B, d, h, w] mask on the *mask-block* grid (True = masked)."""
        b, d, h, w = shape
        n = d * h * w
        k = max(1, int(round(n * self.mask_ratio)))
        # One independent permutation per sample; a shared mask would let the model average the
        # objective over the batch and makes the effective task easier.
        noise = torch.rand(b, n, device=device)
        idx = noise.argsort(dim=1)[:, :k]
        flat = torch.zeros(b, n, dtype=torch.bool, device=device)
        flat.scatter_(1, idx, True)
        return flat.view(b, d, h, w)

    def forward(self, observed: torch.Tensor, target: torch.Tensor) -> dict:
        x = target  # SimMIM reconstructs the clean volume; `observed` is unused by design.
        b, c, D, H, W = x.shape
        blk = self.mask_voxel_block
        if D % blk or H % blk or W % blk:
            raise ValueError(f"input {(D, H, W)} must be divisible by mask_voxel_block={blk}")
        gd, gh, gw = D // blk, H // blk, W // blk

        mask = self._sample_mask((b, gd, gh, gw), x.device)                  # [B,gd,gh,gw]
        # Patch-embed grid is stride `patch_size`; a mask block spans blk/patch_size cells there.
        # SwinTransformer.forward expects [B, 1, d, h, w] with 1 = masked.
        r = blk // self.patch_size
        pe_mask = mask.repeat_interleave(r, 1).repeat_interleave(r, 2) \
                      .repeat_interleave(r, 3).unsqueeze(1)

        feats = self.context_encoder(x, normalize=True, mask=pe_mask, mask_token=self.mask_token)
        pred = self.decoder(feats[-1])                                        # [B, blk^3*c, gd,gh,gw]
        pred = pred.view(b, self.out_channels, blk, blk, blk, gd, gh, gw)
        pred = pred.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, self.out_channels, D, H, W)

        voxel_mask = mask.repeat_interleave(blk, 1).repeat_interleave(blk, 2) \
                         .repeat_interleave(blk, 3).unsqueeze(1)              # [B,1,D,H,W]
        diff = (pred - x).abs() * voxel_mask
        loss = diff.sum() / (voxel_mask.sum() * self.out_channels + 1e-6)
        return {"loss": loss, "mask_fraction": voxel_mask.float().mean().detach()}

    @torch.no_grad()
    def encode(self, volume: torch.Tensor, use_target: bool = True) -> list[torch.Tensor]:
        return self.context_encoder(volume, normalize=True)


class SwinSimCLR(_NoEMAMixin, nn.Module):
    """SimCLR (Chen et al., ICML20) on the 3D Swin encoder.

    Views are two independent random sub-crops of the clean volume with flips, 90-degree
    rotations and intensity jitter -- the 3D analogue of SimCLR's crop/colour pipeline. Cropping
    is also what makes the objective affordable: two full 256^3 forward passes per sample would
    double an already heavy step, whereas two 128^3 crops cost about the same as one full volume.

    NT-Xent over the batch, with negatives gathered across ranks: SimCLR's performance is known
    to track the negative count, so a per-rank-only denominator would understate it at the small
    per-rank batches this corpus runs at.
    """

    def __init__(
        self,
        *,
        in_channels: int = 1,
        feature_size: int = 48,
        depths: Sequence[int] = (3, 3, 4, 4),
        num_heads: Sequence[int] = (3, 6, 12, 24),
        window_size: int | Sequence[int] = 7,
        patch_size: int = 2,
        drop_path_rate: float = 0.2,
        use_v2: bool = True,
        use_checkpoint: bool = False,
        crop_size: int = 128,
        projection_dim: int = 128,
        projection_hidden: int = 768,
        temperature: float = 0.1,
        intensity_jitter: float = 0.2,
    ) -> None:
        super().__init__()
        self.feature_size = int(feature_size)
        self.crop_size = int(crop_size)
        self.temperature = float(temperature)
        self.intensity_jitter = float(intensity_jitter)

        self.context_encoder = build_swin_encoder(
            **_encoder_kwargs(in_channels, feature_size, depths, num_heads, window_size,
                              patch_size, drop_path_rate, use_v2, use_checkpoint)
        )
        self.target_encoder = self.context_encoder  # see module docstring

        deepest = self.feature_size * (2 ** 4)
        self.projector = nn.Sequential(
            nn.Linear(deepest, int(projection_hidden)),
            nn.BatchNorm1d(int(projection_hidden)),
            nn.ReLU(inplace=True),
            nn.Linear(int(projection_hidden), int(projection_dim)),
        )

    # -- view construction ---------------------------------------------------------------
    def _random_crop(self, x: torch.Tensor) -> torch.Tensor:
        b, c, D, H, W = x.shape
        s = min(self.crop_size, D, H, W)
        out = x.new_empty((b, c, s, s, s))
        for i in range(b):
            d0 = int(torch.randint(0, D - s + 1, (1,)).item())
            h0 = int(torch.randint(0, H - s + 1, (1,)).item())
            w0 = int(torch.randint(0, W - s + 1, (1,)).item())
            out[i] = x[i, :, d0:d0 + s, h0:h0 + s, w0:w0 + s]
        return out

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        v = self._random_crop(x)
        for axis in (2, 3, 4):
            if torch.rand(1).item() < 0.5:
                v = torch.flip(v, dims=[axis])
        k = int(torch.randint(0, 4, (1,)).item())
        if k:
            v = torch.rot90(v, k, dims=(3, 4))
        if self.intensity_jitter > 0:
            j = self.intensity_jitter
            scale = 1.0 + (torch.rand(v.shape[0], 1, 1, 1, 1, device=v.device) * 2 - 1) * j
            shift = (torch.rand(v.shape[0], 1, 1, 1, 1, device=v.device) * 2 - 1) * j
            v = (v * scale + shift).clamp_(0.0, 1.0)
        return v

    def _embed(self, v: torch.Tensor) -> torch.Tensor:
        feats = self.context_encoder(v, normalize=True)
        pooled = feats[-1].mean(dim=(2, 3, 4))          # global average pool -> [B, C]
        z = self.projector(pooled)
        return F.normalize(z, dim=1)

    @staticmethod
    def _gather(z: torch.Tensor) -> torch.Tensor:
        """All-gather that keeps this rank's slice differentiable.

        ``dist.all_gather`` detaches every tensor it produces, so writing the local slice back in
        is what lets gradients flow; the other ranks contribute negatives only, which is the
        standard SimCLR-in-DDP arrangement.
        """
        if not (dist.is_available() and dist.is_initialized()):
            return z
        world = dist.get_world_size()
        if world == 1:
            return z
        buf = [torch.zeros_like(z) for _ in range(world)]
        dist.all_gather(buf, z.contiguous())
        buf[dist.get_rank()] = z
        return torch.cat(buf, dim=0)

    def forward(self, observed: torch.Tensor, target: torch.Tensor) -> dict:
        x = target  # clean volume; `observed` unused by design (see module docstring)
        v1, v2 = self._augment(x), self._augment(x)
        z1, z2 = self._embed(v1), self._embed(v2)

        g1, g2 = self._gather(z1), self._gather(z2)
        n = z1.shape[0]
        rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
        offset = rank * n

        z = torch.cat([g1, g2], dim=0)                      # [2N, d]
        total = z.shape[0]
        sim = (z @ z.t()) / self.temperature
        # Out-of-place: `sim` carries grad, and masking the diagonal in place would mutate a
        # non-leaf autograd tensor. A view is never its own positive.
        sim = sim.masked_fill(torch.eye(total, dtype=torch.bool, device=z.device), float("-inf"))

        half = total // 2
        targets = torch.arange(total, device=z.device)
        targets = (targets + half) % total                  # i <-> i+N are the positive pairs

        # Only this rank's rows carry gradient; scoring all rows would double-count the loss
        # across ranks once DDP averages the gradients.
        rows = torch.cat([
            torch.arange(offset, offset + n, device=z.device),
            torch.arange(half + offset, half + offset + n, device=z.device),
        ])
        loss = F.cross_entropy(sim[rows], targets[rows])

        with torch.no_grad():
            acc = (sim[rows].argmax(dim=1) == targets[rows]).float().mean()
        return {"loss": loss, "nt_xent_acc": acc, "negatives": torch.tensor(float(total - 2))}

    @torch.no_grad()
    def encode(self, volume: torch.Tensor, use_target: bool = True) -> list[torch.Tensor]:
        return self.context_encoder(volume, normalize=True)
