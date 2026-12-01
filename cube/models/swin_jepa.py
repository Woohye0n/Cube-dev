"""Swin-UNETR based I-JEPA model for degradation-invariant 3D representation learning.

This adapts I-JEPA (https://github.com/facebookresearch/ijepa) to medical 3D
volumes. Instead of masking, the *degraded* volume is fed to the (online)
context encoder and the *clean* volume is fed to the EMA target encoder. A set
of lightweight per-scale predictors maps the context features onto the target
feature space, and the loss is the (scale-weighted) sum of per-scale smooth-L1
distances between predicted and (stop-gradient, layer-normed) target features.

The encoder is SwinUNETR's ``SwinTransformer`` backbone (``swinViT``), so the learned encoder drops into the
SwinUNETR segmentation / classification heads unchanged.
"""

from __future__ import annotations

import copy
import random
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.utils import ensure_tuple_rep

from .swin_unetr_v2 import SwinTransformer


def build_swin_encoder(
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
    spatial_dims: int = 3,
    attn_scale: str = "legacy",
    shift_mask: bool = False,
) -> SwinTransformer:
    """Construct the multi-scale Swin encoder used by both context/target towers."""
    return SwinTransformer(
        in_chans=int(in_channels),
        embed_dim=int(feature_size),
        window_size=ensure_tuple_rep(window_size, spatial_dims),
        patch_size=ensure_tuple_rep(patch_size, spatial_dims),
        depths=tuple(int(d) for d in depths),
        num_heads=tuple(int(h) for h in num_heads),
        drop_path_rate=float(drop_path_rate),
        use_checkpoint=bool(use_checkpoint),
        spatial_dims=spatial_dims,
        use_v2=bool(use_v2),
        adaln_cond_dim=None,  # JEPA encoder stays unconditioned (degradation-invariant).
        attn_scale=attn_scale,
        shift_mask=bool(shift_mask),
    )


class ScalePredictor(nn.Module):
    """Per-scale latent predictor: a 1x1x1 conv bottleneck (channels preserved).

    Predicts the clean-volume target feature from the degraded-volume context
    feature at the same scale and spatial location.
    """

    def __init__(self, channels: int, hidden_ratio: float = 1.0) -> None:
        super().__init__()
        hidden = max(int(channels * float(hidden_ratio)), 1)
        self.net = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=True),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SwinJEPA(nn.Module):
    """Joint-Embedding Predictive Architecture over a Swin-UNETR encoder.

    Multi-scale features produced by ``SwinTransformer.forward`` have channel
    dims ``feature_size * (1, 2, 4, 8, 16)`` for the five returned scales.
    """

    NUM_SCALES = 5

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
        predictor_hidden_ratio: float = 1.0,
        scale_weights: Sequence[float] | None = None,
        normalize_features: bool = True,
        ema_momentum_start: float = 0.996,
        ema_momentum_end: float = 1.0,
        mask_enabled: bool = True,
        mask_ratio: float = 0.5,
        mask_scale_min: float = 0.25,
        mask_scale_max: float = 0.5,
        mask_max_blocks: int = 24,
        loss_region: str = "masked",
        attn_scale: str = "legacy",
        shift_mask: bool = False,
        inv_weight: float = 0.0,
        inv_scales: Sequence[int] = (0, 1, 2),
        target_eval: bool = False,
    ) -> None:
        super().__init__()
        if loss_region not in ("masked", "all"):
            raise ValueError(f"loss_region must be 'masked' or 'all', got {loss_region!r}")
        # Encoder-level invariance (feasibility arm b, 2026-10-21): the JEPA loss only asks
        # predictor(context(degraded)) to match the clean target, so the predictor can absorb the
        # degradation and the encoder used downstream never has to map a degraded token onto its clean
        # feature. inv_weight > 0 adds, predictor-free, smooth-L1(context(degraded), target(clean)) on
        # the VISIBLE cells of the listed scales (no extra forward pass). 0 = off (every run before).
        self.inv_weight = float(inv_weight)
        self.inv_scales = tuple(int(s) for s in inv_scales)
        # target_eval (2026-10-21 review): keep the EMA target encoder in eval mode. It is a deepcopy of the
        # context encoder, so model.train() switched its stochastic depth (drop_path_rate up to 0.2) on, and
        # no_grad does not disable that: every training target -- and the invariance term's regression
        # target -- was a random draw while validation used the deterministic network. The teachers of
        # DINO / iBOT / DINOv2 / I-JEPA have no stochastic depth. False = every earlier run.
        self.target_eval = bool(target_eval)
        # "masked": the I-JEPA objective, error averaged over masked cells only (v4.1 and before).
        # "all" (v4.2): every cell, so the VISIBLE degraded tokens are also pulled onto the clean
        # target's features -- with masked-only loss nothing ever asks the encoder to map a visible
        # degraded token to its clean counterpart. The input is masked exactly as before.
        self.loss_region = loss_region
        self.feature_size = int(feature_size)
        self.patch_size = int(patch_size)
        self.normalize_features = bool(normalize_features)
        self.ema_momentum_start = float(ema_momentum_start)
        self.ema_momentum_end = float(ema_momentum_end)
        self.mask_ratio = float(mask_ratio)
        self.mask_enabled = bool(mask_enabled) and self.mask_ratio > 0.0
        self.mask_scale_min = float(mask_scale_min)
        self.mask_scale_max = float(mask_scale_max)
        self.mask_max_blocks = int(mask_max_blocks)

        encoder_kwargs = dict(
            in_channels=in_channels,
            feature_size=feature_size,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            patch_size=patch_size,
            drop_path_rate=drop_path_rate,
            use_v2=use_v2,
            use_checkpoint=use_checkpoint,
            # "standard" + shift_mask = the attention MONAI / Swin define (v4.3); the defaults are
            # the 1/head_dim scale and unmasked shifted windows every checkpoint up to v4.2 has.
            attn_scale=attn_scale,
            shift_mask=shift_mask,
        )
        # Online (context) encoder sees the degraded volume and is trained by SGD.
        self.context_encoder = build_swin_encoder(**encoder_kwargs)
        # Target encoder sees the clean volume; updated only via EMA (no grad).
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # Single learnable mask token in patch-embedding space (dim = embed_dim),
        # broadcast to every masked grid cell of the context encoder's x0 features.
        if self.mask_enabled:
            self.mask_token = nn.Parameter(torch.zeros(1, self.feature_size, 1, 1, 1))
            nn.init.trunc_normal_(self.mask_token, std=0.02)
        else:
            self.register_parameter("mask_token", None)

        self.scale_channels = tuple(self.feature_size * (2 ** i) for i in range(self.NUM_SCALES))
        self.predictors = nn.ModuleList(
            ScalePredictor(c, hidden_ratio=predictor_hidden_ratio) for c in self.scale_channels
        )

        if scale_weights is None:
            weights = [1.0] * self.NUM_SCALES
        else:
            weights = [float(w) for w in scale_weights]
            if len(weights) != self.NUM_SCALES:
                raise ValueError(
                    f"scale_weights must have {self.NUM_SCALES} entries, got {len(weights)}"
                )
        self.register_buffer("scale_weights", torch.tensor(weights, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def train(self, mode: bool = True) -> "SwinJEPA":
        super().train(mode)
        if getattr(self, "target_eval", False):
            self.target_encoder.eval()
        return self

    def _sync_target_from_context(self) -> None:
        for tgt, src in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            tgt.data.copy_(src.data)
        for tgt, src in zip(self.target_encoder.buffers(), self.context_encoder.buffers()):
            tgt.data.copy_(src.data)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        """EMA update: target = m * target + (1 - m) * context."""
        m = float(momentum)
        for tgt, src in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            tgt.data.mul_(m).add_(src.detach().data, alpha=1.0 - m)
        # Keep normalization buffers in sync (hard copy; they are not EMA-tracked).
        for tgt, src in zip(self.target_encoder.buffers(), self.context_encoder.buffers()):
            tgt.data.copy_(src.data)

    def momentum_at(self, progress: float) -> float:
        """Linear EMA momentum schedule over training progress in [0, 1]."""
        progress = max(0.0, min(1.0, float(progress)))
        return self.ema_momentum_start + progress * (self.ema_momentum_end - self.ema_momentum_start)

    @torch.no_grad()
    def _sample_block_mask(
        self,
        batch_size: int,
        grid_shape: tuple[int, int, int],
        device: torch.device,
    ) -> torch.Tensor:
        """Sample a multi-block 3D mask at the patch_embed grid resolution.

        Following I-JEPA's multi-block strategy (large contiguous blocks rather
        than scattered patches), random 3D boxes are added until the masked
        fraction reaches ``mask_ratio`` (capped at ``mask_max_blocks`` boxes, so
        the 3D cube-law cannot starve coverage). Returns ``[B, 1, d, h, w]`` with
        1 = masked.
        """
        # Built on the host: the block loop is inherently sequential, and drawing the box
        # coordinates / coverage from CUDA tensors made it ~850 GPU->CPU .item() syncs per step
        # (~0.4 s of dead GPU time), because every sync drains the pending kernel queue.
        # Same sampling distribution, one H2D copy at the end.
        d, h, w = grid_shape
        dims = (d, h, w)
        mask_np = np.zeros((batch_size, 1, d, h, w), dtype=np.uint8)
        n_voxels = float(d * h * w)
        for b in range(batch_size):
            blocks = 0
            plane = mask_np[b, 0]
            while np.count_nonzero(plane) / n_voxels < self.mask_ratio and blocks < self.mask_max_blocks:
                sizes = []
                starts = []
                for dim in dims:
                    frac = random.uniform(self.mask_scale_min, self.mask_scale_max)
                    size = max(1, min(dim, int(round(dim * frac))))
                    start = random.randint(0, dim - size)
                    sizes.append(size)
                    starts.append(start)
                plane[
                    starts[0]: starts[0] + sizes[0],
                    starts[1]: starts[1] + sizes[1],
                    starts[2]: starts[2] + sizes[2],
                ] = 1
                blocks += 1
        return torch.from_numpy(mask_np).to(device=device, dtype=torch.float32, non_blocking=True)

    def forward(
        self,
        degraded: torch.Tensor,
        clean: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute per-scale and total JEPA loss.

        Args:
            degraded: [B, 1, D, H, W] degraded (observed) volume → context encoder.
            clean: [B, 1, D, H, W] clean (target) volume → target encoder.

        When masking is enabled, the context encoder additionally has random 3D
        blocks replaced by the mask token (in patch-embedding space) and the loss
        is restricted to the masked regions at every scale -- unless
        ``loss_region == "all"``, which averages over every cell instead.

        Returns:
            dict with ``loss`` (scalar) and ``loss_scale_{i}`` per-scale scalars; with
            ``loss_region == "all"`` and masking on, also ``loss_masked`` / ``loss_visible``
            (detached, scale-weighted like ``loss``), the first comparable to a masked-only run.
        """
        mask0: torch.Tensor | None = None
        if self.mask_enabled and self.mask_token is not None:
            grid_shape = tuple(int(s) // self.patch_size for s in degraded.shape[2:])
            mask0 = self._sample_block_mask(degraded.shape[0], grid_shape, degraded.device)

        context_feats = self.context_encoder(
            degraded, self.normalize_features, mask=mask0, mask_token=self.mask_token
        )
        with torch.no_grad():
            target_feats = self.target_encoder(clean, self.normalize_features)

        weights = self.scale_weights.to(device=degraded.device)
        weight_sum = float(weights.sum().item()) or 1.0

        total = degraded.new_zeros(())
        split = mask0 is not None and self.loss_region == "all"
        masked_total = degraded.new_zeros(())
        visible_total = degraded.new_zeros(())
        per_scale: dict[str, torch.Tensor] = {}
        for i, predictor in enumerate(self.predictors):
            pred = predictor(context_feats[i])
            target = target_feats[i].detach()
            if mask0 is not None:
                # Downsample the mask to this scale; a pooled cell counts as masked
                # if it overlaps any masked voxel (max-pool), then average the
                # smooth-L1 error over masked cells only.
                mi = F.adaptive_max_pool3d(mask0, output_size=pred.shape[2:])
                elementwise = F.smooth_l1_loss(pred, target, reduction="none")
                denom = mi.sum() * pred.shape[1] + 1e-6
                scale_loss = (elementwise * mi).sum() / denom
                if split:
                    # Same masked input, but the loss is the mean over EVERY cell.
                    vis = 1.0 - mi
                    visible = (elementwise * vis).sum() / (vis.sum() * pred.shape[1] + 1e-6)
                    masked_total = masked_total + weights[i] * scale_loss.detach()
                    visible_total = visible_total + weights[i] * visible.detach()
                    scale_loss = elementwise.mean()
            else:
                scale_loss = F.smooth_l1_loss(pred, target)
            per_scale[f"loss_scale_{i}"] = scale_loss.detach()
            total = total + weights[i] * scale_loss

        out: dict[str, torch.Tensor] = {"loss": total / weight_sum}
        out.update(per_scale)
        if split:
            out["loss_masked"] = masked_total / weight_sum
            out["loss_visible"] = visible_total / weight_sum
        if self.inv_weight > 0.0 and self.inv_scales:
            inv_total = degraded.new_zeros(())
            for i in self.inv_scales:
                ctx = context_feats[i]
                tgt = target_feats[i].detach()
                elementwise = F.smooth_l1_loss(ctx, tgt, reduction="none")
                if mask0 is not None:
                    vis = 1.0 - F.adaptive_max_pool3d(mask0, output_size=ctx.shape[2:])
                    inv_total = inv_total + (elementwise * vis).sum() / (vis.sum() * ctx.shape[1] + 1e-6)
                else:
                    inv_total = inv_total + elementwise.mean()
            inv_loss = inv_total / len(self.inv_scales)
            out["loss_jepa"] = out["loss"].detach()      # the objective every earlier run logged
            out["loss_inv"] = inv_loss.detach()
            out["loss"] = out["loss"] + self.inv_weight * inv_loss
        return out

    @torch.no_grad()
    def encode(self, volume: torch.Tensor, use_target: bool = True) -> list[torch.Tensor]:
        """Extract multi-scale representations for downstream use."""
        encoder = self.target_encoder if use_target else self.context_encoder
        return encoder(volume, self.normalize_features)


__all__ = ["SwinJEPA", "ScalePredictor", "build_swin_encoder"]
