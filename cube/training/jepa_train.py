"""I-JEPA training for degradation-invariant 3D medical representations.

The online (context) encoder receives a synthetically *degraded* volume and the
EMA target encoder receives the *clean* volume. Per-scale predictors map context
features onto the target feature space; the loss is the scale-weighted sum of
per-scale smooth-L1 distances (see ``cube/models/swin_jepa.py``).

Degradation is produced by the same task pipeline as flow-matching training
(``prepare_reconstruction_task_batch``), so the encoder is trained to be
invariant to slice-thickness / motion / B0 / B1 / metal / low-dose corruptions.
"""

import warnings

warnings.filterwarnings(
    "ignore",
    message=(
        r"The cuda\.cudart module is deprecated and will be removed in a future release, "
        r"please switch to use the cuda\.bindings\.runtime module instead\."
    ),
    category=FutureWarning,
)

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler
from tqdm import tqdm

from cube.cli.common import parse_bool_arg
from cube.cli.train_args import build_parser
from cube.data.reconstruction_dataset import (
    report_stalled_loader,
    ReconstructionDataConfig,
    build_dataloaders,
    parse_source_multipliers,
    install_mid_epoch_skip,
)
from cube.data.generic_degradation import (
    BLUR_SIGMA as GENERIC_BLUR_SIGMA,
    LOW_RES_FACTOR as GENERIC_LOW_RES_FACTOR,
    NOISE_SIGMA as GENERIC_NOISE_SIGMA,
    STREAM_TRAIN as GENERIC_STREAM_TRAIN,
    STREAM_VAL as GENERIC_STREAM_VAL,
    TASK_NAMES as GENERIC_TASK_NAMES,
    generic_degrade,
    generic_generator,
)
from cube.data.reconstruction_tasks import (
    TASK_B0_INHOMOGENEITY,
    TASK_B1_INHOMOGENEITY,
    TASK_LOW_DOSE_CT,
    TASK_METAL_ARTIFACT,
    TASK_MOTION_ARTIFACT,
    TASK_MOTION_ARTIFACT_CT,
    TASK_GIBBS_RINGING,
    TASK_SUSCEPTIBILITY,
    TASK_WRAP_AROUND,
    TASK_SLICE_THICKNESS,
    prepare_reconstruction_task_batch,
    unpack_volume_task_batch,
)
from cube.models import SwinJEPA, ViTJEPA

# Reuse the battle-tested helpers from the flow-matching trainer.
from cube.training.common import (
    build_warmup_cosine_scheduler,
    cleanup_distributed,
    compute_grad_norm,
    get_fixed_input_size,
    parse_sparse_keep_levels,
    parse_sparse_keep_weights,
    parse_task_sampling_weights,
    set_seed,
    setup_distributed,
    write_jsonl,
)

try:
    mp.set_sharing_strategy("file_system")
except RuntimeError:
    pass


def add_jepa_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    # v4 wrap-around. build_recon_kwargs never forwarded these, so training only ever saw the
    # in-plane fold: build_reconstruction_task_batch defaults to acquisition "2d" with axes
    # (1, 2), and the slice axis joins the draw only when the caller passes axes=None. The v3
    # review asked specifically for the 3-D slice-encoding presentation ("뇌/척추 3D 시퀀스의
    # 시상/관상면 이미지에서 위아래 끝이 반대편으로 넘어오는 형태"), so a run that cannot
    # produce it is not training on v4.
    w = parser.add_argument_group("wrap-around (v4)")
    w.add_argument("--wrap-acquisition", choices=["2d", "3d"], default="2d",
                   help="'3d' lets the slab phase-encode along the slice axis as well.")
    w.add_argument("--wrap-phase-encoding-axes", nargs="*", type=int, default=[1, 2],
                   help="Candidate phase-encode axes. Pass no values with --wrap-acquisition 3d "
                        "to let the module add axis 0 itself and apply its gentler slice FOV "
                        "range (slab oversampling makes slice-direction wrap milder).")
    m = parser.add_argument_group("metal (v4.1)")
    m.add_argument("--metal-implant-types", nargs="*", default=None,
                   help="Named devices for the metal task. 'auto' = whatever each volume's anatomy "
                        "supports (clips, pedicle screws, hip stem, aortic valve, catheter). The "
                        "task is then drawn only for CT volumes with an anatomy record. Omit for "
                        "the abstract v3 geometry.")
    m.add_argument("--ct-anatomy", default="",
                   help="Comma-separated anatomy JSONL files (default: datasets/anatomy/*.jsonl "
                        "from scripts/data/build_ct_anatomy.py).")
    parser.add_argument("--balanced-task-assignment", type=parse_bool_arg, default=False,
                        help="Split each step's samples across DDP ranks by synthesis cost so no "
                             "rank waits on another's MRI motion/B0 synthesis "
                             "(reconstruction_dataset.BalancedTaskBatchSampler). Same samples and "
                             "task distribution; only the sample-to-rank assignment changes.")
    parser.add_argument("--source-sample-multipliers", nargs="*", default=[], metavar="NAME=FACTOR",
                        help="Multiply the training sampling weight (after --ct-sample-weight) of every "
                             "volume with the path component NAME, e.g. MR-RATE=0.5 downstream_pretrain=10. "
                             "A fraction keeps a volume with that probability (seeded, the same on every "
                             "rank); the validation split is unchanged. Empty = the plain CT weight.")
    parser.add_argument("--extra-train-roots", nargs="*", default=[], metavar="ROOT",
                        help="Manifests / dirs whose volumes join TRAINING only, appended after the "
                             "train/val split of --data-root, so the validation set is unchanged. "
                             "--source-sample-multipliers apply to them as to any other volume.")
    parser.add_argument("--reformat-spacing-mm", type=float, default=0.0,
                        help="Reformat every volume (and its cached degraded copy) to RAS+ at this isotropic "
                             "spacing, centre crop / pad to --reformat-size^3 (cube/data/geometry_reformat.py); "
                             "--input-* is then the loading grid only. 0 = off (whole volume squeezed to --input-*).")
    parser.add_argument("--reformat-size", type=int, default=0,
                        help="Output cube edge for --reformat-spacing-mm (the model's input size).")
    g = parser.add_argument_group("JEPA")
    g.add_argument(
        "--jepa-scale-weights",
        nargs="+",
        type=float,
        default=[1.0, 1.0, 1.0, 1.0, 1.0],
        help="Per-scale loss weights for the 5 Swin feature scales (coarse->fine ordering as returned by the encoder).",
    )
    g.add_argument(
        "--jepa-predictor-hidden-ratio",
        type=float,
        default=1.0,
        help="Hidden-channel ratio for the per-scale predictor bottleneck.",
    )
    g.add_argument(
        "--jepa-normalize-features",
        type=parse_bool_arg,
        default=True,
        help="LayerNorm encoder features per scale (matches I-JEPA target normalization).",
    )
    g.add_argument("--jepa-ema-momentum-start", type=float, default=0.996)
    g.add_argument("--jepa-ema-momentum-end", type=float, default=1.0)
    g.add_argument(
        "--slice-densify",
        type=parse_bool_arg,
        default=True,
        help="Feed the slice-thickness task as a DENSE-COMPRESSED volume (observed z-slices stacked "
        "and upsampled back to full z) instead of a 0-punctured volume. The 0-punctured input is a "
        "spatial OOD (~90%% blank z-slices) on which the encoder collapses; dense-compressed is the "
        "physically faithful thick-slice input. Only affects `observed` (the encoder input); mask / "
        "start-state stay punctured. Default True for representation (JEPA) training.",
    )
    g.add_argument("--slice-densify-mode", default="nearest", choices=["nearest", "trilinear", "linear"],
                   help="How the thick-slice task fills the full grid. nearest (default) / trilinear = F.interpolate, slice i at the centre of block i; linear (2026-10-21) = linear between the slices at their true positions, like a thick-slice series resampled in a viewer / Cornucopia LowResSlice.")
    g.add_argument(
        "--jepa-mask-enabled",
        type=parse_bool_arg,
        default=True,
        help="Apply I-JEPA-style multi-block masking (mask token in patch-embedding space) to the context encoder.",
    )
    g.add_argument(
        "--jepa-mask-ratio",
        type=float,
        default=0.5,
        help="Target masked fraction of the patch_embed grid (blocks are added until this is reached).",
    )
    g.add_argument(
        "--jepa-mask-scale-min",
        type=float,
        default=0.25,
        help="Min per-axis size of each mask block as a fraction of the patch_embed grid.",
    )
    g.add_argument(
        "--jepa-mask-scale-max",
        type=float,
        default=0.5,
        help="Max per-axis size of each mask block as a fraction of the patch_embed grid.",
    )
    g.add_argument(
        "--jepa-mask-max-blocks",
        type=int,
        default=24,
        help="Safety cap on the number of mask blocks per sample.",
    )
    g.add_argument(
        "--jepa-inv-weight",
        type=float,
        default=0.0,
        help="Weight of the predictor-free invariance loss: smooth-L1(context_encoder(degraded), "
             "target_encoder(clean)) on the VISIBLE cells of --jepa-inv-scales, added to the JEPA loss. "
             "0 = off (every run before 2026-10-21).",
    )
    g.add_argument(
        "--jepa-inv-scales",
        type=int,
        nargs="*",
        default=[0, 1, 2],
        help="Encoder output scales the invariance loss is applied on (0 = patch embedding ... 4).",
    )
    g.add_argument(
        "--jepa-target-eval",
        action="store_true",
        help="Keep the EMA target encoder in eval mode (no stochastic depth) while training, as the teachers "
             "of DINO / I-JEPA. Off = every run before 2026-10-21 (target in train mode, drop path on).",
    )
    g.add_argument(
        "--sample-salt",
        type=int,
        default=0,
        help="Salt for WHICH training samples the run draws and in what order: the fractional "
             "--source-sample-multipliers draw, the train sampler shuffle, the balanced sampler's per-step "
             "task draws and the per-rank RNG streams. 0 = what every run so far did (v4.4, v4.5 and the "
             "feasibility arms drew the same subset in the same order). The validation split never moves.",
    )
    g.add_argument(
        "--val-seed",
        type=int,
        default=-1,
        help="Seed every validation pass with this (+ 1000 x rank) and restore the training RNG states "
             "afterwards, so each validation scores the same task / mask / degradation draws. -1 = "
             "unseeded (every run so far).",
    )
    g.add_argument(
        "--metal-all-ct",
        action="store_true",
        help="Draw the metal task on every CT volume (named devices where an anatomy record exists, abstract shapes elsewhere) and read the metal cache for all of them. Off = metal only on volumes with a record.",
    )
    g.add_argument(
        "--no-degradation",
        action="store_true",
        help="Plain I-JEPA: the context encoder gets the CLEAN volume, as the target encoder does -- no degradation "
             "synthesis in training or validation (user 2026-11-13: the Primus-M I-JEPA without degradation, one epoch "
             "of the same data). The dataset still draws task ids (unused); run_cube_pretrain.sh NO_DEGRADATION=1 also "
             "turns the degradation cache off.",
    )
    g.add_argument(
        "--generic-degradation",
        action="store_true",
        help="Generic-augmentation baseline: the context encoder gets one of Gaussian noise / Gaussian blur / low "
             "resolution of the clean volume (cube/data/generic_degradation.py), the target encoder the clean "
             "volume, in training and validation; no clinical synthesis (user 2026-11-22: the counterpart of "
             "--no-degradation with generic degradations). run_cube_pretrain.sh GENERIC_DEGRADATION=1 also turns "
             "the degradation cache off.",
    )
    g.add_argument(
        "--ct-white-noise-prob",
        type=float,
        default=0.0,
        help="Training only: fraction of the low-dose CT draws whose observed volume is replaced by the "
             "clean volume plus WHITE Gaussian noise (the low-dose generator's noise is FBP-correlated). "
             "0 = off.",
    )
    g.add_argument(
        "--ct-white-noise-sigma",
        type=float,
        nargs=2,
        default=[0.004, 0.035],
        help="Uniform range of that noise's std in [0, 1] intensity units (~10-80 HU on the corpus' "
             "percentile-normalised CT).",
    )
    g.add_argument(
        "--jepa-loss-region",
        default="masked",
        choices=["masked", "all"],
        help="Where the Swin JEPA loss is averaged. 'masked' = masked cells only (I-JEPA; v4.1 and "
             "before). 'all' = every cell, masked and visible (v4.2): the visible DEGRADED tokens are "
             "then also regressed onto the clean target. The input masking is the same either way; "
             "'all' also logs loss_masked / loss_visible.",
    )
    g.add_argument(
        "--swin-attn-scale",
        default="legacy",
        choices=["legacy", "standard"],
        help="Swin window-attention logit scale. 'legacy' = 1/head_dim (q * scale fed to SDPA, which "
             "scales by 1/sqrt(head_dim) again; every run up to v4.2). 'standard' = 1/sqrt(head_dim) as in "
             "MONAI / Swin (v4.3). An --init-ckpt trained with 'legacy' is rewritten exactly for "
             "'standard' (fold_legacy_attn_scale_: q rows of each qkv x head_dim**-0.5).",
    )
    g.add_argument(
        "--swin-shift-mask",
        type=parse_bool_arg,
        default=False,
        help="Apply Swin's shifted-window attention mask (MONAI compute_mask) in the shifted blocks "
             "(v4.3). false = every run up to v4.2: the wrapped-around regions attend to each other.",
    )
    v = parser.add_argument_group("JEPA backbone: plain 3D ViT (I-JEPA multi-block masking)")
    v.add_argument("--jepa-backbone", default="swin", choices=["swin", "vit", "primus"],
                   help="'swin' = SwinJEPA (multi-scale, mask token; the --swin*/--jepa-mask-* flags). "
                        "'vit' / 'primus' = ViTJEPA (cube/models/vit_jepa.py): a ViT3D (--vit-* sizes) "
                        "or the official Primus encoder (--primus-config, --vit-patch-size) on the context "
                        "tokens only, narrow ViT predictor per target block (the --ijepa-* flags).")
    v.add_argument("--primus-config", default="M", choices=["S", "B", "M", "L"],
                   help="Primus size for --jepa-backbone primus (M: 864 dim, 16 EVA blocks, 12 heads)")
    v.add_argument("--primus-abs-pos", type=parse_bool_arg, default=True,
                   help="Primus: learned absolute position embedding next to the 3D RoPE (the official "
                        "PrimusS/B/M/L default, True); False = RoPE only.")
    v.add_argument("--jepa-resize-size", type=int, default=0,
                   help="ViT/Primus: area-downsample the whole degraded and clean volume to size^3 after "
                        "the degradation is synthesised on the full volume (the field of view the Swin run "
                        "saw, on a coarser grid; 0 = off). Exclusive with --jepa-crop-size.")
    v.add_argument("--jepa-crop-size", type=int, default=0,
                   help="ViT/Primus: random crop^3 window per sample, the same in the degraded and the "
                        "clean volume, cut after the degradation is synthesised on the full volume "
                        "(0 = the full input; Primus-M was built for 160)")
    v.add_argument("--vit-patch-size", type=int, default=16)
    v.add_argument("--vit-embed-dim", type=int, default=768)
    v.add_argument("--vit-depth", type=int, default=12)
    v.add_argument("--vit-num-heads", type=int, default=12)
    v.add_argument("--vit-mlp-ratio", type=float, default=4.0)
    v.add_argument("--vit-drop-path-rate", type=float, default=0.0)
    v.add_argument("--vit-pred-embed-dim", type=int, default=384)
    v.add_argument("--vit-pred-depth", type=int, default=6)
    v.add_argument("--vit-pred-num-heads", type=int, default=6)
    v.add_argument("--ijepa-num-targets", type=int, default=4, help="target blocks per sample")
    v.add_argument("--ijepa-target-scale", nargs=2, type=float, default=[0.15, 0.2],
                   help="volume of each target block as a fraction of the token grid")
    v.add_argument("--ijepa-target-aspect", nargs=2, type=float, default=[0.75, 1.5],
                   help="log-uniform range of the d/h and w/h ratios of a target block")
    v.add_argument("--ijepa-context-scale", nargs=2, type=float, default=[0.85, 1.0],
                   help="volume of the context block (before the target tokens are removed)")
    v.add_argument("--ijepa-min-keep", type=int, default=10, help="minimum context tokens per sample")
    parser.add_argument(
        "--ssl-objective", default="jepa", choices=["jepa", "simmim", "simclr"],
        help="Pre-training objective. 'jepa' is the default I-JEPA model; 'simmim' and 'simclr' "
             "swap in the baseline heads from cube/models/swin_ssl.py over the SAME encoder, "
             "corpus and schedule so the objective is the only variable.")
    parser.add_argument("--simmim-mask-ratio", type=float, default=0.6,
                        help="SimMIM: fraction of stride-32 voxel blocks replaced by the mask token")
    parser.add_argument("--simclr-crop-size", type=int, default=128,
                        help="SimCLR: edge length of the two random sub-crops used as views")
    parser.add_argument("--simclr-temperature", type=float, default=0.1,
                        help="SimCLR: NT-Xent temperature")
    return parser


def parse_jepa_args() -> argparse.Namespace:
    parser = build_parser()
    parser = add_jepa_args(parser)
    return parser.parse_args()


def _mix_white_noise_into_low_dose(recon_batch, prob: float, sigma_range) -> int:
    """Replace a fraction `prob` of the low-dose CT samples' observed volume by clean + white noise.

    Feasibility arm (2026-10-21): the external robustness test's TorchIO noise is white, while our
    low-dose generator (cached, K=1) only ever produced FBP-correlated noise. Done after the batch is
    synthesised, on the GPU, so the degradation cache is untouched. Returns the number replaced."""
    ids = recon_batch.task_ids.view(-1)
    pick = (ids == TASK_LOW_DOSE_CT) & (torch.rand(ids.shape[0], device=ids.device) < float(prob))
    n = int(pick.sum().item())
    if n == 0:
        return 0
    lo, hi = float(sigma_range[0]), float(sigma_range[1])
    for i in torch.nonzero(pick).view(-1).tolist():
        clean = recon_batch.target[i]
        sigma = lo + (hi - lo) * float(torch.rand((), device=clean.device).item())
        recon_batch.observed[i] = (clean + sigma * torch.randn_like(clean)).clamp_(0.0, 1.0)
    return n


def _reformat_batch(batch: dict, device: torch.device, args: argparse.Namespace) -> None:
    """--reformat-*: RAS+ / isotropic / centre-crop reformat of the batch on the GPU, before any
    synthesis (cube/data/geometry_reformat.py); a no-op without the flag."""
    sp = float(getattr(args, "reformat_spacing_mm", 0.0) or 0.0)
    n = int(getattr(args, "reformat_size", 0) or 0)
    if sp > 0 and n > 0:
        from cube.data.geometry_reformat import reformat_batch_
        if not reformat_batch_(batch, device, spacing_mm=sp, size=n):
            raise RuntimeError("--reformat-spacing-mm is set but the batch carries no reformat_t")


def build_recon_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Degradation parameters passed to prepare_reconstruction_task_batch."""
    return dict(
        slice_densify=bool(getattr(args, "slice_densify", True)),
        slice_densify_mode=getattr(args, "slice_densify_mode", "nearest"),
        motion_corruption_pct_range=(float(args.motion_corrupt_min_pct), float(args.motion_corrupt_max_pct)),
        motion_translation_std=args.motion_translation_std,
        motion_rotation_std=args.motion_rotation_std,
        motion_n_seg_min=args.motion_seg_min,
        motion_n_seg_max=args.motion_seg_max,
        motion_preserve_center_pct=args.motion_preserve_center_pct,
        motion_sampling_scheme=args.motion_sampling_scheme,
        motion_freq_encoding_dims=tuple(int(v) for v in args.motion_freq_encoding_dims),
        motion_nufft_eps=args.motion_nufft_eps,
        b0_shift_range=(float(args.b0_shift_min), float(args.b0_shift_max)),
        b0_phase_encoding_dims=tuple(int(v) for v in args.b0_phase_encoding_dims),
        b1_bias_range=(float(args.b1_bias_min), float(args.b1_bias_max)),
        wrap_acquisition=str(getattr(args, "wrap_acquisition", "2d")),
        # Empty list -> None, which is what makes build_wrap_around_observation_batch add the
        # slice axis and redraw the FOV from slice_fov_fraction_range. An explicit list is
        # honoured as given.
        wrap_phase_encoding_axes=(tuple(int(v) for v in args.wrap_phase_encoding_axes)
                                  or None) if getattr(args, "wrap_phase_encoding_axes", None) is not None else None,
        metal_diameter_range=(float(args.metal_diameter_min), float(args.metal_diameter_max)),
        metal_intensity_range=(float(args.metal_intensity_min), float(args.metal_intensity_max)),
        metal_position_jitter=args.metal_position_jitter,
        low_dose_fraction_range=(float(args.low_dose_fraction_min), float(args.low_dose_fraction_max)),
        low_dose_full_dose_photons=args.low_dose_full_dose_photons,
        low_dose_attenuation_scale=args.low_dose_attenuation_scale,
        low_dose_electronic_noise_std=args.low_dose_electronic_noise_std,
        low_dose_detector_cross_talk=args.low_dose_detector_cross_talk,
        low_dose_dark_current_counts=args.low_dose_dark_current_counts,
        low_dose_detector_gain_variation=args.low_dose_detector_gain_variation,
        low_dose_detector_gain_kernel_size=args.low_dose_detector_gain_kernel_size,
        low_dose_simulate_noisy_calibration=args.low_dose_simulate_noisy_calibration,
        low_dose_max_intensity_noise_std=args.low_dose_max_intensity_noise_std,
        b0_estimation_error_enabled=args.b0_estimation_error,
        b0_estimation_low_freq_scale=args.b0_estimation_low_freq_scale,
        b0_estimation_iid_scale=args.b0_estimation_iid_scale,
        b0_estimation_patch_prob=args.b0_estimation_patch_prob,
        b0_estimation_patch_magnitude_scale=args.b0_estimation_patch_magnitude_scale,
        b1_estimation_error_enabled=args.b1_estimation_error,
        b1_estimation_smoothing_kernel=args.b1_estimation_smoothing_kernel,
        b1_estimation_iid_scale=args.b1_estimation_iid_scale,
        metal_geometry_types=tuple(str(v) for v in args.metal_geometry_types),
        metal_geometry_weights=tuple(float(v) for v in args.metal_geometry_weights),
        metal_boundary_blur_sigma_range=(
            float(args.metal_boundary_blur_sigma_min),
            float(args.metal_boundary_blur_sigma_max),
        ),
        metal_boundary_threshold_drift=args.metal_boundary_threshold_drift,
        metal_implant_types=(tuple(str(v) for v in args.metal_implant_types)
                             if getattr(args, "metal_implant_types", None) else None),
    )


@torch.no_grad()
def evaluate_jepa(
    model: nn.Module,
    raw_model: SwinJEPA,
    val_loader: Any,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    is_distributed: bool,
    sparse_keep_levels: tuple[int, ...],
    sparse_keep_weights: Optional[tuple[float, ...]],
    recon_kwargs: dict[str, Any],
    val_seed: int = -1,
    reformat_args: Optional[argparse.Namespace] = None,
    clean: bool = False,
    generic_seed: Optional[int] = None,
) -> Optional[dict[str, float]]:
    """Mean validation losses, or None when the validation DataLoader timed out on any rank.

    A timed-out validation is skipped rather than fatal: two of the v4.1 run's first five
    validations got no batch for 1200 s on every rank (2026-10-08/09) and each killed the run.
    The ranks agree on skipping through one all_reduce, so they leave in step; the val forward is
    no_grad on a DDP model without buffer broadcast, so nothing inside the loop needs every rank.
    """
    model.eval()
    rng_states = None
    if int(val_seed) >= 0:
        import random
        v_rank = dist.get_rank() if (is_distributed and dist.is_initialized()) else 0
        rng_states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                      torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        set_seed((int(val_seed) + 1000 * int(v_rank)) % (2 ** 32))
    # SimMIM/SimCLR expose no per-scale losses; only JEPA defines NUM_SCALES.
    num_scales = int(getattr(raw_model, "NUM_SCALES", 0))
    # loss_region="all" also reports the masked-only part (comparable to a masked-loss run) and the
    # visible part. Decided from the config, never from which keys came back, so every rank's
    # totals has the same length for the all_reduce.
    extra_keys = ("loss_masked", "loss_visible") if getattr(raw_model, "loss_region", "masked") == "all" else ()
    if float(getattr(raw_model, "inv_weight", 0.0)) > 0.0:
        extra_keys = extra_keys + ("loss_inv",)   # also from the config, so every rank agrees on the length
    totals = torch.zeros(num_scales + len(extra_keys) + 2, dtype=torch.float64, device=device)  # [loss, scale_0..., extras..., count]
    timed_out = torch.zeros(1, dtype=torch.float64, device=device)
    val_iter = iter(val_loader)
    g_rank = dist.get_rank() if (is_distributed and dist.is_initialized()) else 0
    try:
        for b_idx, batch in enumerate(val_iter):
            if reformat_args is not None:
                _reformat_batch(batch, device, reformat_args)
            if clean:                                   # --no-degradation: the clean volume on both sides
                obs = tgt = unpack_volume_task_batch(batch)[0].to(device=device, non_blocking=True)
            elif generic_seed is not None:              # --generic-degradation: the same draws at every validation
                tgt = unpack_volume_task_batch(batch)[0].to(device=device, non_blocking=True)
                obs = generic_degrade(tgt, generic_generator(generic_seed, GENERIC_STREAM_VAL, b_idx, g_rank,
                                                             device))[0]
            else:
                recon_batch = prepare_reconstruction_task_batch(
                    batch=batch,
                    device=device,
                    sparse_keep_levels=sparse_keep_levels,
                    sparse_keep_weights=sparse_keep_weights,
                    non_blocking=True,
                    **recon_kwargs,
                )
                obs, tgt = recon_batch.observed, recon_batch.target
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(obs, tgt)
            # val_loss stays the JEPA objective (comparable across runs) when an invariance term is on
            totals[0] += float(out.get("loss_jepa", out["loss"]).item())
            for i in range(num_scales):
                totals[1 + i] += float(out[f"loss_scale_{i}"].item())
            for j, k in enumerate(extra_keys):
                totals[1 + num_scales + j] += float(out[k].item()) if k in out else 0.0
            totals[-1] += 1.0
    except RuntimeError as exc:
        if "DataLoader timed out" not in str(exc):
            raise
        report_stalled_loader(val_iter, f"validation loader: {exc}")
        timed_out.fill_(1.0)
    if is_distributed and dist.is_initialized():
        dist.all_reduce(timed_out, op=dist.ReduceOp.MAX)
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    if rng_states is not None:
        import random
        random.setstate(rng_states[0])
        np.random.set_state(rng_states[1])
        torch.set_rng_state(rng_states[2])
        if rng_states[3] is not None:
            torch.cuda.set_rng_state_all(rng_states[3])
    model.train()
    if float(timed_out.item()) > 0:
        return None
    count = max(float(totals[-1].item()), 1.0)
    metrics = {"val_loss": float(totals[0].item()) / count}
    for i in range(num_scales):
        metrics[f"val_loss_scale_{i}"] = float(totals[1 + i].item()) / count
    for j, k in enumerate(extra_keys):
        metrics[f"val_{k}"] = float(totals[1 + num_scales + j].item()) / count
    return metrics


def _swin_attention_mode(model) -> tuple[str, bool] | None:
    """(attn_scale, shift_mask) of the first Swin encoder in `model`; None for a non-Swin backbone."""
    from cube.models.swin_unetr_v2 import SwinTransformer
    for m in model.modules():
        if isinstance(m, SwinTransformer):
            return m.attention_mode()
    return None


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    use_cuda = torch.cuda.is_available() and args.device == "cuda"
    is_distributed, rank, world_size, local_rank = setup_distributed(
        "cuda" if use_cuda else "cpu",
        timeout_minutes=args.ddp_timeout_minutes,
    )
    is_main_process = rank == 0

    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    use_amp = use_cuda
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    val_every_steps = max(0, int(getattr(args, "val_every_steps", 0)))
    save_every_steps = max(0, int(getattr(args, "save_every_steps", 0)))

    task_sampling_weights = parse_task_sampling_weights(args.task_sampling_weights)
    sparse_keep_levels = parse_sparse_keep_levels(tuple(args.sparse_keep_levels))
    sparse_keep_weights = parse_sparse_keep_weights(args.sparse_keep_weights, expected_len=len(sparse_keep_levels))
    recon_kwargs = build_recon_kwargs(args)
    no_degradation = bool(getattr(args, "no_degradation", False))
    if no_degradation and is_main_process:
        print("[init] --no-degradation: context and target encoders both get the clean volume (no synthesis, "
              "no degradation cache read by this trainer)", flush=True)
    generic_degradation = bool(getattr(args, "generic_degradation", False))
    if generic_degradation and no_degradation:
        raise SystemExit("--generic-degradation and --no-degradation are exclusive")
    generic_seed = int(args.seed) if generic_degradation else None
    if generic_degradation and is_main_process:
        print(f"[init] --generic-degradation: the context encoder gets one of {list(GENERIC_TASK_NAMES)} "
              f"(noise sigma U{list(GENERIC_NOISE_SIGMA)}, blur sigma U{list(GENERIC_BLUR_SIGMA)} vox, low-resolution "
              f"factor U{list(GENERIC_LOW_RES_FACTOR)}; equal shares per batch), the target encoder the clean volume; "
              f"no clinical synthesis, no degradation cache read by this trainer", flush=True)
    white_noise_prob = float(getattr(args, "ct_white_noise_prob", 0.0))
    white_noise_sigma = tuple(getattr(args, "ct_white_noise_sigma", (0.004, 0.035)))

    if is_main_process:
        if white_noise_prob > 0.0:
            print(f"[init] CT white noise: {white_noise_prob:g} of the low-dose draws -> clean + N(0, sigma^2), "
                  f"sigma U{list(white_noise_sigma)} (training only)", flush=True)
        if float(getattr(args, "jepa_inv_weight", 0.0)) > 0.0:
            print(f"[init] invariance loss: weight {args.jepa_inv_weight:g} on scales {list(args.jepa_inv_scales)} "
                  f"(visible cells, predictor-free); loss_region={args.jepa_loss_region}", flush=True)
        if bool(getattr(args, "jepa_target_eval", False)):
            print("[init] target encoder kept in eval mode (no stochastic depth)", flush=True)
        if int(getattr(args, "sample_salt", 0)):
            print(f"[init] sample salt {args.sample_salt}: a different train subset / order than salt 0 "
                  f"(validation split unchanged)", flush=True)
        if int(getattr(args, "val_seed", -1)) >= 0:
            print(f"[init] validation seeded with {args.val_seed} (+1000 x rank); training RNG restored after "
                  f"each validation", flush=True)
        print(
            f"[init] JEPA device={device} distributed={is_distributed} world_size={world_size} "
            f"batch_size(per-rank)={args.batch_size} input_size={get_fixed_input_size(args)} amp={args.amp_dtype}",
            flush=True,
        )

    # 6 weights -> original task set; 7 weights -> also include CT-motion (sinogram v2) task,
    # so CT volumes route motion to the distinct motion_ct synthesis (matches the unified-v2 recon set).
    _task_ids = [
        TASK_SLICE_THICKNESS,
        TASK_MOTION_ARTIFACT,
        TASK_B0_INHOMOGENEITY,
        TASK_B1_INHOMOGENEITY,
        TASK_METAL_ARTIFACT,
        TASK_LOW_DOSE_CT,
    ]
    # The task list grows with the number of weights supplied: 7 -> CT motion, 8 -> Gibbs,
    # 9 -> wrap-around, 10 -> susceptibility. The last three are MRI-only and the dataset already
    # routes them to MRI volumes (_sample_task_id_for_path), so this list was the only gate.
    for n, task in ((7, TASK_MOTION_ARTIFACT_CT), (8, TASK_GIBBS_RINGING),
                    (9, TASK_WRAP_AROUND), (10, TASK_SUSCEPTIBILITY)):
        if len(task_sampling_weights) >= n:
            _task_ids.append(task)
    if len(task_sampling_weights) != len(_task_ids):
        raise ValueError(
            f"task_sampling_weights has {len(task_sampling_weights)} entries; expected 6 to 10"
        )
    data_config = ReconstructionDataConfig(
        root=args.data_root,
        input_size=get_fixed_input_size(args),
        task_sampling_weights=task_sampling_weights,
        task_ids=tuple(_task_ids),
        ct_sample_weight=args.ct_sample_weight,
        max_samples=args.max_samples,
        max_read_retries=args.max_read_retries,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=args.persistent_workers,
        pin_memory=args.pin_memory,
        dataloader_timeout_seconds=args.dataloader_timeout_seconds,
        seed=args.seed,
        ct_anatomy=str(getattr(args, "ct_anatomy", "") or ""),
        metal_requires_anatomy=bool(getattr(args, "metal_implant_types", None)),
        metal_all_ct=bool(getattr(args, "metal_all_ct", False)),
        sample_salt=int(getattr(args, "sample_salt", 0)),
        balanced_task_assignment=bool(getattr(args, "balanced_task_assignment", False)),
        source_sample_multipliers=parse_source_multipliers(getattr(args, "source_sample_multipliers", None)),
        extra_train_roots=tuple(str(r) for r in (getattr(args, "extra_train_roots", None) or ())),
        reformat_spacing_mm=float(getattr(args, "reformat_spacing_mm", 0.0) or 0.0),
        reformat_size=int(getattr(args, "reformat_size", 0) or 0),
    )
    train_loader, val_loader = build_dataloaders(data_config, is_distributed, rank, world_size)
    if is_main_process:
        print(
            f"[init] dataloaders ready: train_batches_per_epoch={len(train_loader)} val_batches={len(val_loader)}",
            flush=True,
        )

    objective = getattr(args, "ssl_objective", "jepa")
    if objective != "jepa" and (args.swin_attn_scale != "legacy" or args.swin_shift_mask):
        raise SystemExit("--swin-attn-scale / --swin-shift-mask are wired into the JEPA objective only")
    if objective != "jepa":
        from cube.models.swin_ssl import SwinSimCLR, SwinSimMIM

        shared = dict(
            in_channels=1,
            feature_size=args.swinunetr_feature_size,
            depths=tuple(args.swin_stage_depths),
            num_heads=tuple(args.swinunetr_num_heads),
            window_size=args.swinunetr_window_size,
            drop_path_rate=args.swin_drop_path_rate,
            use_v2=args.swinunetr_use_v2,
            use_checkpoint=args.swinunetr_use_checkpoint,
        )
        if objective == "simmim":
            raw_model = SwinSimMIM(mask_ratio=args.simmim_mask_ratio, **shared).to(device)
        else:
            raw_model = SwinSimCLR(crop_size=args.simclr_crop_size,
                                   temperature=args.simclr_temperature, **shared).to(device)
        if is_main_process:
            n_tr = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
            print(f"[init] SSL objective={objective} trainable={n_tr/1e6:.1f}M "
                  f"feature_size={args.swinunetr_feature_size} depths={tuple(args.swin_stage_depths)}",
                  flush=True)
    elif getattr(args, "jepa_backbone", "swin") in ("vit", "primus"):
        raw_model = ViTJEPA(
            encoder_arch=args.jepa_backbone,
            primus_config=args.primus_config,
            crop_size=args.jepa_crop_size or None,
            resize_size=args.jepa_resize_size or None,
            in_channels=1,
            # with --reformat-* the model sees the reformatted cube, not the loading grid
            input_size=((int(args.reformat_size),) * 3 if float(getattr(args, "reformat_spacing_mm", 0.0) or 0.0) > 0
                        and int(getattr(args, "reformat_size", 0) or 0) > 0 else get_fixed_input_size(args)),
            primus_abs_pos=bool(getattr(args, "primus_abs_pos", True)),
            patch_size=args.vit_patch_size,
            embed_dim=args.vit_embed_dim,
            depth=args.vit_depth,
            num_heads=args.vit_num_heads,
            mlp_ratio=args.vit_mlp_ratio,
            drop_path_rate=args.vit_drop_path_rate,
            pred_embed_dim=args.vit_pred_embed_dim,
            pred_depth=args.vit_pred_depth,
            pred_num_heads=args.vit_pred_num_heads,
            ema_momentum_start=args.jepa_ema_momentum_start,
            ema_momentum_end=args.jepa_ema_momentum_end,
            num_targets=args.ijepa_num_targets,
            target_scale=tuple(args.ijepa_target_scale),
            target_aspect=tuple(args.ijepa_target_aspect),
            context_scale=tuple(args.ijepa_context_scale),
            min_keep=args.ijepa_min_keep,
        ).to(device)
        if is_main_process:
            n_enc = sum(p.numel() for p in raw_model.context_encoder.parameters())
            n_pred = sum(p.numel() for p in raw_model.predictor.parameters())
            enc = raw_model.context_encoder
            arch = (f"Primus-{args.primus_config} dim={enc.embed_dim} blocks={len(enc.eva.blocks)}"
                    if args.jepa_backbone == "primus" else
                    f"ViT dim={args.vit_embed_dim} depth={args.vit_depth} heads={args.vit_num_heads}")
            print(
                f"[init] ViTJEPA {arch} patch={args.vit_patch_size} resize={args.jepa_resize_size or 'none'} "
                f"crop={args.jepa_crop_size or 'none'} "
                f"grid={raw_model.grid} tokens={raw_model.num_patches} ({n_enc/1e6:.1f}M) | predictor dim={args.vit_pred_embed_dim} "
                f"depth={args.vit_pred_depth} heads={args.vit_pred_num_heads} ({n_pred/1e6:.1f}M) | "
                f"targets={args.ijepa_num_targets} x scale {list(args.ijepa_target_scale)} aspect "
                f"{list(args.ijepa_target_aspect)} | context scale {list(args.ijepa_context_scale)} | "
                f"ema=[{args.jepa_ema_momentum_start},{args.jepa_ema_momentum_end}]",
                flush=True,
            )
    else:
        raw_model = SwinJEPA(
                in_channels=1,
            feature_size=args.swinunetr_feature_size,
            depths=tuple(args.swin_stage_depths),
            num_heads=tuple(args.swinunetr_num_heads),
            window_size=args.swinunetr_window_size,
            drop_path_rate=args.swin_drop_path_rate,
            use_v2=args.swinunetr_use_v2,
            use_checkpoint=args.swinunetr_use_checkpoint,
            predictor_hidden_ratio=args.jepa_predictor_hidden_ratio,
            scale_weights=args.jepa_scale_weights,
            normalize_features=args.jepa_normalize_features,
            ema_momentum_start=args.jepa_ema_momentum_start,
            ema_momentum_end=args.jepa_ema_momentum_end,
            mask_enabled=args.jepa_mask_enabled,
            mask_ratio=args.jepa_mask_ratio,
            mask_scale_min=args.jepa_mask_scale_min,
            mask_scale_max=args.jepa_mask_scale_max,
            mask_max_blocks=args.jepa_mask_max_blocks,
            loss_region=args.jepa_loss_region,
            attn_scale=args.swin_attn_scale,
            shift_mask=args.swin_shift_mask,
            inv_weight=float(getattr(args, "jepa_inv_weight", 0.0)),
            inv_scales=tuple(getattr(args, "jepa_inv_scales", (0, 1, 2))),
            target_eval=bool(getattr(args, "jepa_target_eval", False)),
        ).to(device)
        if is_main_process:
            print(
                f"[init] SwinJEPA feature_size={args.swinunetr_feature_size} "
                f"scale_channels={raw_model.scale_channels} scale_weights={list(args.jepa_scale_weights)} "
                f"ema=[{args.jepa_ema_momentum_start},{args.jepa_ema_momentum_end}] "
                f"normalize_features={args.jepa_normalize_features}",
                flush=True,
            )
            print(
                f"[init] JEPA masking enabled={raw_model.mask_enabled} ratio={args.jepa_mask_ratio} "
                f"block_scale=[{args.jepa_mask_scale_min},{args.jepa_mask_scale_max}] max_blocks={args.jepa_mask_max_blocks} "
                f"mask_token_dim={args.swinunetr_feature_size} loss_region={args.jepa_loss_region}",
                flush=True,
            )
            print(f"[init] Swin attention: scale={args.swin_attn_scale} shift_mask={args.swin_shift_mask}",
                  flush=True)

    # The target encoder is EMA-only; exclude it from the DDP-wrapped trainable graph.
    if is_distributed:
        model: nn.Module = DDP(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            broadcast_buffers=args.ddp_broadcast_buffers,
            find_unused_parameters=False,
            # Grad strides warning: Conv3d(k=1) backward produces non-contiguous
            # grad strides that mismatch DDP bucket view strides. gradient_as_bucket_view
            # makes grads direct views of the bucket, eliminating the stride check copy.
            gradient_as_bucket_view=True,
        )
    else:
        model = raw_model

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    if isinstance(raw_model, ViTJEPA):
        # I-JEPA's groups: biases and LayerNorm (1-D) parameters are not weight-decayed, nor (EVA's
        # no_weight_decay) a learned absolute position embedding.
        named = [(n, p) for n, p in raw_model.named_parameters() if p.requires_grad]
        no_wd = lambda n, p: p.ndim <= 1 or n.endswith("pos_embed")
        param_groups = [{"params": [p for n, p in named if not no_wd(n, p)]},
                        {"params": [p for n, p in named if no_wd(n, p)], "weight_decay": 0.0}]
    else:
        param_groups = trainable_params
    optimizer = torch.optim.AdamW(
        param_groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(args.warmup_ratio * total_steps)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps=total_steps, warmup_steps=warmup_steps, min_lr_ratio=args.min_lr_ratio
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and use_amp and amp_dtype == torch.float16)

    out_dir = Path(args.output_dir)
    if is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[init] total_steps={total_steps} warmup_steps={warmup_steps}", flush=True)

    best_val = math.inf
    global_step = 0
    start_epoch = 1
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu")
        raw_model.load_state_dict(ckpt["model"], strict=True)
        got = _swin_attention_mode(raw_model)          # set by the load, from the checkpoint
        if got is not None:
            want = (args.swin_attn_scale, bool(args.swin_shift_mask))
            if got != want:
                raise SystemExit(f"--resume {resume_path} was trained with attention (scale, shift_mask) {got}, "
                                 f"this launch asks for {want}: resume with the run's own settings")
        if ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if scaler.is_enabled() and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        global_step = int(ckpt.get("global_step", 0))
        best_val = float(ckpt.get("best_val", math.inf))
        # Derive the position from global_step rather than the stored epoch: checkpoints are
        # written every N steps, so `epoch` is the epoch *in progress*, and resuming at epoch+1
        # would silently discard the rest of it (or, on the last epoch, train nothing at all).
        steps_per_epoch = max(len(train_loader), 1)
        completed_epochs, resume_offset = divmod(global_step, steps_per_epoch)
        start_epoch = completed_epochs + 1
        if resume_offset > 0:
            install_mid_epoch_skip(train_loader, skip_batches=resume_offset, skip_epoch=start_epoch)
        if is_main_process:
            print(
                f"[resume] {resume_path} start_epoch={start_epoch} global_step={global_step} "
                f"skip_batches={resume_offset}/{steps_per_epoch} best_val={best_val:.6f}",
                flush=True,
            )
    elif getattr(args, "init_ckpt", None):
        # WEIGHTS ONLY from another run (context encoder, EMA target encoder, predictor): a new run
        # with its own optimizer, warmup and cosine schedule from step 0. --init-ckpt has always
        # been on the shared parser (flow_matching_train defines it), but this trainer never read
        # it, so passing it used to start from random weights without a word.
        init_path = Path(args.init_ckpt)
        if not init_path.is_file():
            raise FileNotFoundError(f"Init checkpoint not found: {init_path}")
        init_ckpt = torch.load(init_path, map_location="cpu")
        raw_model.load_state_dict(init_ckpt["model"], strict=True)
        if is_main_process:
            print(f"[init] weights from {init_path} (its global_step "
                  f"{init_ckpt.get('global_step')}); optimizer/scheduler fresh, global_step=0",
                  flush=True)
        before = _swin_attention_mode(raw_model)
        if before is not None:
            # The load put the encoders into the mode the checkpoint was trained with (its attn_mode
            # buffer; none = legacy, unmasked). Switch to the requested one; a scale change rewrites
            # the q rows so the function is unchanged (exact), the shift mask only changes the
            # wrapped-around windows of the shifted blocks.
            from cube.models.swin_unetr_v2 import convert_attention_
            n_conv = convert_attention_(raw_model, args.swin_attn_scale, args.swin_shift_mask)
            after = _swin_attention_mode(raw_model)
            if is_main_process:
                print(f"[init] attention (scale, shift_mask) {before} -> {after}; {n_conv} qkv projections "
                      f"rewritten (context + target encoders)", flush=True)
        del init_ckpt

    wandb_run = None
    wandb_log_every_steps = max(1, int(getattr(args, "wandb_log_every_steps", 1)))
    if is_main_process and args.use_wandb:
        import wandb as _wandb

        wandb_init_kwargs = {
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "name": args.wandb_run_name or None,
            "config": vars(args),
        }
        if args.wandb_run_id:
            wandb_init_kwargs["id"] = args.wandb_run_id
            wandb_init_kwargs["resume"] = args.wandb_resume
        wandb_run = _wandb.init(**wandb_init_kwargs)
        print(f"[info] W&B initialized: url={getattr(wandb_run, 'url', None)}", flush=True)

    def save_checkpoint(name: str, epoch: int, val_metrics: dict[str, float]) -> None:
        if not is_main_process:
            return
        payload = {
            "model": raw_model.state_dict(),
            # Encoder-only state dicts, keyed exactly like SwinUNETR.swinViT so they
            # can be loaded into a downstream model directly. `target_encoder` is the
            # EMA encoder (recommended for downstream); `context_encoder` is the online one.
            "target_encoder": raw_model.target_encoder.state_dict(),
            "context_encoder": raw_model.context_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "epoch": epoch,
            "global_step": global_step,
            "best_val": best_val,
            "args": vars(args),
            **val_metrics,
        }
        torch.save(payload, out_dir / name)

    # Per-rank RNG streams for everything drawn from here on. set_seed(args.seed) at the top runs
    # with the SAME seed on every rank, so all ranks shared one stream: identical DataLoader base
    # seeds (the loader draws it from the torch RNG at its first iter), hence identical worker
    # seeds and the same task drawn at the same batch position on all 8 ranks -- measured
    # 2026-10-08, e.g. a step whose eight per-rank task strings were 309007/406005/306005/...;
    # identical JEPA masks (python `random`) and degradation parameters until the streams happened
    # to diverge. The weights are already built (and DDP has broadcast rank 0's), so this changes
    # only data/augmentation randomness. global_step is mixed in so a resumed run does not replay
    # the masks and degradation draws of the run's first steps.
    set_seed((int(args.seed) + 1000 * int(rank) + 10007 * int(global_step)
              + 7919 * 1_000_003 * int(getattr(args, "sample_salt", 0))) % (2 ** 32))

    pbar = tqdm(total=total_steps, desc="jepa_steps", initial=min(global_step, total_steps)) if is_main_process else None

    # Throughput instrumentation, off unless asked for. CUBE_STEP_TIMING_DIR writes one CSV per
    # rank: per step the wait for the loader, the (synchronised) degradation synthesis, the whole
    # iteration, and the batch's task ids -- enough to see the step paying for the slowest rank's
    # synthesis. CUBE_BENCH_MAX_STEPS ends the run after that many steps with NO validation and
    # NO checkpoint, so a throughput A/B never writes weights.
    timing_dir = os.environ.get("CUBE_STEP_TIMING_DIR", "").strip()
    bench_max_steps = int(os.environ.get("CUBE_BENCH_MAX_STEPS", "0") or 0)
    timing_f = None
    if timing_dir:
        Path(timing_dir).mkdir(parents=True, exist_ok=True)
        timing_f = open(Path(timing_dir) / f"rank{rank}.csv", "w", buffering=1)
        timing_f.write("step,t_data,t_synth,t_iter,wall,tasks\n")
    bench_done = False
    t_prev = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        if is_distributed and isinstance(getattr(train_loader, "sampler", None), DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        elif hasattr(getattr(train_loader, "batch_sampler", None), "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        model.train()
        running = []
        for batch in train_loader:
            t_got = time.perf_counter()
            _reformat_batch(batch, device, args)
            if no_degradation:                          # plain I-JEPA: the clean volume on both sides
                obs = tgt = unpack_volume_task_batch(batch)[0].to(device=device, non_blocking=True)
            elif generic_degradation:                   # generic baseline: noise / blur / low resolution -> clean
                tgt = unpack_volume_task_batch(batch)[0].to(device=device, non_blocking=True)
                obs = generic_degrade(tgt, generic_generator(generic_seed, GENERIC_STREAM_TRAIN, global_step, rank,
                                                             device))[0]
            else:
                recon_batch = prepare_reconstruction_task_batch(
                    batch=batch,
                    device=device,
                    sparse_keep_levels=sparse_keep_levels,
                    sparse_keep_weights=sparse_keep_weights,
                    non_blocking=True,
                    **recon_kwargs,
                )
                if white_noise_prob > 0.0:
                    _mix_white_noise_into_low_dose(recon_batch, white_noise_prob, white_noise_sigma)
                obs, tgt = recon_batch.observed, recon_batch.target
            if timing_f is not None:
                torch.cuda.synchronize(device)
                t_synth = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(obs, tgt)
                loss = out["loss"]

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = (
                    float(nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
                    if args.grad_clip > 0
                    else compute_grad_norm(trainable_params)
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = (
                    float(nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
                    if args.grad_clip > 0
                    else compute_grad_norm(trainable_params)
                )
                optimizer.step()
            scheduler.step()
            global_step += 1

            # EMA update of the target encoder with a linear momentum schedule.
            momentum = raw_model.momentum_at(global_step / max(total_steps, 1))
            raw_model.update_target_encoder(momentum)

            loss_value = float(loss.item())
            running.append(loss_value)
            if timing_f is not None:
                t_end = time.perf_counter()
                tasks = "".join(str(int(t)) for t in batch["task_id"])
                timing_f.write(f"{global_step},{t_got - t_prev:.4f},{t_synth - t_got:.4f},"
                               f"{t_end - t_prev:.4f},{time.time():.3f},{tasks}\n")
            if bench_max_steps and global_step >= bench_max_steps:
                bench_done = True
                break
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(epoch=f"{epoch}/{args.epochs}", loss=f"{np.mean(running[-100:]):.5f}", m=f"{momentum:.4f}")

            if is_main_process and wandb_run is not None and (global_step == 1 or global_step % wandb_log_every_steps == 0):
                payload = {
                    "loss": loss_value,
                    "train/loss": loss_value,
                    "train/grad_norm": grad_norm,
                    "train/ema_momentum": momentum,
                    "lr": optimizer.param_groups[0]["lr"],
                    "epoch": epoch,
                    "global_step": global_step,
                }
                # SimMIM/SimCLR have no per-scale losses; log whatever extra scalars the
                # objective did return instead of assuming JEPA's five scales.
                for i in range(int(getattr(raw_model, "NUM_SCALES", 0))):
                    payload[f"train/loss_scale_{i}"] = float(out[f"loss_scale_{i}"].item())
                for k, v in out.items():
                    if k != "loss" and not k.startswith("loss_scale_") and torch.is_tensor(v) and v.numel() == 1:
                        payload[f"train/{k}"] = float(v.item())
                wandb_run.log(payload, step=global_step)

            if val_every_steps > 0 and global_step % val_every_steps == 0:
                # Checkpoint BEFORE validating, then again after with the metrics. The v4.1 run's
                # validation at step 20000 hung (val DataLoader timed out after 1200 s on every
                # rank, 2026-10-08) and took the 10k steps since the last save with it, because
                # latest.pt used to be written only once validation had returned.
                save_checkpoint("latest.pt", epoch, {})
                val_metrics = evaluate_jepa(
                    model, raw_model, val_loader, device, amp_dtype, use_amp,
                    is_distributed, sparse_keep_levels, sparse_keep_weights, recon_kwargs,
                    val_seed=int(getattr(args, "val_seed", -1)), reformat_args=args, clean=no_degradation,
                    generic_seed=generic_seed,
                )
                if val_metrics is None:
                    if is_main_process:
                        print(f"[val] step={global_step} SKIPPED: the validation DataLoader timed out "
                              f"(stack dumps under CUBE_STALL_DUMP_DIR); training continues", flush=True)
                else:
                    if is_main_process:
                        print(f"[val] step={global_step} {val_metrics}", flush=True)
                        if wandb_run is not None:
                            wandb_run.log({f"val/{k}": v for k, v in val_metrics.items()}, step=global_step)
                        if val_metrics["val_loss"] < best_val:
                            best_val = val_metrics["val_loss"]
                            save_checkpoint("best.pt", epoch, val_metrics)
                    save_checkpoint("latest.pt", epoch, val_metrics)
            elif save_every_steps > 0 and global_step % save_every_steps == 0:
                save_checkpoint("latest.pt", epoch, {})
            t_prev = time.perf_counter()
        if bench_done:
            break

    if bench_done:
        if is_main_process:
            print(f"[bench] stopped at step {global_step} (CUBE_BENCH_MAX_STEPS); no val, no "
                  f"checkpoint", flush=True)
            if pbar is not None:
                pbar.close()
        if timing_f is not None:
            timing_f.close()
        cleanup_distributed(is_distributed)
        return

    # Final validation + checkpoint.
    val_metrics = evaluate_jepa(
        model, raw_model, val_loader, device, amp_dtype, use_amp,
        is_distributed, sparse_keep_levels, sparse_keep_weights, recon_kwargs,
        val_seed=int(getattr(args, "val_seed", -1)), reformat_args=args, clean=no_degradation,
        generic_seed=generic_seed,
    )
    if is_main_process:
        print(f"[final] {val_metrics}", flush=True)
        if val_metrics is not None and val_metrics["val_loss"] < best_val:
            best_val = val_metrics["val_loss"]
            save_checkpoint("best.pt", args.epochs, val_metrics)
        save_checkpoint("latest.pt", args.epochs, val_metrics or {})
        if pbar is not None:
            pbar.close()
        if wandb_run is not None:
            wandb_run.finish()
    cleanup_distributed(is_distributed)


if __name__ == "__main__":
    args = parse_jepa_args()
    train(args)
