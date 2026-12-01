"""Base argument parser of the pretraining trainers (``cube/training/jepa_train.py`` builds on it).

Originally the parser of the pixel-level flow-matching trainer (deleted 2026-10-26); its options are kept
unchanged so every JEPA launcher and saved config keeps parsing exactly as before."""

from __future__ import annotations

import argparse

from .common import parse_bool_arg


DEFAULT_SPARSE_KEEP_LEVELS: tuple[int, ...] = (2, 4, 8, 16)
DEFAULT_TASK_SAMPLING_WEIGHTS: tuple[float, ...] = (
    1.0,  # slice_thickness
    1.0,  # motion_mri  (MRI k-space motion)
    0.0,  # b0_inhomogeneity
    0.0,  # b1_inhomogeneity
    0.0,  # metal_artifact
    0.0,  # low_dose_ct
    0.0,  # motion_ct   (CT sinogram motion)
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Conditional 3D flow matching for sparse-to-dense volume reconstruction"
    )

    # --- I/O and runtime -------------------------------------------------
    p.add_argument("--data-root", type=str, default="./datasets/train")
    p.add_argument(
        "--backbone",
        type=str,
        default="swin3d",
        choices=["swin3d", "swinunetr"],
        help="Backbone architecture: swin3d (default) or swinunetr (MONAI SwinUNETR)",
    )
    p.add_argument("--swin3d-root", type=str, default="", help="(deprecated, kept for backward compat)")
    p.add_argument("--output-dir", type=str, default="./checkpoints/flowmatch_recon_dense3d")
    p.add_argument(
        "--resume", type=str, default="", help="Path to a checkpoint .pt file to resume training from."
    )
    p.add_argument(
        "--init-ckpt",
        type=str,
        default="",
        help="Path to a checkpoint .pt file used only to initialize model weights.",
    )
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    # --- Optimization ----------------------------------------------------
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=1)
    p.add_argument("--persistent-workers", action="store_true")
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument(
        "--dataloader-timeout-seconds",
        type=float,
        default=0.0,
        help=(
            "Timeout for fetching a batch from DataLoader workers. Use a positive value on large "
            "DDP runs so a stuck worker fails loudly instead of leaving other ranks in NCCL."
        ),
    )
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.0, help="Minimum LR as ratio of --lr")
    p.add_argument("--warmup-ratio", type=float, default=0.1, help="Warmup portion of total training steps")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument(
        "--val-every-steps",
        type=int,
        default=0,
        help="Run validation every N optimizer steps. Use 0 to disable step-based validation.",
    )
    p.add_argument(
        "--save-every-steps",
        type=int,
        default=0,
        help="Save a checkpoint every N optimizer steps. Use 0 to disable step-based checkpointing.",
    )
    p.add_argument(
        "--validate-at-epoch-end",
        type=parse_bool_arg,
        default=True,
        help="Run validation at the end of each epoch.",
    )
    p.add_argument(
        "--save-at-epoch-end",
        type=parse_bool_arg,
        default=True,
        help="Save latest/best checkpoints at the end of each epoch.",
    )
    p.add_argument(
        "--ct-sample-weight",
        type=int,
        default=1,
        help="Training-time path multiplier for CT samples relative to MRI samples. Validation stays unweighted.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--max-read-retries", type=int, default=16)
    p.add_argument(
        "--ddp-timeout-minutes",
        type=int,
        default=60,
        help="Distributed process-group timeout. Increase this when rank-0 checkpoint/W&B logging is slow.",
    )
    p.add_argument(
        "--ddp-broadcast-buffers",
        type=parse_bool_arg,
        default=False,
        help=(
            "Whether DDP broadcasts module buffers before each forward. SwinUNETR buffers are static, "
            "so false avoids an unnecessary per-forward collective."
        ),
    )
    p.add_argument(
        "--debug-cuda-sync-every-steps",
        type=int,
        default=0,
        help=(
            "Synchronize CUDA every N training steps after batch preparation and forward. "
            "Use 1 for short diagnostic reruns when a rank drops out before a DDP all-reduce."
        ),
    )
    p.add_argument(
        "--perf-log-every-steps",
        type=int,
        default=0,
        help="Write local per-rank JSONL timing logs every N training steps. Use 0 to disable.",
    )
    p.add_argument(
        "--perf-log-sync",
        type=parse_bool_arg,
        default=True,
        help="Synchronize CUDA around timed stages on logged steps for accurate timing.",
    )
    p.add_argument(
        "--perf-log-dir",
        type=str,
        default="",
        help="Directory for per-rank performance logs. Defaults to <output-dir>/perf_logs.",
    )
    p.add_argument(
        "--debug-stage-log-every-steps",
        type=int,
        default=0,
        help=(
            "Write per-rank stage breadcrumbs every N optimizer steps. Use 1 when diagnosing "
            "a DDP timeout to identify the rank and stage that stopped making progress."
        ),
    )

    # --- Input sizing ----------------------------------------------------
    p.add_argument("--input-depth", type=int, default=128)
    p.add_argument("--input-height", type=int, default=128)
    p.add_argument("--input-width", type=int, default=128)
    p.add_argument(
        "--adaptive-input-size",
        action="store_true",
        help="Resize each volume to the smallest multiple-of-N size that is >= its original DHW, "
        "capped by adaptive max sizes.",
    )
    p.add_argument(
        "--adaptive-size-multiple",
        type=int,
        default=32,
        help="Round each adaptive spatial dimension up to a multiple of this value.",
    )
    p.add_argument("--adaptive-max-depth", type=int, default=256)
    p.add_argument("--adaptive-max-height", type=int, default=256)
    p.add_argument("--adaptive-max-width", type=int, default=256)
    p.add_argument("--adaptive-min-depth", type=int, default=64)
    p.add_argument("--adaptive-min-height", type=int, default=64)
    p.add_argument("--adaptive-min-width", type=int, default=64)

    # --- Conditioning flags ---------------------------------------------
    p.add_argument(
        "--use-observed-conditioning",
        type=parse_bool_arg,
        default=True,
        help="Whether the model receives the sparse observed volume channel in addition to x_t and time.",
    )
    p.add_argument(
        "--use-mask-conditioning",
        type=parse_bool_arg,
        default=True,
        help="Whether the model receives the sparse observation mask channel in addition to x_t and time.",
    )
    p.add_argument(
        "--condition-dropout-prob",
        type=float,
        default=0.0,
        help=(
            "Per-sample probability of zeroing the conditioning channel during training. "
            "Use this to make estimated-condition models robust to missing or unreliable condition maps."
        ),
    )
    p.add_argument(
        "--condition-noise-std",
        type=float,
        default=0.0,
        help=(
            "Gaussian noise std added to the conditioning channel during training after sample dropout. "
            "The perturbed condition is clamped to [-1, 1]."
        ),
    )
    p.add_argument(
        "--condition-dropout-tasks",
        type=str,
        default="estimated",
        choices=["none", "estimated", "all"],
        help=(
            "Which tasks receive condition dropout/noise. 'estimated' applies it to B0/B1/metal/low-dose "
            "while preserving exact slice masks."
        ),
    )
    p.add_argument(
        "--condition-dropout-prob-oracle",
        type=float,
        default=0.0,
        help=(
            "Per-sample dropout probability specifically for oracle-conditioned tasks (B0/B1/metal). "
            "When > 0, these tasks use this rate instead of --condition-dropout-prob, allowing a "
            "separate higher rate that matches zero-conditioning inference."
        ),
    )
    p.add_argument(
        "--use-observed-mask-conditioning",
        type=parse_bool_arg,
        default=None,
        help="Legacy option that sets both --use-observed-conditioning and --use-mask-conditioning together.",
    )
    p.add_argument("--amp-dtype", type=str, default="bf16", choices=["bf16", "fp16"])

    # --- Task sampling ---------------------------------------------------
    p.add_argument(
        "--sparse-keep-levels",
        nargs="+",
        type=int,
        default=list(DEFAULT_SPARSE_KEEP_LEVELS),
        help="Sparse slice intervals sampled during training, e.g. 2 4 8 16",
    )
    p.add_argument(
        "--sparse-keep-weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional sampling weights aligned with --sparse-keep-levels, e.g. 1 1 2 2",
    )
    p.add_argument(
        "--task-sampling-weights",
        nargs="+",
        type=float,
        default=list(DEFAULT_TASK_SAMPLING_WEIGHTS),
        metavar="WEIGHT",
        help="Sampling weights for [slice_thickness, motion_mri, b0_inhomogeneity, "
        "b1_inhomogeneity, metal_artifact, low_dose_ct, motion_ct]. motion_mri = MRI k-space "
        "motion, motion_ct = CT sinogram motion. Supplying fewer values keeps backward "
        "compatibility and pads missing tasks with zeros.",
    )

    # --- Motion artifact simulation -------------------------------------
    p.add_argument(
        "--motion-corrupt-min-pct",
        type=float,
        default=0.0,
        help="Minimum percent of phase-encoding lines corrupted when simulating motion artifacts.",
    )
    p.add_argument(
        "--motion-corrupt-max-pct",
        type=float,
        default=30.0,
        help="Maximum percent of phase-encoding lines corrupted when simulating motion artifacts.",
    )
    p.add_argument(
        "--motion-translation-std",
        type=float,
        default=10.0,
        help="Standard deviation of Fourier-domain translations (in voxels) for motion simulation.",
    )
    p.add_argument(
        "--motion-rotation-std",
        type=float,
        default=3.0,
        help="Standard deviation of rotational motion (in degrees) for NUFFT-based motion simulation.",
    )
    p.add_argument(
        "--motion-nufft-eps",
        type=float,
        default=1e-6,
        help="Legacy NUFFT accuracy option kept for compatibility; torchkbnufft motion simulation ignores it.",
    )
    p.add_argument(
        "--motion-preserve-center-pct",
        type=float,
        default=0.07,
        help="Fraction of central k-space lines kept unchanged during motion simulation.",
    )
    p.add_argument(
        "--motion-seg-min",
        type=int,
        default=1,
        help="Minimum number of motion segments for piecewise Fourier corruption.",
    )
    p.add_argument(
        "--motion-seg-max",
        type=int,
        default=8,
        help="Maximum number of motion segments for piecewise Fourier corruption.",
    )
    p.add_argument(
        "--motion-sampling-scheme",
        type=str,
        default="piecewise_constant",
        choices=["piecewise_constant", "piecewise_transient"],
        help="Fourier line sampling scheme used for motion artifact simulation.",
    )
    p.add_argument(
        "--motion-freq-encoding-dims",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="Candidate frequency-encoding axes sampled for motion simulation.",
    )

    # --- B0 inhomogeneity simulation -----------------------------------
    p.add_argument(
        "--b0-shift-min",
        type=float,
        default=1.0,
        help="Minimum sampled maximum absolute voxel shift used for synthetic B0 inhomogeneity on MRI data.",
    )
    p.add_argument(
        "--b0-shift-max",
        type=float,
        default=8.0,
        help="Maximum sampled absolute voxel shift used for synthetic B0 inhomogeneity on MRI data.",
    )
    p.add_argument(
        "--b0-phase-encoding-dims",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="Candidate phase-encoding axes distorted by the synthetic B0 inhomogeneity task.",
    )
    p.add_argument(
        "--b0-estimation-error",
        type=parse_bool_arg,
        default=True,
        help="If true, the B0 conditioning channel uses a realistic estimated field (true field + estimator errors) instead of the oracle field.",
    )
    p.add_argument(
        "--b0-estimation-low-freq-scale",
        type=float,
        default=0.15,
        help="Scale of smooth low-frequency error added to the B0 conditioning field (fraction of max_shift).",
    )
    p.add_argument(
        "--b0-estimation-iid-scale",
        type=float,
        default=0.03,
        help="Scale of i.i.d. Gaussian noise added per-voxel to the B0 conditioning field (fraction of max_shift).",
    )
    p.add_argument(
        "--b0-estimation-patch-prob",
        type=float,
        default=0.2,
        help="Per-sample probability of injecting a regional unwrapping-failure patch into the B0 conditioning field.",
    )
    p.add_argument(
        "--b0-estimation-patch-magnitude-scale",
        type=float,
        default=0.5,
        help="Patch magnitude relative to max_shift when a B0 unwrapping-failure patch is sampled.",
    )

    # --- B1 inhomogeneity simulation -----------------------------------
    p.add_argument(
        "--b1-bias-min",
        type=float,
        default=0.7,
        help="Minimum multiplicative intensity factor used for synthetic B1 bias fields on MRI data.",
    )
    p.add_argument(
        "--b1-bias-max",
        type=float,
        default=1.3,
        help="Maximum multiplicative intensity factor used for synthetic B1 bias fields on MRI data.",
    )
    p.add_argument(
        "--b1-estimation-error",
        type=parse_bool_arg,
        default=True,
        help="If true, the B1 conditioning channel uses a realistic estimated map (true field smoothed + i.i.d. noise) instead of the oracle field.",
    )
    p.add_argument(
        "--b1-estimation-smoothing-kernel",
        type=int,
        default=7,
        help="Box-blur kernel size applied to the true B1 field to mimic SENSE/GRAPPA polynomial smoothing.",
    )
    p.add_argument(
        "--b1-estimation-iid-scale",
        type=float,
        default=0.05,
        help="i.i.d. measurement-noise scale on the B1 conditioning field (fraction of bias amplitude).",
    )

    # --- Metal artifact simulation --------------------------------------
    p.add_argument(
        "--metal-diameter-min",
        type=float,
        default=5.0,
        help="Minimum sampled synthetic metal object diameter in voxels.",
    )
    p.add_argument(
        "--metal-diameter-max",
        type=float,
        default=20.0,
        help="Maximum sampled synthetic metal object diameter in voxels.",
    )
    p.add_argument(
        "--metal-intensity-min",
        type=float,
        default=0.5,
        help="Minimum synthetic metal artifact intensity.",
    )
    p.add_argument(
        "--metal-intensity-max",
        type=float,
        default=1.0,
        help="Maximum synthetic metal artifact intensity.",
    )
    p.add_argument(
        "--metal-position-jitter",
        type=float,
        default=10.0,
        help="Maximum random offset in voxels from the volume center for the synthetic metal object.",
    )
    p.add_argument(
        "--metal-geometry-types",
        nargs="+",
        type=str,
        default=["sphere", "rod", "disk", "screw", "blob"],
        help="Implant geometries sampled during synthetic metal artifact generation.",
    )
    p.add_argument(
        "--metal-geometry-weights",
        nargs="+",
        type=float,
        default=[1.0, 1.0, 1.0, 1.0, 1.0],
        help="Sampling weights aligned with --metal-geometry-types.",
    )
    p.add_argument(
        "--metal-boundary-blur-sigma-min",
        type=float,
        default=0.5,
        help="Minimum Gaussian sigma used to soften the metal conditioning mask boundary (emulates segmenter blur).",
    )
    p.add_argument(
        "--metal-boundary-blur-sigma-max",
        type=float,
        default=2.0,
        help="Maximum Gaussian sigma used to soften the metal conditioning mask boundary.",
    )
    p.add_argument(
        "--metal-boundary-threshold-drift",
        type=float,
        default=0.15,
        help="Absolute random drift added to the soft metal conditioning mask to emulate under/over-segmentation.",
    )

    # --- Low-dose CT simulation ----------------------------------------
    p.add_argument(
        "--low-dose-fraction-min",
        type=float,
        default=0.02,
        help="Minimum CT dose fraction relative to the configured full-dose photon count.",
    )
    p.add_argument(
        "--low-dose-fraction-max",
        type=float,
        default=0.25,
        help="Maximum CT dose fraction relative to the configured full-dose photon count.",
    )
    p.add_argument(
        "--low-dose-full-dose-photons",
        type=float,
        default=100000.0,
        help="Incident detector photons at dose fraction 1.0 for synthetic low-dose CT.",
    )
    p.add_argument(
        "--low-dose-attenuation-scale",
        type=float,
        default=0.35,
        help="Scale mapping normalized CT attenuation to pseudo line integrals.",
    )
    p.add_argument(
        "--low-dose-electronic-noise-std",
        type=float,
        default=3.0,
        help="Detector electronic Gaussian noise standard deviation in photon-count units.",
    )
    p.add_argument(
        "--low-dose-detector-cross-talk",
        type=float,
        default=0.02,
        help="Fraction of detector signal shared with local neighbors for low-dose CT synthesis.",
    )
    p.add_argument(
        "--low-dose-dark-current-counts",
        type=float,
        default=0.0,
        help="Dark-field detector offset counts used before flat/dark correction.",
    )
    p.add_argument(
        "--low-dose-detector-gain-variation",
        type=float,
        default=0.0,
        help="Smooth flat-field gain variation standard deviation for low-dose CT synthesis.",
    )
    p.add_argument(
        "--low-dose-detector-gain-kernel-size",
        type=int,
        default=17,
        help="Odd 3D blur kernel size for smooth detector gain variation.",
    )
    p.add_argument(
        "--low-dose-simulate-noisy-calibration",
        type=parse_bool_arg,
        default=False,
        help="Whether to sample noisy flat/dark calibration frames for low-dose CT synthesis.",
    )
    p.add_argument(
        "--low-dose-max-intensity-noise-std",
        type=float,
        default=0.20,
        help="Normalizer for the low-dose CT noise conditioning map.",
    )

    # --- Validation / rollout -------------------------------------------
    p.add_argument(
        "--val-rollout-steps",
        type=int,
        default=8,
        help="Number of rollout steps used for validation and visualization",
    )
    p.add_argument(
        "--val-preview-keep-every",
        type=int,
        default=4,
        help="Sparse interval used for the validation visualization sample",
    )
    p.add_argument(
        "--val-preview-offset",
        type=int,
        default=0,
        help="Slice offset used for the validation visualization sample",
    )

    # --- Swin3D backbone -------------------------------------------------
    p.add_argument("--swin-stage-depths", nargs="+", type=int, default=[2, 2, 2, 2])
    p.add_argument("--swin-channels", nargs="+", type=int, default=None)
    p.add_argument("--swin-window-sizes", nargs="+", type=int, default=[4, 4, 2, 2])
    p.add_argument("--swin-drop-path-rate", type=float, default=0.2)
    p.add_argument(
        "--swin-upsample",
        type=str,
        default="linear",
        choices=["linear", "linear_attn"],
        help="Decoder upsample block type. Use linear_attn to enable Swin blocks in the decoder.",
    )
    p.add_argument("--swin-first-down-stride", type=int, default=2)
    p.add_argument("--swin-stem-transformer", type=parse_bool_arg, default=True)

    # --- SwinUNETR backbone ---------------------------------------------
    p.add_argument(
        "--swinunetr-feature-size",
        type=int,
        default=48,
        help="SwinUNETR feature size (must be divisible by 12)",
    )
    p.add_argument("--swinunetr-num-heads", nargs="+", type=int, default=[3, 6, 12, 24])
    p.add_argument("--swinunetr-window-size", type=int, default=7)
    p.add_argument(
        "--swinunetr-use-v2",
        type=parse_bool_arg,
        default=False,
        help="Use SwinUNETR v2 (adds residual conv block at each stage)",
    )
    p.add_argument(
        "--swinunetr-use-checkpoint",
        type=parse_bool_arg,
        default=False,
        help="Use gradient checkpointing in SwinUNETR",
    )
    p.add_argument(
        "--swinunetr-use-adaln",
        type=parse_bool_arg,
        default=True,
        help="Use adaLN-Zero conditioning inside SwinUNETR transformer blocks.",
    )

    # --- Logging ---------------------------------------------------------
    p.add_argument("--use-wandb", action="store_true")
    p.add_argument("--wandb-entity", type=str, default="woohye0n-seoul-national-university")
    p.add_argument("--wandb-project", type=str, default="woohyeon_med3d")
    p.add_argument("--wandb-run-name", type=str, default="")
    p.add_argument("--wandb-run-id", type=str, default="", help="Optional W&B run id used to resume a run.")
    p.add_argument("--wandb-resume", type=str, default="allow", help="W&B resume mode used with --wandb-run-id.")
    p.add_argument(
        "--wandb-log-every-steps",
        type=int,
        default=1,
        help="Log per-step W&B metrics every N optimizer steps. Use a larger value on DDP runs to reduce rank-0 stalls.",
    )

    return p


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()
