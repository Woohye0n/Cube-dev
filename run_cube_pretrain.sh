#!/usr/bin/env bash
# JEPA with a plain-Transformer backbone (I-JEPA), from scratch -- the ViT counterpart of the Swin v4.1 run
# (run_jepa_v4.sh, checkpoints/jepa_v41_261008_swinunetr_multiscale). Same entry point
# (cube.training.v2.jepa_clinical), corpus, v4.1 degradation tasks (ten until 10-23, eight now -- see below), degradation cache,
# balanced task assignment, global batch 48 (8 GPU x 6), 10 epochs, EMA 0.996 -> 0.9999,
# warmup 5% + cosine to 1%, wd 0.05, grad clip 1.0. What differs is the model
# (cube/models/vit_jepa.py):
#
#   encoder    DEFAULT Primus-M (user, 2026-10-18: "우리 실험을 Primus-M으로 돌리자"): the official
#              dynamic_network_architectures PrimusM encoder -- 8^3 patches, 864 dim, 16 EVA-02 blocks x 12
#              heads (SwiGLU, 3D RoPE + learned absolute positions, LayerScale 0.1), 151M -- on the whole
#              volume area-downsampled to 160^3 (Primus-M's input; 20^3 = 8000 tokens): the degradation is
#              synthesised on the full 256^3 volume exactly as in the Swin run (same parameters and cache),
#              then the degraded and the clean volume are both resized (user, 2026-10-18: resize, not crop
#              -- the Swin run had no spacing normalisation either, every volume squeezed whole into 256^3,
#              so the whole field of view is what it saw). CROP=160 RESIZE=0 = a random 160^3 window.
#              BACKBONE=vit VIT_PATCH=16 RESIZE=0 = the ViT-B/16 on the full 256^3 (4096 tokens, 88M).
#   masking    I-JEPA multi-block on the token grid: 4 target blocks of 15-20% of the grid each
#              (aspect 0.75-1.5), one context block of 85-100% minus every target token. The context
#              encoder runs on the remaining ~43% of tokens only.
#   predictor  narrow ViT, 384 dim, 6 blocks x 6 heads (11.3M), once per target block.
#   loss       smooth-L1 to the layer-normed EMA target features at the target tokens. As in the Swin
#              run, the context encoder gets the DEGRADED volume, the target encoder the CLEAN one.
#   schedule   (user, 2026-10-18: hyperparameters need not match the Swin; batch as efficient as possible;
#              5 epochs) 5 epochs, 12/rank = global 96 -> 14,441 steps/epoch, 72,205 steps. Per-rank batch
#              sweep on 8 GPUs (logs/bench_primus_bs/): 6/12/16 -> 37.2/37.4/39.1 samples/s, peak 118 GB at 12,
#              158 GB at 16, OOM at 24 -- the inline synthesis caps throughput (~0.15 s/sample on the slowest
#              rank), so 12 is the throughput plateau with memory to spare. lr 4e-4 (sqrt-scaled from 3e-4 at
#              48; Swin v4.1 5e-4 at 48). No weight decay on biases / norms / the absolute positions.
#              Validation and checkpoint every 5000 steps (~3.6 h; ~3.8 GB per checkpoint).
#
# One B200, batch 6, model step only: Primus-M 160^3 crop 380 ms / 36.8 GB (256^3 uncropped: 2059 ms /
# 145 GB); ViT-B/16 256^3 131 ms / 12.7 GB; Swin v4.1 ~2 s. The inline degradation synthesis (~0.85 s for
# the slowest rank at batch 6/rank) is the rest of each step.
#
#   RUN_NAME=... WANDB_RUN_ID=... LOG=logs/<run>.log \
#     setsid nohup bash scripts/run_with_restarts.sh run_cube_pretrain.sh > logs/<run>.restarts.log 2>&1 &
# Benchmark without weights or W&B:  CUBE_BENCH_MAX_STEPS=200 CUBE_STEP_TIMING_DIR=... USE_WANDB=0
#
# Resumes from checkpoints/<RUN_NAME>/latest.pt when it exists. Do not edit while a run uses it.
#
# 2026-10-23 (user: "primus-m으로 돌렸던 세팅에 v4.1의 열화를 지금처럼 8개만 쓰도록"): the v4.1 degradations at the
# v4.1 strength (base synthesis, base cache /tmp/cube_degcache, K=1) but 8 tasks as in v4.5 / v4.6 -- slice, MRI
# motion, B0, B1, metal, low dose, CT motion, Gibbs; no MRI wrap-around, no susceptibility (TASK_SAMPLING_WEIGHTS,
# 8 weights = task ids 0-7). Also --low-dose-full-dose-photons 1e7 as run_jepa_v4.sh since 10-21: the cache was
# built at 1e7, the trainer's CLI default is 1e5, so a cache miss was synthesised ~10x noisier. The default
# RUN_NAME moved to a new directory so a plain launch starts a new run instead of resuming the 10-task
# jepa_primusm_261018 (stopped at step 10111); that run resumes as it was with
# GEOM=resize256 RUN_NAME=jepa_primusm_261018 TASK_SAMPLING_WEIGHTS="1 1 1 1 1 1 1 1 1 1" LOW_DOSE_FULL_DOSE_PHOTONS=1e5.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="/home/jovyan/data-1/.conda/envs/woo/bin:${PATH}"

RUN_NAME="${RUN_NAME:-cube_pretrain}"   # Cube itself = checkpoints/jepa_primusm_ras2mm_261023 (this recipe, 55,495 steps)
# 2026-10-23 (user): GEOM=ras2mm (default) = CT-RATE + AbdomenAtlas3 (the CT volumes with a geometry record) +
# MR-RATE + OpenMind, every volume reformatted to RAS+, 2 mm isotropic, centre crop / pad 160^3 (the model
# input; RESIZE off), Primus-M with RoPE only (no absolute position embedding) and drop path 0.2, and the
# voxel-unit MRI degradations scaled to keep their millimetres (B0 shift, motion translations x0.45 = the
# loader's ~0.9 mm MRI grid / 2 mm). GEOM=resize256 = the earlier whole-volume setting (four manifests, 160^3
# area resize, absolute positions, drop path 0, voxel scale 1).
GEOM="${GEOM:-ras2mm}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29641}"
USE_WANDB="${USE_WANDB:-1}"
BATCH_SIZE="${BATCH_SIZE:-16}"          # Cube: 16 per GPU x 8, lr 5e-5, CT x 13 (its recorded args)
NUM_WORKERS="${NUM_WORKERS:-14}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
EPOCHS="${EPOCHS:-5}"
DDP_TIMEOUT_MINUTES="${DDP_TIMEOUT_MINUTES:-60}"
DATALOADER_TIMEOUT_SECONDS="${DATALOADER_TIMEOUT_SECONDS:-1200}"
VAL_EVERY_STEPS="${VAL_EVERY_STEPS:-5000}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-5000}"
VAL_RATIO="${VAL_RATIO:-0.01}"
LR="${LR:-5e-5}"
CT_SAMPLE_WEIGHT="${CT_SAMPLE_WEIGHT:-13}"
MOTION_ROTATION_STD="${MOTION_ROTATION_STD:-3}"
BALANCED_TASKS="${BALANCED_TASKS:-true}"
# 8 weights = tasks 0-7 (jepa_train grows the task list with the number of weights: 9 adds wrap-around, 10 susceptibility)
TASK_SAMPLING_WEIGHTS="${TASK_SAMPLING_WEIGHTS:-1 1 1 1 1 1 1 1}"
LOW_DOSE_FULL_DOSE_PHOTONS="${LOW_DOSE_FULL_DOSE_PHOTONS:-1e7}"
SKIP_GPU_CHECK="${SKIP_GPU_CHECK:-0}"   # 1 = start even when another job holds GPU memory (smoke tests)

# encoder / I-JEPA
BACKBONE="${BACKBONE:-primus}"        # primus | vit
PRIMUS_CONFIG="${PRIMUS_CONFIG:-M}"
if [[ "${GEOM}" == "ras2mm" ]]; then RESIZE="${RESIZE:-0}"; else RESIZE="${RESIZE:-160}"; fi   # whole-volume area resize (0 = off)
CROP="${CROP:-0}"                      # or a random CROP^3 window (exclusive with RESIZE)
VIT_PATCH="${VIT_PATCH:-8}"
VIT_DIM="${VIT_DIM:-768}"
VIT_DEPTH="${VIT_DEPTH:-12}"
VIT_HEADS="${VIT_HEADS:-12}"
if [[ "${GEOM}" == "ras2mm" ]]; then
  VIT_DROP_PATH="${VIT_DROP_PATH:-0.2}"; PRIMUS_ABS_POS="${PRIMUS_ABS_POS:-false}"
  REFORMAT_SPACING_MM="${REFORMAT_SPACING_MM:-2}"; REFORMAT_SIZE="${REFORMAT_SIZE:-160}"
  MR_VOXEL_SCALE="${MR_VOXEL_SCALE:-0.45}"
elif [[ "${GEOM}" == "resize256" ]]; then
  VIT_DROP_PATH="${VIT_DROP_PATH:-0.0}"; PRIMUS_ABS_POS="${PRIMUS_ABS_POS:-true}"
  REFORMAT_SPACING_MM="${REFORMAT_SPACING_MM:-0}"; REFORMAT_SIZE="${REFORMAT_SIZE:-0}"
  MR_VOXEL_SCALE="${MR_VOXEL_SCALE:-1}"
else echo "GEOM must be ras2mm or resize256, got ${GEOM}" >&2; exit 1; fi
B0_SHIFT_MIN="$(python3 -c "print(round(1 * ${MR_VOXEL_SCALE}, 4))")"
B0_SHIFT_MAX="$(python3 -c "print(round(8 * ${MR_VOXEL_SCALE}, 4))")"
export CUBE_MR_VOXEL_SCALE="${MR_VOXEL_SCALE}"
PRED_DIM="${PRED_DIM:-384}"
PRED_DEPTH="${PRED_DEPTH:-6}"
PRED_HEADS="${PRED_HEADS:-6}"
NUM_TARGETS="${NUM_TARGETS:-4}"
JEPA_EMA_MOMENTUM_START="${JEPA_EMA_MOMENTUM_START:-0.996}"
JEPA_EMA_MOMENTUM_END="${JEPA_EMA_MOMENTUM_END:-0.9999}"

ulimit -Sn 1048576 >/dev/null 2>&1 || true

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
# Batch 12/rank peaks at 118 GB of 178 (inline synthesis + model); keep the allocator from fragmenting
# (the batch-24 OOM had 24 GB reserved but unallocated).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# Degradation cache as v4.1: one realisation (K=1) per volume for low_dose, motion_ct and metal on /tmp.
export CUBE_DEGCACHE_ROOTS="${CUBE_DEGCACHE_ROOTS:-/tmp/cube_degcache}"
export CUBE_DEGCACHE_K="${CUBE_DEGCACHE_K:-1}"
export CUBE_DEGCACHE_TASKS="${CUBE_DEGCACHE_TASKS:-5,6,4}"
# NO_DEGRADATION=1 (user 2026-11-13: "열화 없이 I-JEPA 1ep만 돌려봐 원래 run의 에폭으로"): plain I-JEPA, the context encoder gets the clean
# volume too (jepa_train --no-degradation), and no cache root exists, so the dataset reads no cached degradation.
NO_DEGRADATION="${NO_DEGRADATION:-0}"
# GENERIC_DEGRADATION=1 (user 2026-11-22: the generic-augmentation baseline, "1~3만 쓰자"): Gaussian noise / Gaussian blur /
# low resolution on the context side instead of the clinical synthesis (jepa_train --generic-degradation,
# cube/data/generic_degradation.py); no cache either. Its run: EPOCHS=1 as NO_DEGRADATION's.
GENERIC_DEGRADATION="${GENERIC_DEGRADATION:-0}"
if [[ "${NO_DEGRADATION}" == "1" || "${GENERIC_DEGRADATION}" == "1" ]]; then
  export CUBE_DEGCACHE_ROOTS=/nonexistent/cube_degcache_off
fi

if [[ "${GEOM}" == "ras2mm" ]]; then
  CT_MANIFEST="${SCRIPT_DIR}/datasets/manifests/ct_geom_ctrate_aa3.txt"   # 46,390 CT-RATE + 8,779 AbdomenAtlas3
  MANIFESTS=(
    "${SCRIPT_DIR}/datasets/manifests/mr_rate_train.txt"
    "${SCRIPT_DIR}/datasets/manifests/openmind.txt"
    "${CT_MANIFEST}"
  )
else
  CT_MANIFEST="${SCRIPT_DIR}/datasets/manifests/ct_all.txt"
  MANIFESTS=(
    "${SCRIPT_DIR}/datasets/manifests/mr_rate_train.txt"
    "${SCRIPT_DIR}/datasets/manifests/openmind.txt"
    "${CT_MANIFEST}"
    "${SCRIPT_DIR}/datasets/manifests/downstream_seg_train.txt"
  )
fi
for path in "${MANIFESTS[@]}"; do
  [[ -s "${path}" ]] || { echo "Manifest missing/empty: ${path}" >&2; exit 1; }
done
DATA_ROOTS="$(IFS=,; echo "${MANIFESTS[*]}")"

EXTRA_ARGS=()
OWN_LATEST="${SCRIPT_DIR}/checkpoints/${RUN_NAME}/latest.pt"
[[ -f "${OWN_LATEST}" ]] && EXTRA_ARGS+=(--resume "${OWN_LATEST}")
[[ -n "${MAX_SAMPLES:-}" ]] && EXTRA_ARGS+=(--max-samples "${MAX_SAMPLES}")
[[ "${NO_DEGRADATION}" == "1" ]] && EXTRA_ARGS+=(--no-degradation)
[[ "${GENERIC_DEGRADATION}" == "1" ]] && EXTRA_ARGS+=(--generic-degradation)
[[ "${USE_WANDB}" == "1" ]] && EXTRA_ARGS+=(--use-wandb)
[[ -n "${WANDB_RUN_ID:-}" ]] && EXTRA_ARGS+=(--wandb-run-id "${WANDB_RUN_ID}" --wandb-resume allow)

echo "[launch] run=${RUN_NAME} gpus=${NPROC_PER_NODE} batch=${BATCH_SIZE} epochs=${EPOCHS} lr=${LR}" >&2
echo "[launch] backbone=${BACKBONE} primus=${PRIMUS_CONFIG} resize=${RESIZE} crop=${CROP} patch=${VIT_PATCH} (vit-only: dim=${VIT_DIM} depth=${VIT_DEPTH} heads=${VIT_HEADS}) | predictor dim=${PRED_DIM} depth=${PRED_DEPTH} | targets=${NUM_TARGETS} | ema ${JEPA_EMA_MOMENTUM_START}->${JEPA_EMA_MOMENTUM_END}" >&2
if [[ -f "${OWN_LATEST}" ]]; then echo "[launch] init: resuming ${OWN_LATEST}" >&2
else echo "[launch] init: from scratch (random weights)" >&2; fi
echo "[launch] degcache roots=${CUBE_DEGCACHE_ROOTS} K=${CUBE_DEGCACHE_K} tasks=${CUBE_DEGCACHE_TASKS} | balanced tasks ${BALANCED_TASKS}" >&2
echo "[launch] task weights: ${TASK_SAMPLING_WEIGHTS} | low-dose photons ${LOW_DOSE_FULL_DOSE_PHOTONS} | NO_DEGRADATION=${NO_DEGRADATION} GENERIC_DEGRADATION=${GENERIC_DEGRADATION}" >&2
echo "[launch] volumes: $(cat "${MANIFESTS[@]}" | wc -l) (CT $(wc -l < "${CT_MANIFEST}") x ${CT_SAMPLE_WEIGHT})" >&2
echo "[launch] geom ${GEOM}: reformat ${REFORMAT_SPACING_MM} mm / ${REFORMAT_SIZE}^3 (0 = off), Primus abs pos ${PRIMUS_ABS_POS}, drop path ${VIT_DROP_PATH}, MRI voxel scale ${MR_VOXEL_SCALE} (B0 shift ${B0_SHIFT_MIN}-${B0_SHIFT_MAX} vox)" >&2
# The GPUs must be idle: never preempt another job (the old free_gpus.sh step was removed 2026-11-14).
if [[ "${SKIP_GPU_CHECK}" != "1" ]] && nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000 {b = 1} END {exit !b}'; then
  echo "[fatal] a GPU holds another job's memory; wait for it (SKIP_GPU_CHECK=1 starts anyway)" >&2; exit 1
fi

PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}" torchrun \
  --nnodes=1 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="127.0.0.1:${MASTER_PORT}" \
  --rdzv_id="${RUN_NAME}" \
  -m cube.training.v2.jepa_clinical \
  --data-root "${DATA_ROOTS}" \
  --output-dir "${SCRIPT_DIR}/checkpoints/${RUN_NAME}" \
  --device cuda \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --amp-dtype bf16 \
  --lr "${LR}" \
  --min-lr-ratio 0.01 \
  --warmup-ratio 0.05 \
  --weight-decay 0.05 \
  --grad-clip 1.0 \
  --seed 42 \
  --val-ratio "${VAL_RATIO}" \
  --val-every-steps "${VAL_EVERY_STEPS}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --ct-sample-weight "${CT_SAMPLE_WEIGHT}" \
  --ddp-timeout-minutes "${DDP_TIMEOUT_MINUTES}" \
  --ddp-broadcast-buffers false \
  --dataloader-timeout-seconds "${DATALOADER_TIMEOUT_SECONDS}" \
  --input-depth 256 \
  --input-height 256 \
  --input-width 256 \
  --sparse-keep-levels 2 3 4 \
  --sparse-keep-weights 1 1 1 \
  --task-sampling-weights ${TASK_SAMPLING_WEIGHTS} \
  --wrap-acquisition 3d \
  --wrap-phase-encoding-axes \
  --metal-implant-types auto \
  --balanced-task-assignment "${BALANCED_TASKS}" \
  --motion-corrupt-min-pct 0 \
  --motion-corrupt-max-pct 30 \
  --motion-translation-std 10 \
  --motion-rotation-std "${MOTION_ROTATION_STD}" \
  --motion-nufft-eps 1e-6 \
  --motion-preserve-center-pct 0.07 \
  --motion-seg-min 1 \
  --motion-seg-max 8 \
  --motion-sampling-scheme piecewise_constant \
  --motion-freq-encoding-dims 0 1 2 \
  --b0-shift-min "${B0_SHIFT_MIN}" \
  --b0-shift-max "${B0_SHIFT_MAX}" \
  --b0-phase-encoding-dims 0 1 2 \
  --b1-bias-min 0.7 \
  --b1-bias-max 1.3 \
  --low-dose-fraction-min 0.05 \
  --low-dose-fraction-max 0.25 \
  --low-dose-full-dose-photons "${LOW_DOSE_FULL_DOSE_PHOTONS}" \
  --jepa-backbone "${BACKBONE}" \
  --primus-config "${PRIMUS_CONFIG}" \
  --primus-abs-pos "${PRIMUS_ABS_POS}" \
  --reformat-spacing-mm "${REFORMAT_SPACING_MM}" \
  --reformat-size "${REFORMAT_SIZE}" \
  --jepa-resize-size "${RESIZE}" \
  --jepa-crop-size "${CROP}" \
  --vit-patch-size "${VIT_PATCH}" \
  --vit-embed-dim "${VIT_DIM}" \
  --vit-depth "${VIT_DEPTH}" \
  --vit-num-heads "${VIT_HEADS}" \
  --vit-drop-path-rate "${VIT_DROP_PATH}" \
  --vit-pred-embed-dim "${PRED_DIM}" \
  --vit-pred-depth "${PRED_DEPTH}" \
  --vit-pred-num-heads "${PRED_HEADS}" \
  --ijepa-num-targets "${NUM_TARGETS}" \
  --ijepa-target-scale 0.15 0.2 \
  --ijepa-target-aspect 0.75 1.5 \
  --ijepa-context-scale 0.85 1.0 \
  --jepa-ema-momentum-start "${JEPA_EMA_MOMENTUM_START}" \
  --jepa-ema-momentum-end "${JEPA_EMA_MOMENTUM_END}" \
  --wandb-entity woohye0n-seoul-national-university \
  --wandb-project woohyeon_med3d \
  --wandb-run-name "${RUN_NAME}" \
  --wandb-log-every-steps 50 \
  --prefetch-factor "${PREFETCH_FACTOR}" \
  --pin-memory \
  "${EXTRA_ARGS[@]}"
