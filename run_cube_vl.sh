#!/usr/bin/env bash
# Cube-VL training: Qwen3.5-4B with the Cube encoder (cube/vlm/cube_vl.py, finetune/cube_vl/train.py), STAGE=align then
# STAGE=sft. The defaults are the recipe of the released Cube-VL (checkpoints/vlm_q35p_qwen35_sft/step11734.pt; its
# info.json holds every argument of the SFT):
#   align  1 epoch from Qwen3.5-4B + checkpoints/brats_cmp_assets/ours_final_step55495_target_encoder.pt: LoRA r16 / a32 on
#          the LLM (lr 1e-5), connectors at lr 1e-3, the encoder at 0.1 x; cost table finetune/cube_vl/layout_costs/align.jsonl.
#   sft    3 epochs from the align's latest.pt: every LLM weight trained (fp32 masters, lr 1e-5), connectors 2e-4, the
#          encoder 0.1 x; latest.pt every 250 steps, step files every 0.5 epoch; cost table layout_costs/sft.jsonl.
# Both: 12 sources (finetune/vlm/data_meta/<source>_train.jsonl, its _val.jsonl where present) with the stage's weights,
# batch 2 per GPU on 8 GPUs, up to 32 2-mm tiles (tile rule ceil, raster sar) + the thumbnail from a tile, 20,480 tokens.
# The released SFT ran 11,734 steps, not 11,226: a resume (fixed since) replayed 508 steps and INSERT_STEPS=8000:1:1250:508
# (train.py --insert-steps) then trained the 508 it had skipped; a clean run needs neither.
#
#   RUN_NAME=cube_vl STAGE=align bash run_cube_vl.sh     -> checkpoints/cube_vl_align
#   RUN_NAME=cube_vl STAGE=sft bash run_cube_vl.sh       -> checkpoints/cube_vl_sft (init checkpoints/cube_vl_align/latest.pt)
# Env: GPUS (0-7), PORT, INIT_FROM (sft: another init), RESUME=1 (from <out>/latest.pt), INSERT_STEPS, SMOKE=1 (5 steps,
# batch 1, into <out>_smoke), USE_WANDB (1; project woohyeon_med3d), TRAIN_ARGS (appended), PYB (the qwen35 venv: woo +
# flash-linear-attention 0.6.0), MODEL_ID (the Qwen3.5-4B snapshot in the data-1 HF cache). A run into an output that
# already holds train_log.jsonl stops at once unless RESUME=1. Each run keeps its Triton cache under /tmp/cube_triton.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$REPO"
PYB="${PYB:-/home/jovyan/data-1/.venvs/qwen35/bin}"
MODEL_ID="${MODEL_ID:-/home/jovyan/data-1/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"
export PATH="$PYB:$PATH" PYTHONPATH="$REPO" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" HF_HOME=/home/jovyan/data-1/.cache/huggingface
STAGE="${STAGE:?align|sft}"; GPUS="${GPUS:-0,1,2,3,4,5,6,7}"; PORT="${PORT:-29871}"
GPUS="${GPUS/0-7/0,1,2,3,4,5,6,7}"
NPROC=$(awk -F, '{print NF}' <<< "$GPUS")
RUN_NAME="${RUN_NAME:-cube_vl}"
export TRITON_HOME="${TRITON_HOME:-/tmp/cube_triton/${RUN_NAME}_${STAGE}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$TRITON_HOME/cache}"
mkdir -p "$TRITON_CACHE_DIR"

D=finetune/vlm/data_meta
SRC=(radgenome_region mrrate_study_report_list rad3d ctrate_report_list inspect_report amos merlin_report petwb
     ctrate_yesno_terse ctrate_yesno_sent dtv2 aa3_report)
COMMON=(--max-length 20480 --max-tiles 32 --thumb-from-tile --series-random --loss-on-labels-only --tile-rule ceil
        --raster sar --balance-ranks --pair-by-length)
if [[ "$STAGE" == align ]]; then
  W=(0.1 1.5 0.7 2.0 5.0 6.0 6.0 20.0 0.3 0.5 0.1 6.0)
  RECIPE=(--lr 0.001 --llm-ckpt-max-tokens 12288 --cost-table finetune/cube_vl/layout_costs/align.jsonl)
elif [[ "$STAGE" == sft ]]; then
  W=(0.1 1.5 1.0 2.0 3.0 5.0 5.0 10.0 0.1 0.25 0.25 5.0)
  RECIPE=(--epochs 3.0 --lr 0.0002 --llm full --llm-ckpt-max-tokens 6144 --encoder-ckpt-max-tiles 2 --rotate-fractions
          --save-every 250 --keep-every-epochs 0.5 --cost-table finetune/cube_vl/layout_costs/sft.jsonl
          --init-from "${INIT_FROM:-checkpoints/${RUN_NAME}_align/latest.pt}")
else
  echo "[fatal] STAGE must be align or sft, got $STAGE" >&2; exit 2
fi
MAN=(); VAL=()
for s in "${SRC[@]}"; do
  [[ -s "$D/${s}_train.jsonl" ]] || { echo "[fatal] no $D/${s}_train.jsonl" >&2; exit 2; }
  MAN+=("$D/${s}_train.jsonl")
  [[ -s "$D/${s}_val.jsonl" ]] && VAL+=("$D/${s}_val.jsonl")
done
OUT="checkpoints/${RUN_NAME}_${STAGE}"
EXTRA=()
[[ "${RESUME:-0}" == 1 ]] && EXTRA+=(--resume)
[[ -n "${INSERT_STEPS:-}" ]] && EXTRA+=(--insert-steps "$INSERT_STEPS")
if [[ "${SMOKE:-0}" == 1 ]]; then
  OUT="${OUT}_smoke"
  EXTRA+=(--max-steps 5 --batch-size 1 --grad-accum 2 --log-every 1 --val-every 5 --val-examples 8 --num-workers 4)
fi
[[ "${USE_WANDB:-1}" == 1 && "${SMOKE:-0}" != 1 ]] && EXTRA+=(--use-wandb --wandb-run-name "$(basename "$OUT")")
mkdir -p "$OUT"
echo "[cube_vl] $(TZ=Asia/Seoul date '+%F %T KST') START stage=$STAGE gpus=$GPUS -> $OUT"
set +e                                     # a failed run still gets its END line
# not GNU tee: tee_resilient.py keeps the training alive when data-1 is full (the lines it cannot write go to the /tmp copy)
CUDA_VISIBLE_DEVICES="$GPUS" python -m torch.distributed.run --nnodes=1 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port="$PORT" -m finetune.cube_vl.train --stage "$STAGE" --backbone qwen35 \
  --model-id "$MODEL_ID" --manifests "${MAN[@]}" --manifest-weights "${W[@]}" --val-manifests "${VAL[@]}" \
  --output "$OUT" "${COMMON[@]}" "${RECIPE[@]}" "${EXTRA[@]}" ${TRAIN_ARGS:-} 2>&1 \
  | python3 -I scripts/tee_resilient.py "$OUT/train.log" "/tmp/cube_ckpt_fallback/$(basename "$OUT")/train.log"
RC=${PIPESTATUS[0]}
echo "[cube_vl] $(TZ=Asia/Seoul date '+%F %T KST') END stage=$STAGE rc=$RC"
exit $RC
