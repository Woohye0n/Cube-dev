#!/usr/bin/env bash
# GRPO for Cube-VL (finetune/cube_vl/grpo.py) after its SFT (run_cube_vl.sh STAGE=sft): report-list prompts (CT-RATE
# ctrate_report_list_train by default, MANIFESTS below), G 8 x 1 prompt per rank, lr 1e-6, max_new 896, reward 2 x set-F1
# of the <answer> block + a length band, no reference KL; the encoder trains at the SFT's 0.1x lr (FREEZE_ENCODER=1:
# LoRA + connectors only); EPOCHS epochs of the prompt set (default 5; MAX_STEPS=N = a fixed step count instead). The
# model shape comes from the SFT checkpoint. W&B (woohyeon_med3d, run = the output dir's name) unless USE_WANDB=0 /
# SMOKE=1. Sampling with the LoRA merged by default (grpo.py --merged-sampling, the policy gradient unmerged);
# MERGED_SAMPLING=0 = peft adapters in generate(). CUDA-graph decode by default too (grpo.py --graph-decode, needs
# merged sampling or LLM=full + seq generation: every token after the first drawn by a captured CUDA graph,
# finetune/cube_vl/graph_decode.py); GRAPH_DECODE=0 = generate()'s own decode loop.
# LLM=full (grpo.py --llm full): every LLM weight trains at LLM_LR (default = LR); sampling from bf16 copies of the fp32
# weights, CUDA-graph decode as above; latest.pt (with the optimizer) every SAVE_EVERY = 500 steps by default.
# LORA_ON_FULL=1 (grpo.py --lora-on-full): SFT_CKPT = a train.py --llm full checkpoint; its whole LLM becomes the frozen
# bf16 base and FRESH LoRA adapters (r 16 / alpha 32; B = 0, so step 0 = the SFT) train with the connectors and the
# encoder (LLM stays lora; merged sampling + CUDA-graph decode as usual). Checkpoints hold those only and name the base
# file (args llm_base: path, size, mtime, sha256): --resume and eval.py load it from there and stop when it is missing
# or changed.
#
#   RUN_NAME=<run> SFT_CKPT=checkpoints/vlm_q35p_qwen35_sft/step11734.pt LLM=full GPUS=0-7 bash run_cube_vl_grpo.sh
#   SMOKE=1 GPUS=0,1 RUN_NAME=<run> SFT_CKPT=... bash run_cube_vl_grpo.sh   (4 steps at the real G 8 / max_new 896: memory
#                                                         + s/step, log-prob check on the first 2, saves at 2 / 4)
# (the running full-LLM GRPO's own launcher with its recipe: logs/qwen35/grpo_full/launch.sh)
# Prompts are class-balanced by default (grpo.py --class-balance 1: every CT-RATE class equally often); CLASS_BALANCE=0
# = the manifest proportion. The same command again resumes <out>/latest.pt.
# MR-RATE: MANIFESTS may hold MR-RATE study records (mrrate_study_report_list_train: all sequences of a study, one image
# block each) next to CT-RATE's; rewards over each record's own label inventory, the MR length band from its targets
# (grpo.py --len-band-mr), class balance within each source, each keeping its share of the prompts (CLASS_BALANCE_MR =
# grpo.py --class-balance-mr, default CLASS_BALANCE; 1 is not reachable for MR-RATE under the cap -- the raking stops
# and warns -- 0.5 / 0.7 are; on a 0.05 grid 0.75 is the largest reached). NO_FINDING_MR = grpo.py
# --no-finding-share-mr rakes the MR-RATE no-finding share to that value instead of its natural 43.94 % (abnormal
# studies keep 2.02 findings):
#   SFT_CKPT=... MANIFESTS="finetune/vlm/data_meta/ctrate_report_list_train.jsonl \
#     finetune/vlm/data_meta/mrrate_study_report_list_train.jsonl" CLASS_BALANCE_MR=0.7 bash run_cube_vl_grpo.sh
# The vision layout (--grid-merge / --no-thumbnail / --keep-all-cells / --thumb-from-tile) comes from the SFT checkpoint.
# Generation-only batching (opt-in; benchmark wall time before using on a long run):
#   GEN_MODE=batched ROLLOUT_GROUP_SIZE=2 ... bash run_cube_vl_grpo.sh
# Groups of 2 training ranks send this step's vision features to one rank for generation; each rank still
# trains on its own 1 CT x G8, so the 8-GPU effective batch stays 8 CTs / 64 completions. No prefetched responses.
# Defaults seq / 1 keep the original path. Do not raise prompts-per-step or change GPUS when resuming for speed.
# SMOKE=1 uses a separate output; LOGPROB_CHECK=2 also enables the generation-vs-training check on a normal resume.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$REPO"
PYB="${PYB:-/home/jovyan/data-1/.venvs/qwen35/bin}"       # the qwen35 venv (woo + FLA): Qwen3.5 needs FLA
export PATH="$PYB:$PATH" PYTHONPATH="$REPO" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" HF_HOME=/home/jovyan/data-1/.cache/huggingface
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
SFT_CKPT="${SFT_CKPT:?set SFT_CKPT to the Cube-VL SFT checkpoint}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"; GPUS="${GPUS/0-7/0,1,2,3,4,5,6,7}"; PORT="${PORT:-29891}"
NPROC=$(awk -F, '{print NF}' <<< "$GPUS")
CLASS_BALANCE="${CLASS_BALANCE:-1}"; CLASS_BALANCE_CAP="${CLASS_BALANCE_CAP:-10}"
LLM="${LLM:-lora}"
if [[ "$LLM" == full ]]; then
  MERGED_SAMPLING=0; SAVE_EVERY="${SAVE_EVERY:-500}"
elif [[ "$LLM" != lora ]]; then
  echo "LLM must be lora or full, not $LLM" >&2; exit 1
fi
if [[ "${LORA_ON_FULL:-0}" == 1 ]]; then                   # fresh LoRA over a full SFT's LLM (grpo.py --lora-on-full)
  [[ "$LLM" == lora ]] || { echo "LORA_ON_FULL=1 trains LoRA adapters: LLM=lora, not $LLM" >&2; exit 1; }
fi
MANIFESTS="${MANIFESTS:-finetune/vlm/data_meta/ctrate_report_list_train.jsonl}"
RUN_NAME="${RUN_NAME:?set RUN_NAME (output checkpoints/<RUN_NAME>)}"
OUT="checkpoints/${RUN_NAME}${OUT_SUFFIX:-}"
ARGS=(--group-size "${GROUP_SIZE:-8}" --lr "${LR:-1e-6}"
      --gen-mode "${GEN_MODE:-seq}" --rollout-group-size "${ROLLOUT_GROUP_SIZE:-1}"
      --logprob-check "${LOGPROB_CHECK:-0}"
      --max-new-tokens "${MAX_NEW:-896}" --save-every "${SAVE_EVERY:-100}" --log-every "${LOG_EVERY:-10}"
      --min-block-rate "${MIN_BLOCK_RATE:-0.05}" --num-workers "${NUM_WORKERS:-4}"
      --class-balance "$CLASS_BALANCE" --class-balance-cap "$CLASS_BALANCE_CAP")
if [[ "${SMOKE:-0}" == 1 ]]; then
  OUT="checkpoints/${RUN_NAME}_smoke"
  ARGS+=(--max-steps 4 --logprob-check 2 --save-every 2 --log-every 1)
elif [[ -n "${MAX_STEPS:-}" ]]; then
  ARGS+=(--max-steps "$MAX_STEPS")
else
  ARGS+=(--epochs "${EPOCHS:-5}")
fi
[[ -n "${CLASS_BALANCE_MR:-}" ]] && ARGS+=(--class-balance-mr "$CLASS_BALANCE_MR")
[[ -n "${NO_FINDING_MR:-}" ]] && ARGS+=(--no-finding-share-mr "$NO_FINDING_MR")
[[ "${FREEZE_ENCODER:-0}" == 1 ]] && ARGS+=(--freeze-encoder)
[[ "${MERGED_SAMPLING:-1}" == 1 ]] && ARGS+=(--merged-sampling)
[[ "$LLM" == full ]] && ARGS+=(--llm full --llm-lr "${LLM_LR:-${LR:-1e-6}}")
[[ "${LORA_ON_FULL:-0}" == 1 ]] && ARGS+=(--lora-on-full)
[[ "${GRAPH_DECODE:-1}" == 1 && ( "${MERGED_SAMPLING:-1}" == 1 || "$LLM" == full ) && "${GEN_MODE:-seq}" == seq \
   && "${ROLLOUT_GROUP_SIZE:-1}" == 1 ]] && ARGS+=(--graph-decode)
[[ "${USE_WANDB:-1}" == 1 && "${SMOKE:-0}" != 1 ]] && ARGS+=(--use-wandb --wandb-run-name "$(basename "$OUT")")
for f in $MANIFESTS; do [[ -s "$f" ]] || { echo "manifest missing: $f" >&2; exit 1; }; done
[[ -s "$SFT_CKPT" ]] || { echo "SFT_CKPT not found: $SFT_CKPT" >&2; exit 1; }
busy=""                                                    # never evict a running job
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo 0)
  [[ "${used:-0}" -gt 2000 ]] && busy+="$g(${used}MiB) "
done
if [[ -n "$busy" && "${FORCE:-0}" != 1 ]]; then
  echo "aborting -- GPUs in use: $busy (FORCE=1 to ignore)" >&2; exit 1
fi
mkdir -p "$OUT" logs/cube_vl
[[ -s "$OUT/latest.pt" ]] && ARGS+=(--resume) && echo "[cube_vl_grpo] resuming $OUT/latest.pt" >&2
echo "[cube_vl_grpo] $(TZ=Asia/Seoul date '+%F %T KST') START gpus=$GPUS sft=$SFT_CKPT -> $OUT" | tee -a logs/cube_vl/master.log
set +e
CUDA_VISIBLE_DEVICES="$GPUS" python -m torch.distributed.run --nnodes=1 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port="$PORT" -m finetune.cube_vl.grpo --init-from "$SFT_CKPT" --output "$OUT" \
  --manifests $MANIFESTS "${ARGS[@]}" ${GRPO_ARGS:-} 2>&1 | tee -a "$OUT/train.log"
RC=${PIPESTATUS[0]}
echo "[cube_vl_grpo] $(TZ=Asia/Seoul date '+%F %T KST') END rc=$RC" | tee -a logs/cube_vl/master.log
exit $RC
