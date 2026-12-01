#!/usr/bin/env bash
# Fine-tune the Cube encoder on a classification task (finetune/classification; tasks: adni adni_cn_ad ccii inspect
# lidc). Global batch 16 on the given GPUs; the recipe and outputs are described in finetune/classification/train.py.
#
#   TASK=adni GPUS=0,1 bash run_classification.sh                        -> logs/classification/adni
# Env: RESUME=1 continues <out>/latest.pt; OUT=<dir>; WEIGHTS=<encoder .pt / .safetensors, or none>; TRAIN_ARGS
# (appended, e.g. "--stop-after 20 --max-eval-cases 16" for a smoke test); PYB = the python environment's bin directory.
# Caches: python -m finetune.classification.prepare --task <task> (adni needs --adni-root, ccii --ccii-splits).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$REPO"
PYB="${PYB:-/home/jovyan/data-1/.conda/envs/woo/bin}"
export PATH="$PYB:$PATH" PYTHONPATH="$REPO" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-2}"
TASK="${TASK:?adni|adni_cn_ad|ccii|inspect|lidc}"; GPUS="${GPUS:?e.g. 0,1}"; PORT="${PORT:-29621}"
CACHE="finetune/data/cache/${TASK}_2mm"
OUT="${OUT:-logs/classification/${TASK}}"
[[ -s "$CACHE/READY.json" ]] || {
  echo "[fatal] no cache $CACHE (python -m finetune.classification.prepare --task $TASK)" >&2; exit 2; }
NPROC=$(awk -F, '{print NF}' <<< "$GPUS")
(( 16 % NPROC == 0 )) || { echo "[fatal] the global batch 16 needs a GPU count that divides 16" >&2; exit 2; }
EXTRA=()
[[ "${RESUME:-0}" == 1 ]] && EXTRA+=(--resume)
[[ -n "${WEIGHTS:-}" ]] && EXTRA+=(--weights "$WEIGHTS")
mkdir -p "$OUT"
echo "[classification] $(date '+%F %T') START $TASK gpus=$GPUS -> $OUT"
set +e
CUDA_VISIBLE_DEVICES="$GPUS" python -m torch.distributed.run --nnodes=1 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port="$PORT" -m finetune.classification.train --task "$TASK" --output "$OUT" \
  "${EXTRA[@]}" ${TRAIN_ARGS:-} >> "$OUT/train.log" 2>&1
RC=$?
set -e
SUMMARY=$(python -c "import json; b = json.load(open('$OUT/results.json'))['best']
print(f\"best step {b['step']} test AUC {100 * b['test']['macro_auc']:.2f}\")" 2>/dev/null || true)
echo "[classification] $(date '+%F %T') END $TASK rc=$RC $SUMMARY"
exit $RC
