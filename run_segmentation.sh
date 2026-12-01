#!/usr/bin/env bash
# Fine-tune the Cube encoder on a segmentation task (finetune/segmentation; tasks: brats21 mmwhs hippocampus heart amos
# btcv rood lits lung hvs). Global batch 16 on the given GPUs (16 / #GPUs crops each); the recipe and outputs are
# described in finetune/segmentation/train.py.
#
#   TASK=brats21 GPUS=0,1,2,3 bash run_segmentation.sh                 -> logs/segmentation/brats21_1mm
#   TASK=brats21 SPACING=2 GPUS=4,5,6,7 PORT=29522 bash run_segmentation.sh
# Env: PREPARE=1 builds a missing cache first (CPU, PREP_WORKERS processes); RESUME=1 continues <out>/latest.pt;
# OUT=<dir>; WEIGHTS=<encoder .pt / .safetensors, or none>; TRAIN_ARGS (appended, e.g. "--stop-after 20
# --max-eval-cases 2" for a smoke test); PYB = the python environment's bin directory.
# After a rood run, the 55 ROOD-MRI degraded test sets: python -m finetune.segmentation.rood --run-dir <out>
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$REPO"
PYB="${PYB:-/home/jovyan/data-1/.conda/envs/woo/bin}"
export PATH="$PYB:$PATH" PYTHONPATH="$REPO" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-2}"
TASK="${TASK:?brats21|mmwhs|hippocampus|heart|amos|btcv|rood|lits|lung|hvs}"; GPUS="${GPUS:?e.g. 0,1,2,3}"
PORT="${PORT:-29521}"
SPACING="${SPACING:-$(python -c "from finetune.segmentation.tasks import TASKS; print(f'{TASKS[\"$TASK\"].spacing:g}')")}"
CACHE="finetune/data/cache/${TASK}_${SPACING}mm"
OUT="${OUT:-logs/segmentation/${TASK}_${SPACING}mm}"
if [[ ! -s "$CACHE/READY.json" ]]; then
  [[ "${PREPARE:-0}" == 1 ]] || {
    echo "[fatal] no cache $CACHE (PREPARE=1, or python -m finetune.segmentation.prepare --task $TASK --spacing $SPACING)" >&2
    exit 2; }
  python -m finetune.segmentation.prepare --task "$TASK" --spacing "$SPACING" --workers "${PREP_WORKERS:-16}"
fi
NPROC=$(awk -F, '{print NF}' <<< "$GPUS")
(( 16 % NPROC == 0 )) || { echo "[fatal] the global batch 16 needs a GPU count that divides 16" >&2; exit 2; }
EXTRA=()
[[ "${RESUME:-0}" == 1 ]] && EXTRA+=(--resume)
[[ -n "${WEIGHTS:-}" ]] && EXTRA+=(--weights "$WEIGHTS")
mkdir -p "$OUT"
echo "[segmentation] $(date '+%F %T') START $TASK ${SPACING} mm gpus=$GPUS -> $OUT"
set +e
CUDA_VISIBLE_DEVICES="$GPUS" python -m torch.distributed.run --nnodes=1 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port="$PORT" -m finetune.segmentation.train --task "$TASK" --spacing "$SPACING" \
  --output "$OUT" "${EXTRA[@]}" ${TRAIN_ARGS:-} >> "$OUT/train.log" 2>&1
RC=$?
set -e
SUMMARY=$(python -c "import json; b = json.load(open('$OUT/results.json'))['best']
print(f\"best step {b['step']} test {100 * b['test']['mean_fg']:.2f}\")" 2>/dev/null || true)
echo "[segmentation] $(date '+%F %T') END $TASK rc=$RC $SUMMARY"
exit $RC
