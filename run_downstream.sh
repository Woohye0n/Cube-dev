#!/usr/bin/env bash
# Downstream evaluation of a pretrained encoder: the fine-tuning table (tab:supp_ft_tasks without ADNI) and ROOD-MRI by
# severity, as run for the generic-degradation baseline on 2026-11-22/23 (its records were deleted on 2026-11-25).
#   BraTS21, MSD Hippocampus, MSD Heart, MM-WHS at 1 mm; AMOS, LiTS, MSD Lung, MSD HVS at 2 mm (run_segmentation.sh);
#   INSPECT (run_classification.sh); ROOD-MRI hippocampus 1 mm (run_segmentation.sh), then its 55 degraded test sets by
#   finetune.segmentation.rood on best.pt.
# Each task runs on one lane (default two 4-GPU halves, global batch 16 = 4 x 4); a lane takes the next task of JOBS when
# it frees. A task without results.json is resumed once (RESUME=1). Then python -m finetune.summarize -> <OUT>/summary.md.
#
#   WEIGHTS=<encoder> OUT=<dir> bash run_downstream.sh
#   (the encoder: scripts/release/export_jepa_target_encoder.py <run>/step<N>.pt --expect-step <N> --out <encoder.pt>
#    --check-build, or the release's cube_encoder.safetensors)
# Env: JOBS (default the table: "seg:brats21:1 ... cls:inspect:2 seg:rood:1", kind:task:spacing); LANES (default
# "0,1,2,3:29521 4,5,6,7:29522", gpus:port per lane); TRAIN_ARGS / ROOD_ARGS (appended to the trainers / rood.py; a
# smoke test: TRAIN_ARGS="--stop-after 2 --max-eval-cases 1" ROOD_ARGS="--limit 1"); PYB = the python environment's bin.
# Caches first (CPU, resumable): python -m finetune.segmentation.prepare --task <task> --spacing <s>,
# python -m finetune.classification.prepare --task inspect (the launcher stops if one is missing).
# Outputs: <OUT>/<task>_<s>mm/ (segmentation), <OUT>/inspect/, <OUT>/rood_1mm/rood_best/, <OUT>/run.log.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$REPO"
PYB="${PYB:-/home/jovyan/data-1/.conda/envs/woo/bin}"
export PATH="$PYB:$PATH" PYTHONPATH="$REPO" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYB TRAIN_ARGS="${TRAIN_ARGS:-}"
WEIGHTS="${WEIGHTS:?the encoder to evaluate}"; OUT="${OUT:?output folder}"
read -r -a JOBS <<< "${JOBS:-seg:brats21:1 seg:hippocampus:1 seg:heart:1 seg:mmwhs:1 seg:amos:2 seg:lits:2 seg:lung:2 seg:hvs:2 cls:inspect:2 seg:rood:1}"
read -r -a LANES <<< "${LANES:-0,1,2,3:29521 4,5,6,7:29522}"
mkdir -p "$OUT"
[[ -s "$WEIGHTS" ]] || { echo "[fatal] no encoder $WEIGHTS" >&2; exit 2; }

say() { echo "[downstream $(date '+%F %T')] $*" | tee -a "$OUT/run.log"; }
missing=0
for job in "${JOBS[@]}"; do
  IFS=: read -r kind task sp <<< "$job"
  if [[ "$kind" == seg ]]; then c="finetune/data/cache/${task}_${sp}mm"; p="python -m finetune.segmentation.prepare --task $task --spacing $sp"
  else c="finetune/data/cache/${task}_2mm"; p="python -m finetune.classification.prepare --task $task"; fi
  [[ -s "$c/READY.json" ]] || { echo "[fatal] no cache $c: $p" >&2; missing=1; }
done
(( missing == 0 )) || exit 2

rm -f "$OUT/queue.idx"
pop() {   # the next job, or nothing when the queue is empty
  exec 9>> "$OUT/queue.lock"
  flock 9
  local i; i=$(cat "$OUT/queue.idx" 2>/dev/null || echo 0)
  if (( i < ${#JOBS[@]} )); then echo $((i + 1)) > "$OUT/queue.idx"; echo "${JOBS[$i]}"; fi
  flock -u 9
}
run_job() {   # run_job <kind> <task> <spacing> <out> <gpus> <port> <resume>
  if [[ "$1" == seg ]]; then
    TASK=$2 SPACING=$3 OUT="$4" GPUS=$5 PORT=$6 WEIGHTS="$WEIGHTS" RESUME=$7 bash run_segmentation.sh
  else
    TASK=$2 OUT="$4" GPUS=$5 PORT=$6 WEIGHTS="$WEIGHTS" RESUME=$7 bash run_classification.sh
  fi
}
rood_scores() {   # rood_scores <run> <gpus> <port>: the 55 sets on best.pt; resumable, so one retry
  local n try; n=$(awk -F, '{print NF}' <<< "$2")
  for try in 1 2; do
    CUDA_VISIBLE_DEVICES="$2" python -m torch.distributed.run --nnodes=1 --nproc_per_node="$n" --master_addr=127.0.0.1 \
      --master_port="$3" -m finetune.segmentation.rood --run-dir "$1" --ckpt best.pt ${ROOD_ARGS:-} \
      >> "$1/rood_best.log" 2>&1 && break
  done
  [[ -s "$1/rood_best/summary.json" ]] && say "rood best.pt scored" || say "rood best.pt FAILED (see $1/rood_best.log)"
}
lane() {   # lane <gpus> <port>
  local job kind task sp out
  while job=$(pop) && [[ -n "$job" ]]; do
    IFS=: read -r kind task sp <<< "$job"
    out="$OUT/$task"; [[ "$kind" == seg ]] && out="$OUT/${task}_${sp}mm"
    say "START $task $sp mm gpus=$1"
    run_job "$kind" "$task" "$sp" "$out" "$1" "$2" 0 >> "$OUT/lanes.log" 2>&1
    if [[ ! -s "$out/results.json" ]]; then
      say "$task: no results.json; resuming once"
      run_job "$kind" "$task" "$sp" "$out" "$1" "$2" 1 >> "$OUT/lanes.log" 2>&1
    fi
    if [[ -s "$out/results.json" ]]; then
      say "END $task ok"
      [[ "$task" == rood ]] && rood_scores "$out" "$1" "$2"
    else say "END $task FAILED"; fi
  done
}

say "encoder $WEIGHTS; jobs ${JOBS[*]}; lanes ${LANES[*]}"
for l in "${LANES[@]}"; do lane "${l%%:*}" "${l##*:}" & done
wait
rm -f "$OUT/queue.idx" "$OUT/queue.lock"
python -m finetune.summarize "$OUT" > /dev/null 2>> "$OUT/run.log"
say "done: $OUT/summary.md"
