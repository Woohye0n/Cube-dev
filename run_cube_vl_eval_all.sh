#!/bin/bash
# Every Cube-VL benchmark on one checkpoint, scored: the evaluation behind Cube-VL's reported numbers (tag q35_sft_s11734).
#  (1) run_cube_vl_eval.sh: DTV2, CT-RATE report list (val), MR-RATE study reports (val), Merlin (test), INSPECT (test),
#      AMOS-MM reports + multiple choice (val);
#  (2) run_cube_vl_benchmarks.sh: NeuroQA (scored there) and SGMRI-VQA (256 / 32 new tokens);
#  (3) the MR-RATE predictions on the 150 val studies held out from MedARC (<tag>_x150);
#  (4) GREEN of the six report files by vLLM (scripts/eval/green_vllm.py, green_max.py: the 1,280-token and the official budget);
#  (5) RadEval (BLEU / ROUGE-L / BERTScore, RadGraph-F1) on 8 GPU shards, merged;
#  (6) METEOR (CT-RATE, MR-RATE + 150), the AMOS-MM scores, SGMRI-VQA with and without the local judge (Qwen3.8-27B).
#
#   bash run_cube_vl_eval_all.sh                                  # Cube-VL: checkpoints/vlm_q35p_qwen35_sft/step11734.pt
#   CKPT=<step.pt> T=<prefix>_<name> bash run_cube_vl_eval_all.sh  # another checkpoint (tag = T)
# Needs 8 idle GPUs (waits for them) and the environments: the qwen35 venv (inference), woo (scoring), /tmp/cube_vllm
# (vLLM for GREEN and the judge), /home/jovyan/data-1/.venvs/radeval (RadEval 2.2.1), Java in /tmp/cube_java (METEOR).
# Results under finetune/results_vlm and finetune/results_report; status lines in logs/cube_vl_eval/eval_all_<tag>.log.
# A rerun resumes (the launchers skip finished shards). touch logs/cube_vl_eval/STOP = no further step.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 1
CKPT="${CKPT:-checkpoints/vlm_q35p_qwen35_sft/step11734.pt}"
T="${T:-q35_sft_s11734}"
E=$ROOT/logs/cube_vl_eval
RR=finetune/results_report
B=$RR/benchmarks
QPY=/home/jovyan/data-1/.venvs/qwen35/bin/python
WPY=/home/jovyan/data-1/.conda/envs/woo/bin/python
VP=/tmp/cube_vllm/bin/python
RV=/home/jovyan/data-1/.venvs/radeval/bin/python
CT=ctrate_report_list_val
MR=mrrate_study_report_list_val
export PATH="/home/jovyan/data-1/.conda/envs/woo/bin:$PATH" PYTHONPATH=$ROOT
export HF_HOME=/home/jovyan/data-1/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
export TRITON_HOME=/tmp/cube_triton/cube_vl_eval TRITON_CACHE_DIR=/tmp/cube_triton/cube_vl_eval/cache
mkdir -p "$E" "$TRITON_CACHE_DIR" "$RR/radeval_work"
say() { echo "$(TZ=Asia/Seoul date '+%F %T KST') $*" | tee -a "$E/eval_all_$T.log"; }
stop() { if [[ -e "$E/STOP" ]]; then say "STOP file: ending"; exit 0; fi; }
free_gpus() {                                                      # two idle readings in a row, a minute apart
  local ok=0
  while :; do
    if [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l) == 0 ]]; then
      ok=$((ok + 1)); [[ $ok -ge 2 ]] && return 0
    else ok=0; fi
    sleep 60
  done
}
[[ -s "$CKPT" ]] || { say "no $CKPT"; exit 1; }
NAME=${T##*_}; PREFIX=${T%_*}                                       # run_cube_vl_eval.sh names a tag <TAG>_<name>

x150() {                                                            # its MR-RATE predictions on the 150 MedARC-held-out studies
  "$WPY" - "$T" <<'PY'
import json, os, sys
from pathlib import Path
t, pred = sys.argv[1], Path("finetune/results_report/predictions")
keep = {x["id"] for x in json.load(open("finetune/vlm/data_meta/mrrate_study_report_list_val_x150_ids.json"))}
rows = [json.loads(line) for line in open(pred / f"mrrate_study_report_list_val_{t}.jsonl")]
sub = [r for r in rows if str(r.get("study_uid", "")).split(":")[-1].replace("study_", "") in keep]
assert len(sub) == len(keep) == 150, (len(sub), len(keep))
out = pred / f"mrrate_study_report_list_val_{t}_x150.jsonl"
tmp = out.with_name(out.name + ".tmp")
tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sub))
os.replace(tmp, out)
print(out, len(sub))
PY
}

green() {                                                           # GREEN of the six report files by vLLM, then fill / merge
  local WK=$RR/green/max_work_$T reps=() ds g p bad=0 pids=()
  for ds in $CT $MR merlin_report_test inspect_report_test amosmm_report_val; do reps+=("$RR/predictions/${ds}_$T.jsonl"); done
  reps+=("$RR/predictions/${MR}_${T}_x150.jsonl")
  TOKENIZERS_PARALLELISM=true CUDA_VISIBLE_DEVICES= "$WPY" scripts/eval/green_vllm.py prep --reports "${reps[@]}" --work-dir "$WK" >> "$E/green_$T.out" 2>&1 \
    || { say "GREEN prep failed"; return 1; }
  for g in 0 1 2 3 4 5 6 7; do
    ( cd "$WK" && PATH=/tmp/cube_vllm/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 CUDA_VISIBLE_DEVICES=$g VLLM_NO_USAGE_STATS=1 \
        DO_NOT_TRACK=1 "$VP" "$ROOT/scripts/eval/green_vllm.py" run --gpu "$g" --n-gpus 8 --gpu-mem 0.90 --work-dir "$ROOT/$WK" ) >> "$ROOT/$WK/vllm_g$g.log" 2>&1 &
    pids+=($!)
    sleep 5
  done
  for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
  [[ $bad == 0 ]] || { say "GREEN: $bad vLLM engines failed"; return 1; }
  TOKENIZERS_PARALLELISM=true CUDA_VISIBLE_DEVICES= "$WPY" scripts/eval/green_vllm.py post --round 9 --work-dir "$WK" >> "$E/green_$T.out" 2>&1 \
    || { say "GREEN post failed"; return 1; }
  CUDA_VISIBLE_DEVICES= "$WPY" scripts/eval/green_max.py fill --reports "${reps[@]}" --work-dir "$WK" >> "$E/green_$T.out" 2>&1 \
    && CUDA_VISIBLE_DEVICES= "$WPY" scripts/eval/green_max.py merge --reports "${reps[@]}" >> "$E/green_$T.out" 2>&1 || { say "GREEN fill / merge failed"; return 1; }
}

radeval() {                                                         # RadEval row metrics on 8 GPU shards, then the merges
  local g p bad=0 pids=() ds
  for g in 0 1 2 3 4 5 6 7; do
    ( cd "$RR/radeval_work" \
        && CUDA_VISIBLE_DEVICES=$g "$RV" "$ROOT/scripts/eval/score_radeval.py" --ds "$CT" --tags "$T" --metrics bertscore --shard "$g" --num-shards 8 \
        && CUDA_VISIBLE_DEVICES=$g "$RV" "$ROOT/scripts/eval/score_radeval.py" --ds "$MR" --tags "$T" "${T}_x150" --shard "$g" --num-shards 8 \
        && for ds in merlin_report_test inspect_report_test amosmm_report_val; do
             CUDA_VISIBLE_DEVICES=$g "$RV" "$ROOT/scripts/eval/score_radeval.py" --ds "$ds" --tags "$T" --shard "$g" --num-shards 8 || exit 1; done ) \
      >> "$E/radeval_${T}_g$g.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
  ( cd "$RR/radeval_work" && CUDA_VISIBLE_DEVICES= "$RV" "$ROOT/scripts/eval/score_radeval.py" --ds "$CT" --tags "$T" --merge --num-shards 8 \
      && CUDA_VISIBLE_DEVICES= "$RV" "$ROOT/scripts/eval/score_radeval.py" --ds "$MR" --tags "$T" "${T}_x150" --merge --num-shards 8 \
      && for ds in merlin_report_test inspect_report_test amosmm_report_val; do
           CUDA_VISIBLE_DEVICES= "$RV" "$ROOT/scripts/eval/score_radeval.py" --ds "$ds" --tags "$T" --merge --num-shards 8 || exit 1; done ) \
    >> "$E/radeval_${T}_merge.log" 2>&1 || bad=$((bad + 1))
  [[ $bad == 0 ]] || { say "RadEval: $bad failures"; return 1; }
}

sgmri_score() {                                                     # scores without a judge, the judge prompts, the judge, judged scores
  local J=$B/sgmri/judge W=$E/judge_$T g p bad=0 pids=() n
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=0 "$WPY" scripts/eval/score_sgmri.py --tag "$T" --judge none > "$B/sgmri_$T.nojudge.score.txt" 2>&1 \
    && CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=0 "$WPY" scripts/eval/score_sgmri.py --tag "$T" --judge collect > "$B/sgmri_$T.collect.txt" 2>&1 \
    || { say "SGMRI scorer failed, $B/sgmri_$T.*.txt"; return 1; }
  mkdir -p "$W" "$J"; touch "$J/replies.jsonl"
  n=$("$WPY" - "$B/sgmri/${T}_judge_prompts.jsonl" "$W/prompts.jsonl" "$J/replies.jsonl" <<'PY'
import json, sys
src, out, old = sys.argv[1], sys.argv[2], sys.argv[3:]
done = {json.loads(line)["key"] for f in old for line in open(f) if line.strip()}
new = {}
for line in open(src):
    r = json.loads(line)
    if r["key"] not in done:
        new.setdefault(r["key"], line)
open(out, "w").write("".join(new.values()))
print(len(new))
PY
  ) || { say "judge prompts failed"; return 1; }
  say "SGMRI: $n prompts to judge"
  if [[ "$n" != 0 ]]; then
    for g in 0 1 2 3 4 5 6 7; do
      PATH=/tmp/cube_vllm/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 CUDA_VISIBLE_DEVICES=$g VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
        "$VP" scripts/eval/sgmri_judge_vllm.py --prompts "$W/prompts.jsonl" --out "$W/replies_s$g.jsonl" --shard "$g" --num-shards 8 >> "$W/judge_s$g.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || bad=$((bad + 1)); done
    [[ $bad == 0 ]] || { say "judge: $bad engines failed"; return 1; }
  fi
  cat "$J/replies.jsonl" "$W"/replies_s*.jsonl > "$W/replies_all.jsonl" 2>/dev/null
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=0 "$WPY" scripts/eval/score_sgmri.py --tag "$T" --judge qwen --replies "$W/replies_all.jsonl" > "$B/sgmri_$T.score.txt" 2>&1 \
    || { say "judged SGMRI scoring failed, $B/sgmri_$T.score.txt"; return 1; }
  say "SGMRI-VQA (Qwen3.8-27B judge): $(tail -1 "$B/sgmri_$T.score.txt")"
}

stop; free_gpus
say "$T (1) eval on 7 datasets: $CKPT"
env PY="$QPY" CKPTS="$NAME:$CKPT" TAG="$PREFIX" GPUS=0-7 PROCS_PER_GPU=4 \
  DATASETS="dtv2 $CT $MR merlin_report_test inspect_report_test amosmm_report_val amosmm_vqa_val" \
  bash run_cube_vl_eval.sh >> "$E/eval_$T.out" 2>&1 || { say "eval failed, $E/eval_$T.out"; exit 1; }
say "DTV2 $("$WPY" -c "import json; print(round(100 * json.load(open('finetune/results_vlm/dtv2_$T.json'))['accuracy']['overall'], 2))")"
stop; free_gpus
say "(2) NeuroQA"
env PY="$QPY" CKPTS="$NAME:$CKPT" TAG="$PREFIX" GPUS=0-7 PROCS_PER_GPU=4 bash run_cube_vl_benchmarks.sh >> "$E/neuroqa_$T.out" 2>&1 \
  || { say "NeuroQA failed, $E/neuroqa_$T.out"; exit 1; }
say "NeuroQA: $(grep -E 'Closed-ended accuracy' "$B/neuroqa_$T.score.txt" | head -1 | sed 's/^ *//')"
free_gpus
say "(2) SGMRI-VQA"
env PY="$QPY" EXTRA_ARGS="--max-new-tokens 256 --yesno-max-new-tokens 32" SCORE_SKIP=1 CKPTS="$NAME:$CKPT" TAG="$PREFIX" GPUS=0-7 PROCS_PER_GPU=4 \
  BENCHMARKS=sgmri bash run_cube_vl_benchmarks.sh >> "$E/sgmri_$T.out" 2>&1 || { say "SGMRI failed, $E/sgmri_$T.out"; exit 1; }
x150 >> "$E/x150.log" 2>&1 || { say "MR-RATE 150 subset failed, $E/x150.log"; exit 1; }
say "(3) MR-RATE 150: $(tail -1 "$E/x150.log")"
stop; free_gpus
say "(4) GREEN by vLLM"
green || exit 1
free_gpus
say "(5) RadEval"
radeval || exit 1
say "(6) METEOR, AMOS-MM, SGMRI"
{ "$WPY" scripts/eval/score_meteor.py --ds "$CT" --tags "$T" && "$WPY" scripts/eval/score_meteor.py --ds "$MR" --tags "$T" "${T}_x150"; } >> "$E/meteor.log" 2>&1 \
  || { say "METEOR failed, $E/meteor.log"; exit 1; }
CUDA_VISIBLE_DEVICES= "$WPY" scripts/eval/score_amosmm.py --tags "$T" > "$RR/amosmm_$T.txt" 2>&1 || say "score_amosmm failed, $RR/amosmm_$T.txt"
free_gpus
sgmri_score || exit 1
say "$T done"
