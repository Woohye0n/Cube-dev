#!/usr/bin/env bash
# NeuroQA (Tier 1 test_public, the items with images) on Cube-VL checkpoints: run_cube_vl_eval.sh on its manifest,
# scripts/eval/export_benchmark_preds.py, then the benchmark's own scorer. BENCHMARKS=sgmri: SGMRI-VQA volume-level test
# (manifest by scripts/data/build_sgmri.py; 256 / 32 new tokens; scripts/eval/score_sgmri.py with the benchmark's evaluation).
#
#   CKPTS="sft_s11734:checkpoints/vlm_q35p_qwen35_sft/step11734.pt" TAG=q35 GPUS=0-7 bash run_cube_vl_benchmarks.sh
#
# Env as run_cube_vl_eval.sh (rerun to resume; SCORE_ONLY=1 merges and scores). Scores: finetune/results_report/benchmarks/neuroqa_<tag>.score.json.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$REPO"
PY="${PY:-/home/jovyan/data-1/.venvs/qwen35/bin/python}"   # the qwen35 venv (woo + FLA): Qwen3.5 needs FLA
export PYTHONPATH="$REPO"
TAG="${TAG:?result tag prefix}" RES_REPORT="${RES_REPORT:-finetune/results_report}" BENCHMARKS="${BENCHMARKS:-neuroqa}"
has() { [[ " $BENCHMARKS " == *" $1 "* ]]; }
DATASETS=""; for b in $BENCHMARKS; do DATASETS="$DATASETS ${b}_test"; done
if has sgmri; then EXTRA_DEFAULT="--max-new-tokens 256 --yesno-max-new-tokens 32"; else EXTRA_DEFAULT="--max-new-tokens 256"; fi
export DATASETS="${DATASETS# }" EXTRA_ARGS="${EXTRA_ARGS:-$EXTRA_DEFAULT}" TAG RES_REPORT
if has sgmri && [[ ! -s finetune/vlm/data_meta/sgmri_test.jsonl ]]; then echo "[fatal] no SGMRI manifest (scripts/data/build_sgmri.py)"; exit 1; fi
if [[ "${SCORE_ONLY:-0}" != 1 ]] && has neuroqa; then
  CUDA_VISIBLE_DEVICES= "$PY" scripts/data/build_neuroqa_manifest.py || exit 1
fi
bash run_cube_vl_eval.sh || exit 1
B="$RES_REPORT/benchmarks"
for c in $CKPTS; do
  t="${TAG}_${c%%:*}"
  echo "=== $t"
  if has neuroqa; then
    CUDA_VISIBLE_DEVICES= "$PY" scripts/eval/export_benchmark_preds.py --benchmark neuroqa --tag "$t" --res-report "$RES_REPORT" || exit 1
    CUDA_VISIBLE_DEVICES= "$PY" third_party/neuroqa/eval/evaluate.py --predictions "$B/neuroqa_$t.json" \
      --ground-truth datasets/NeuroQA/qa/gt_test_available.json --output "$B/neuroqa_$t.score.json" > "$B/neuroqa_$t.score.txt" 2>&1 || exit 1
    grep -E 'Overall|Closed|closed' "$B/neuroqa_$t.score.txt" | head -4
  fi
  if has sgmri && [[ "${SCORE_SKIP:-0}" != 1 ]]; then              # without the judge (logs/sgmri/chain_eval2.sh adds the judged scores)
    CUDA_VISIBLE_DEVICES= "$PY" scripts/eval/score_sgmri.py --tag "$t" --judge none > "$B/sgmri_$t.nojudge.score.txt" 2>&1 || exit 1
    tail -3 "$B/sgmri_$t.nojudge.score.txt"
  fi
done
