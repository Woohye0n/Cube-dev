#!/usr/bin/env bash
# Cube-VL evaluation (finetune/cube_vl/eval.py): DeepTumorVQA 2.0 + CT-RATE report list + CT-RATE Yes/No
# (terse / sent), plus the MR-RATE <answer> lists and the other report manifests when DATASETS names them.
#
#   CKPTS="sft_s11734:checkpoints/vlm_q35p_qwen35_sft/step11734.pt" TAG=q35 GPUS=0-7 bash run_cube_vl_eval.sh
#
# Each checkpoint gets the tag <TAG>_<name> (e.g. q35_sft_s11734) and NGPU x PROCS_PER_GPU / NCKPT
# shards; all checkpoints run at the same time on the same cards (round-robin slots). A shard holds
# every dataset of its volumes (sharding by volume, vision encoded once per volume). Then per checkpoint: merge
# (DTV2 hit counts; reports via merge_report_parts.merge_one), and scoring:
#   DTV2 accuracy per type (eval.py --merge) | report BLEU / ROUGE (merge) | RadBERT clinical F1 (--verify-gold) |
#   score_findings_list (CT-RATE <answer> list; MR-RATE lists by study) | score_yesno per form | p(Yes) AUROC
#   (eval.py --merge). CT-RATE is scored on all 18 labels only (user 2026-11-03: the 17-label variants without
#   "Medical material" are gone). The summary table (percent) per checkpoint: DTV2 overall / per type / unparsed,
#   BLEU-1 / BLEU-4 / ROUGE-L, RadBERT macro F1, list macro F1 / BA, Yes/No macro F1 and p(Yes) macro AUROC per
#   form, and the MR-RATE list macro F1 of each study-level / per-sequence val / test manifest scored.
#
# Env: CKPTS (name:path ...), TAG, GPUS (0-7 or a list), PROCS_PER_GPU (4), DATASETS, FORCE=1 (busy GPUs),
#      SCORE_ONLY=1 (merge + score existing parts), MAX_SAMPLES (smoke), STAGGER_SEC, RES_VLM / RES_REPORT (tests),
#      FRESH=1 (eval.py --fresh: a shard's predictions written by another run -- another checkpoint / step, shard
#      count, budget or layout, or files from before the run records of 2026-11-02 -- are moved aside (*.stale_<n>)
#      and regenerated instead of refusing), EXTRA_ARGS (passed to every eval.py shard). A killed run restarts where
#      it stopped (eval.py resumes per row, only into predictions its own run wrote).
# A failed shard, merge or scorer ends the script non-zero: a tag whose merge failed is not scored (its earlier
# merged files are *.prev, review C13 2026-11-02) and shows "merge FAILED" in the summary; a scorer's previous output
# is moved to *.prev before it runs, so the summary never shows an earlier run's numbers.
# Logs: logs/cube_vl_eval/<tag>_s<i>.log, driver_<TAG>.log, score_*.log.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$REPO"
export PATH="/home/jovyan/data-1/.conda/envs/woo/bin:$PATH" PYTHONPATH="$REPO"
export HF_HOME="${HF_HOME:-/home/jovyan/data-1/.cache/huggingface}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
PY="${PY:-/home/jovyan/data-1/.venvs/qwen35/bin/python}"   # the qwen35 venv (woo + FLA): Qwen3.5 needs FLA

CKPTS="${CKPTS:?name:path ...}"
TAG="${TAG:?result tag prefix}"
GPUS="${GPUS:-0-7}"; GPUS="${GPUS/0-7/0,1,2,3,4,5,6,7}"
PROCS_PER_GPU="${PROCS_PER_GPU:-4}"
DATASETS="${DATASETS:-dtv2 ctrate_report_list_val ctrate_yesno_terse_test ctrate_yesno_sent_test}"
STAGGER_SEC="${STAGGER_SEC:-3}"
IDLE_MAX_MB="${IDLE_MAX_MB:-2000}"
RES_VLM="${RES_VLM:-finetune/results_vlm}"; RES_REPORT="${RES_REPORT:-finetune/results_report}"
FRESH_ARG=""; [[ "${FRESH:-0}" == 1 ]] && FRESH_ARG="--fresh"
LOGDIR=logs/cube_vl_eval; mkdir -p "$LOGDIR" "$RES_VLM/parts" "$RES_REPORT/parts" "$RES_REPORT/predictions"
log() { echo "$(TZ=Asia/Seoul date '+%F %T KST') $*" | tee -a "$LOGDIR/driver_${TAG}.log" >&2; }

IFS=', ' read -r -a GPU_ARR <<< "$GPUS"
NGPU=${#GPU_ARR[@]}
read -r -a CK <<< "$CKPTS"
NCKPT=${#CK[@]}
[[ $NCKPT -ge 1 ]] || { log "FATAL CKPTS is empty"; exit 1; }
SHARDS="${SHARDS:-$(( NGPU * PROCS_PER_GPU / NCKPT ))}"
[[ $SHARDS -ge 1 ]] || { log "FATAL $NGPU GPU(s) x $PROCS_PER_GPU < $NCKPT checkpoints"; exit 1; }
for c in "${CK[@]}"; do
  name="${c%%:*}"; path="${c#*:}"
  [[ "$name" != "$c" && -n "$name" ]] || { log "FATAL CKPTS entry '$c' is not name:path"; exit 1; }
  [[ "${SCORE_ONLY:-0}" == 1 || -f "$path" ]] || { log "FATAL missing checkpoint $path (still training?)"; exit 1; }
done
log "=== Cube-VL eval: tag=$TAG ckpts=[$CKPTS] gpus=${GPU_ARR[*]} x $PROCS_PER_GPU -> $SHARDS shards/ckpt datasets=[$DATASETS]${FRESH_ARG:+ (--fresh)} ==="

if [[ "${SCORE_ONLY:-0}" != 1 ]]; then
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F', *' -v want="${GPU_ARR[*]}" -v idle="$IDLE_MAX_MB" \
      'BEGIN{split(want,a," "); for(i in a) w[a[i]]=1} $1 in w && $2 > idle {printf "%s(%dMiB) ", $1, $2}')
  if [[ -n "$busy" && "${FORCE:-0}" != 1 ]]; then
    log "FATAL GPUs in use: $busy -- 다른 작업이 돌고 있습니다. 끝난 뒤 실행하거나 FORCE=1로 무시하세요."; exit 1
  fi
  [[ -n "$busy" ]] && log "WARNING FORCE=1, running on busy GPUs: $busy"
  PIDS=(); NAMES=(); slot=0; total=$(( NCKPT * SHARDS ))
  for c in "${CK[@]}"; do
    name="${c%%:*}"; path="${c#*:}"; tag="${TAG}_${name}"
    for ((sh = 0; sh < SHARDS; sh++)); do
      gpu="${GPU_ARR[$(( slot % NGPU ))]}"
      echo "=== $(TZ=Asia/Seoul date '+%F %T KST') $tag s$sh gpu$gpu ===" >> "$LOGDIR/${tag}_s${sh}.log"
      CUDA_VISIBLE_DEVICES="$gpu" $PY -m finetune.cube_vl.eval --ckpt "$path" --tag "$tag" --datasets $DATASETS \
        --num-shards "$SHARDS" --shard "$sh" --res-vlm "$RES_VLM" --res-report "$RES_REPORT" \
        ${MAX_SAMPLES:+--max-samples "$MAX_SAMPLES"} $FRESH_ARG ${EXTRA_ARGS:-} >> "$LOGDIR/${tag}_s${sh}.log" 2>&1 &
      PIDS+=($!); NAMES+=("${tag}_s${sh}"); slot=$((slot + 1))
      [[ $slot -lt $total ]] && sleep "$STAGGER_SEC"
    done
  done
  log "  $total process(es) launched (pids ${PIDS[*]}); waiting"
  FAILED=()
  for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
      FAILED+=("${NAMES[$i]}")
      log "FAILED ${NAMES[$i]} -- $(grep -m1 -E 'Error|error:|fatal' "$LOGDIR/${NAMES[$i]}.log" | cut -c1-200)"
    fi
  done
  if [[ ${#FAILED[@]} -gt 0 ]]; then
    log "=== ${#FAILED[@]} shard(s) failed: ${FAILED[*]} -- rerun the same command to resume (a shard that refuses to resume another run's predictions: FRESH=1); not scoring ==="; exit 1
  fi
  log "=== all shards done ==="
fi

# ---------------------------------------------------------------------------------------------- merge + score
SCORE_FAILED=(); MERGE_FAILED=()
score_step() {   # label, out-json, command...
  local label="$1" out="$2"; shift 2
  log "--- $label"
  [[ -f "$out" ]] && mv -f "$out" "$out.prev"                   # a failing scorer must not leave old numbers in place
  "$@" --out-json "$out" > "$LOGDIR/score_$(basename "$out" .json).log" 2>&1
  local rc=$?
  grep -E "macro F1|MACRO|MICRO|n=|agreement|fatal" "$LOGDIR/score_$(basename "$out" .json).log" | tee -a "$LOGDIR/driver_${TAG}.log" >&2
  [[ $rc -eq 0 ]] || { SCORE_FAILED+=("$label"); log "$label FAILED rc=$rc -- see $LOGDIR/score_$(basename "$out" .json).log"; }
}
SCORE_GPU="${GPU_ARR[0]}"
for c in "${CK[@]}"; do
  name="${c%%:*}"; tag="${TAG}_${name}"
  log "=== merge $tag ($SHARDS shards) ==="
  $PY -m finetune.cube_vl.eval --merge --tag "$tag" --num-shards "$SHARDS" --datasets $DATASETS \
    --res-vlm "$RES_VLM" --res-report "$RES_REPORT" 2>&1 | grep -v -E "Warning|warn\(" | tee -a "$LOGDIR/driver_${TAG}.log"
  rc=${PIPESTATUS[0]}
  if [[ $rc -ne 0 ]]; then                                      # review C13: never score a failed merge's leftovers
    MERGE_FAILED+=("$tag")
    log "MERGE FAILED $tag rc=$rc -- see the [fatal] lines above (its earlier merged files are *.prev); not scoring $tag"
    continue
  fi
  P="$RES_REPORT/predictions/ctrate_report_list_val_${tag}.jsonl"
  if [[ -f "$P" ]]; then
    score_step "$tag RadBERT clinical F1 (18)" "$RES_REPORT/ctrate_clinical_list_${tag}.json" \
      env CUDA_VISIBLE_DEVICES="$SCORE_GPU" $PY -m finetune.vlm.ctrate_labeler --reports "$P" --verify-gold
    score_step "$tag CT-RATE list (18cls, v2)" "$RES_REPORT/ctrate_list_${tag}.json" \
      $PY -m finetune.vlm.score_findings_list --dataset ctrate --reports "$P"
  fi
  # MR-RATE <answer> lists (2026-11-02): per-sequence or study-level predictions, scored per study (the scorer's
  # default union of a study's rows; a study-level record is one row) -> summary columns MRstd-* / MRseq-*
  for mr in mrrate_study_report_list_val mrrate_study_report_list_test mrrate_report_list_val mrrate_report_list_test; do
    P="$RES_REPORT/predictions/${mr}_${tag}.jsonl"
    [[ -f "$P" ]] || continue
    score_step "$tag MR-RATE list ($mr, by study)" "$RES_REPORT/${mr/report_list/list}_${tag}.json" \
      $PY -m finetune.vlm.score_findings_list --dataset mrrate --reports "$P"
  done
  for form in terse sent; do
    P="$RES_REPORT/predictions/ctrate_yesno_${form}_test_${tag}.jsonl"
    [[ -f "$P" ]] || continue
    score_step "$tag Yes/No $form (18cls, v2)" "$RES_REPORT/ctrate_yesno_${form}_${tag}.json" \
      $PY -m finetune.vlm.score_yesno --reports "$P"
  done
done

# ---------------------------------------------------------------------------------------------- summary
TAG="$TAG" CKPTS="$CKPTS" DATASETS="$DATASETS" RES_VLM="$RES_VLM" RES_REPORT="$RES_REPORT" \
  MERGE_FAILED="${MERGE_FAILED[*]:-}" $PY - <<'PY' | tee -a "$LOGDIR/driver_${TAG}.log"
import json, os
from pathlib import Path
rv, rr = Path(os.environ["RES_VLM"]), Path(os.environ["RES_REPORT"])
merge_failed = set(os.environ.get("MERGE_FAILED", "").split())
tags = {c.split(":")[0]: f"{os.environ['TAG']}_{c.split(':')[0]}" for c in os.environ["CKPTS"].split()}
def J(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None
def pc(x): return "  -  " if x is None else f"{100 * x:6.2f}"
# MR-RATE <answer> list macro F1 by study: a column per manifest in DATASETS (a .jsonl path counts by its stem, as
# eval.py's ds_key) or scored for a checkpoint shown; mr_json = the scoring loop's ${mr/report_list/list} name
MR_ALL = (("MRstd-v", "mrrate_study_report_list_val"), ("MRstd-t", "mrrate_study_report_list_test"),
          ("MRseq-v", "mrrate_report_list_val"), ("MRseq-t", "mrrate_report_list_test"))
def mr_json(m, tag): return rr / f"{m.replace('report_list', 'list')}_{tag}.json"
dsets = {Path(x).stem if x.endswith(".jsonl") else x for x in os.environ.get("DATASETS", "").split()}
MR = [(h, m) for h, m in MR_ALL
      if m in dsets or any(mr_json(m, t).is_file() for t in tags.values() if t not in merge_failed)]
print("\nsummary (percent)")
hdr = ("ckpt", "step", "DTV2", "recog", "meas", "visR", "medR", "unp", "B-1", "B-4", "R-L", "Rad18", "list18",
       "lBA18", "YN-t18", "YN-s18", "AUC-t18", "AUC-s18") + tuple(h for h, _ in MR)
print(" ".join(f"{h:>8}" for h in hdr))
for name, tag in tags.items():
    if tag in merge_failed:                       # its files on disk are an earlier run's: show none of them
        print(" ".join(f"{x:>8}" for x in (name, "merge", "FAILED")) + "  (not scored; see the [fatal] lines above)")
        continue
    d = J(rv / f"dtv2_{tag}.json") or {}; a = d.get("accuracy", {})
    rep = J(rr / f"ctrate_report_list_val_{tag}.json") or {}; s = rep.get("scores", {})
    rad, lst = J(rr / f"ctrate_clinical_list_{tag}.json") or {}, J(rr / f"ctrate_list_{tag}.json") or {}
    yt, ys = J(rr / f"ctrate_yesno_terse_{tag}.json") or {}, J(rr / f"ctrate_yesno_sent_{tag}.json") or {}
    pt, ps = J(rr / f"ctrate_yesno_prob_terse_{tag}.json") or {}, J(rr / f"ctrate_yesno_prob_sent_{tag}.json") or {}
    auc = lambda p: next(iter(p.get("tasks", {}).values()), {}).get("macro", {}).get("18", {}).get("macro_auroc")
    unp = d.get("n_unparsed") / d["questions"] if d.get("questions") else None
    merged = [d, rep] + [J(rr / f"{m}_{tag}.json") or {} for m in
                         ("ctrate_yesno_terse_test", "ctrate_yesno_sent_test") + tuple(m for _, m in MR_ALL)]
    step = next((x["ckpt_step"] for x in merged if x.get("ckpt_step") is not None), "?")
    row = [name, str(step), pc(a.get("overall")), pc(a.get("recognition")), pc(a.get("measurement")),
           pc(a.get("visual reasoning")), pc(a.get("medical reasoning")), pc(unp),
           pc(s.get("bleu1")), pc(s.get("bleu4")), pc(s.get("rougeL")), pc(rad.get("scores", {}).get("f1_macro")),
           pc(lst.get("macro_f1")), pc(lst.get("macro_balanced_accuracy")), pc(yt.get("macro_f1")),
           pc(ys.get("macro_f1")), pc(auc(pt)), pc(auc(ps))]
    row += [pc((J(mr_json(m, tag)) or {}).get("macro_f1")) for _, m in MR]
    print(" ".join(f"{x:>8}" for x in row))
print("(macro F1 unless noted; CT-RATE: all 18 labels; Rad = RadBERT clinical F1 of the report prose; list = <answer> "
      "list, lBA = its macro balanced accuracy; YN = Yes/No; AUC = p(Yes) macro AUROC; -t18 / -s18 = terse / sent"
      + ("; MRstd / MRseq = MR-RATE <answer> list by study from the study-level / per-sequence manifest, -v / -t = "
         "val / test" if MR else "") + ")")
PY
if [[ ${#MERGE_FAILED[@]} -gt 0 || ${#SCORE_FAILED[@]} -gt 0 ]]; then
  log "=== done WITH ERRORS: merge failed for [${MERGE_FAILED[*]:-}], scoring failed for [$(IFS=';'; echo "${SCORE_FAILED[*]:-}")] ==="
  exit 1
fi
log "=== done ==="
