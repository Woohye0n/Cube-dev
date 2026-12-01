#!/usr/bin/env bash
# Fetch the OFFICIAL CT-RATE report labeler (RadBERT + 18-class head) used by finetune/vlm/ctrate_labeler.py
#
#   bash scripts/eval/fetch_ctrate_labeler.sh
#
# Two pieces, from two places:
#   1. zzxslp/RadBERT-RoBERTa-4m           public HF model  — the encoder
#   2. ibrahimhamamci/CT-RATE              GATED HF dataset — models/RadBertClassifier.pth, the head
#
# (2) is why this is a script and not a line in the launcher: the CT-RATE repo returns HTTP 401
# without a token whose account has accepted the dataset's terms. That acceptance is a click in a
# browser and cannot be automated. If this fails, do the two steps it prints and re-run.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export PATH="/home/jovyan/data-1/.conda/envs/woo/bin:$PATH"
export HF_HOME="${HF_HOME:-/home/jovyan/data-1/.cache/huggingface}"
export HF_HUB_OFFLINE=0          # the launchers pin this to 1; downloading obviously needs it off
# `huggingface-cli login` writes the token under the DEFAULT HF_HOME ($HOME/.cache/huggingface),
# but we pin HF_HOME to the shared data-1 mount so every node sees the same model cache. The token
# then sits in a directory this process never looks at, and a gated repo answers 401 as if nobody
# had logged in at all. So find the token wherever it actually is and pass it explicitly.
if [[ -z "${HF_TOKEN:-}" ]]; then
  for t in "$HF_HOME/token" "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do
    [[ -s "$t" ]] && { HF_TOKEN="$(<"$t")"; echo "using token from $t"; break; }
  done
fi
export HF_TOKEN="${HF_TOKEN:-}"
PY=/home/jovyan/data-1/.conda/envs/woo/bin/python
OUT="$REPO/checkpoints/ctrate_labeler"
mkdir -p "$OUT"

if [[ -f "$OUT/RadBertClassifier.pth" ]]; then
  echo "already present: $OUT/RadBertClassifier.pth ($(du -h "$OUT/RadBertClassifier.pth" | cut -f1))"
else
  echo "== 1/2  gated head: ibrahimhamamci/CT-RATE : models/RadBertClassifier.pth"
  $PY - <<PY || {
import os, sys
from huggingface_hub import hf_hub_download
try:
    p = hf_hub_download("ibrahimhamamci/CT-RATE", "models/RadBertClassifier.pth",
                        repo_type="dataset", local_dir="$OUT",
                        token=os.environ.get("HF_TOKEN") or None)
    print("  ->", p)
except Exception as e:
    print(f"  FAILED {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
    sys.exit(1)
PY
    cat >&2 <<'MSG'

  --------------------------------------------------------------------------
  다운로드 실패. CT-RATE는 gated 데이터셋이라 두 단계가 필요합니다:

   1) 브라우저에서 약관 동의 (계정 로그인 상태로):
        https://huggingface.co/datasets/ibrahimhamamci/CT-RATE

   2) 이 셸에서 토큰 등록 — 대화형이라 직접 실행하셔야 합니다:
        ! huggingface-cli login
      또는 토큰을 환경변수로:
        HF_TOKEN=hf_xxx bash scripts/eval/fetch_ctrate_labeler.sh

  그 뒤 이 스크립트를 다시 실행하세요.
  --------------------------------------------------------------------------
MSG
    exit 1
  }
  # hf_hub_download keeps the repo's directory layout under local_dir
  [[ -f "$OUT/models/RadBertClassifier.pth" ]] && mv "$OUT/models/RadBertClassifier.pth" "$OUT/"
  rmdir "$OUT/models" 2>/dev/null
fi

echo "== 2/2  public encoder: zzxslp/RadBERT-RoBERTa-4m -> HF cache"
$PY - <<'PY' || { echo "  FAILED to cache the encoder" >&2; exit 1; }
from transformers import AutoConfig, AutoModel, AutoTokenizer
m = "zzxslp/RadBERT-RoBERTa-4m"
AutoConfig.from_pretrained(m); AutoTokenizer.from_pretrained(m, do_lower_case=True)
AutoModel.from_pretrained(m)
print("  cached", m)
PY

echo
echo "== verify: the head must load into RadBertClassifier and reproduce the shipped gold labels"
echo "   1) 구조 확인 (CPU):"
echo "      python -c \"from finetune.vlm.ctrate_labeler import RadBertClassifier; import torch;"
echo "      m=RadBertClassifier(18); print(m.load_state_dict(torch.load('$OUT/RadBertClassifier.pth', map_location='cpu'), strict=False))\""
echo "   2) 정답 리포트 재라벨링이 CSV와 일치하는지 (--verify-gold, agreement ~1.0 이어야 함)"
echo "      python -m finetune.vlm.ctrate_labeler --reports <predictions.jsonl> \\"
echo "        --out-json finetune/results_report/ctrate_clinical.json --verify-gold"
