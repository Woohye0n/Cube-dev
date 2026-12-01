"""DeepTumorVQA 2.0 benchmark definitions shared by every DTV2 evaluator (finetune/cube_vl/eval.py for Cube-VL,
experiments/vlm3d/run.py, experiments/nvct/eval_nvct_dtv.py, experiments/nvfm_llm/eval_nvfm_llm.py for the comparison
models) and by scripts/data/build_dtv2_train_manifest.py / scripts/eval/score_amosmm.py.

The ``benchmark`` split: 10,000 questions over 991 abdominal CT volumes (benchmark/test_qa.jsonl). Every one of its
991 ``image_id`` values is an AbdomenAtlas id we already hold as datasets/npy256/ct/AbdomenAtlas3/<BDMAP_id>/ct.npy
(991/991 verified), so the volumes go through the same preprocessing as training.

Protocol: free generation, an A-D letter parsed out of it by extract_letter (the official evaluator's rule), an
unparseable answer counts as wrong; the user message is the official one (_official_user_text).
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
QA_PATH = REPO / "datasets_vlm/DeepTumorVQA2/test_qa.jsonl"
VOLROOT = REPO / "datasets/npy256/ct/AbdomenAtlas3"
OPTIONS = ("A", "B", "C", "D")


_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN_RE = re.compile(r"<think>.*", re.S | re.I)
_LETTER_RE = re.compile(r"\b([A-D])\b")


def extract_letter(text: str) -> str:
    """Pull a single MC letter out of free-form output; '' if none.

    Mirrors the official evaluator (DeepTumorVQA v2 eval/metrics.py): drop <think> blocks, take
    the first character if it is a letter, else the first standalone A-D. An empty return counts
    as WRONG, which is the whole point of the generate protocol — a model that will not answer in
    the requested format is not credited.
    """
    text = _THINK_OPEN_RE.sub("", _THINK_RE.sub("", text or "")).strip()
    if not text:
        return ""
    s = text.strip().upper()
    if s[0] in "ABCD":
        return s[0]
    m = _LETTER_RE.search(s)
    return m.group(1) if m else ""


# Subtypes the official scorer treats as numeric — the only ones whose prompt carries voxel
# spacing and volume shape (deeptumorvqa v2, eval/metrics.py SUBTYPE_ANSWER_TYPE).
NUMERIC_SUBTYPES = {
    "organ volume measurement", "organ HU measurement", "lesion volume measurement",
    "organ HU ratio", "tumor burden percentage", "largest lesion diameter",
    "largest lesion slice", "lesion counting", "lesion count by location",
    "organ aggregation", "tumor organ HU difference",
}


def _official_user_text(r: dict) -> str:
    """The official evaluator's user message, minus the system prompt.

    Rebuilt from deeptumorvqa v2 data/prompt.py build_prompt(input_mode="3d_volume", fmt="mc").
    Our earlier prompt was homemade and dropped three things the official one supplies — the
    modality statement, patient context, and (for numeric subtypes) voxel spacing and volume
    shape. That last omission is why measurement scored at chance: our preprocessing resamples to
    a fixed 256^3 cube, so mm^3 answers are unanswerable unless the spacing is stated, and the
    official prompt states it.

    The system prompt is deliberately left out: no training example carries a system turn, so
    adding one at eval time would test a message format the model has never seen.
    """
    parts = ["You are given the full 3D abdominal CT volume (NIfTI, native voxel spacing)."]
    pat = []
    for key, label in (("sex", "sex"), ("age", "age"),
                       ("scanner", "scanner"), ("contrast", "contrast")):
        v = r.get(key)
        # the release stores absent fields as NaN, which is not None and would print as "nan"
        if v is None or (isinstance(v, float) and v != v) or str(v).strip() in ("", "nan"):
            continue
        pat.append(f"{label}={v}")
    if pat:
        parts.append("Patient: " + ", ".join(pat) + ".")
    if r.get("question_subtype") in NUMERIC_SUBTYPES and r.get("spacing"):
        parts.append(f"Voxel spacing (mm): {r['spacing']}.  Volume shape: {r.get('shape')}.")
    parts.append((r.get("mc_question") or "").strip())
    parts.append("Answer with ONLY the single letter (A, B, C, or D).")
    return "\n".join(x for x in parts if x)
