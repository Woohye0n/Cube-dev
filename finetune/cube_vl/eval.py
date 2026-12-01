"""Evaluate Cube-VL (cube/vlm/cube_vl.py, finetune/cube_vl/train.py) on DeepTumorVQA 2.0 and the report / Yes-No
manifests.

    # one shard (run_cube_vl_eval.sh launches NGPU x PROCS_PER_GPU of these, then --merge)
    python -m finetune.cube_vl.eval --ckpt checkpoints/vlm_q35p_qwen35_sft/step11734.pt --tag q35_sft_s11734 \
        --datasets dtv2 ctrate_report_list_val ctrate_yesno_terse_test ctrate_yesno_sent_test --num-shards 32 --shard 0
    python -m finetune.cube_vl.eval --merge --tag q35_sft_s11734 --num-shards 32 --datasets dtv2 ...

Protocols
  * DTV2 (dataset name "dtv2"): benchmark/test_qa.jsonl, the official user text (finetune/vlm/eval_deeptumorvqa.py
    _official_user_text: modality line, patient, spacing + shape for numeric subtypes, mc_question, "Answer with ONLY
    the single letter"), chat with the generation prompt and "Answer:" appended, greedy, max_new_tokens 8,
    extract_letter (unparsed = wrong), per type / subtype accuracy, volumes strided over shards vols[i::n]; parts
    finetune/results_vlm/parts/dtv2_<tag>_s<i>.{json,jsonl}, merged on hit counts -> finetune/results_vlm/dtv2_<tag>.json
    + predictions/dtv2_<tag>.jsonl.
  * reports / Yes-No (any other dataset name = a manifest in --data-dir, default finetune/vlm/data_meta): rows with a
    REPORT_TASKS task, the manifest's user turn AS IS (metadata block included -- meta dropout 0), rendered by the
    TRAINING collator (train=False: image block first, then the text, add_generation_prompt), greedy,
    --max-new-tokens (896 for list-trained checkpoints; Yes/No rows at most --yesno-max-new-tokens, below),
    BLEU / ROUGE with the <answer> block stripped
    (report_metrics.score_pair), parts finetune/results_report/parts/<ds>_<tag>_s<i>.json
    (bleu_stats / rouge_sum / num_shards ...) + predictions/<ds>_<tag>_s<i>.jsonl (volume, task, prompt, gold, pred,
    finding / label / study_uid / source, new_tokens, rouge), merged by finetune.vlm.merge_report_parts.merge_one;
    scoring by ctrate_labeler (RadBERT), score_findings_list (<answer> list) and score_yesno, all on the 18 CT-RATE
    labels.
  * batch size 1, greedy (do_sample False, num_beams 1): no padding anywhere.

Details (all output-neutral for the scores)
  * model loading: build_qwen35_3d(args.model_id, encoder_ckpt=args.encoder_ckpt, bf16, args.attn), LoRA injected
    as train.setup does (r / alpha from the checkpoint's args, dropout 0) when the checkpoint has lora_ keys, then
    the checkpoint's "trainable" (connectors + LoRA + the SFT-trained encoder; a train.py --llm full checkpoint
    carries every LLM weight instead of LoRA) loaded into the bf16 model (fp32 or bf16 tensors are cast by
    load_state_dict); every trainable key the model has must be in the checkpoint (for --llm full: every LLM key)
    and no checkpoint key may be unexpected. A grpo.py --lora-on-full checkpoint (args llm_base: LoRA adapters over the
    LLM of a --llm full SFT checkpoint) first gets that file's LLM (train.load_llm_base, before the adapters exist), then
    its own tensors; the base must be the recorded file (train.check_llm_base: present, same size and mtime_ns) or the
    run stops with [fatal] before anything is written -- never the adapters on the model id's own LLM. The base's
    record is in the [model] info, the run records and so the merged files' provenance.
  * volumes / geometry / layout = training's loader dataset.load_octo (loader 256^3 grid, loader_g2w, plan_layout
    with the checkpoint's max_tiles and layout options); AbdomenAtlas3 (DTV2) has no rule there, so its g2w comes from
    datasets/geometry/abdomenatlas3_geom.jsonl (scripts/data/prepare_abdomenatlas3_geom.py: majority mask-header affine,
    equal to the anatomy records' affine_src on all 8,779 records).
  * the vision embeddings are computed ONCE per volume and reused for all of its rows (every task / manifest):
    sharding is by VOLUME (vols[i::n]) for reports too; the merged numbers do not depend on the split (greedy,
    batch 1).
  * Yes/No rows also carry p_yes = sigmoid(logit_Yes - logit_No) of the first answer token, from the fp32 product of
    the lm_head input with the two rows of its weight at the generation's prefill (same prompt); --merge scores its
    AUROC with score_yes_prob (below).
  * Yes/No rows (yesno_* tasks) generate at most --yesno-max-new-tokens (8): only the first word
    (score_yesno's anchored regex) and the prefill p_yes are scored, and greedy decoding makes the capped text the
    first tokens of the uncapped one (score_yesno / p(Yes) outputs identical on the existing predictions).
  * study-level records (mrrate_study_*, several volumes per row) are keyed "study:<study_uid>@<T1w path>" and sharded by that
    key (their T1w path is also the key of a per-sequence row); output rows keep volume = the T1w path + study_uid. As
    in training, a failing T1w skips the study and a failing other sequence is dropped (the prompt and image labels
    are then rebuilt with dataset.study_prompt / study_image_label for the volumes shown; the row lists dropped_seqs).
  * resumable: predictions are appended per row; a restarted shard skips the rows already in its file (a torn last
    line is cut first), and the part json is computed at the end from the rows of the shard's own work in that file
    (a rerun with nothing left to generate rewrites each part with the run meta it already holds, see part_meta).
    Each predictions file has a run record next to it (<stem>.run.json: num_shards / shard, the checkpoint's absolute
    path / size / mtime / step, the generation budgets, the layout / vision options, --no-thumbnail, the model
    overrides, the shard's rows): a restart under another record (or into a file without one) refuses with [fatal]
    unless --fresh, which moves that file aside (*.stale_<n>, with its record and part) and starts the dataset over
    (rows of another shard count would count twice, another checkpoint's rows would be reused).
  * --merge checks every dataset's parts first (all shards, one shard count, rows = the part's n, no uid in two
    shards, one run record = one checkpoint), moves the tag's earlier merged files of those datasets aside (*.prev),
    writes the new ones via tmp + os.replace and exits non-zero naming each dataset it could not merge.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from finetune.vlm.dataset import IMAGE_PLACEHOLDER  # noqa: E402
from finetune.vlm.eval_deeptumorvqa import (OPTIONS, QA_PATH, VOLROOT, _official_user_text,  # noqa: E402
                                            extract_letter)
from finetune.vlm.report_metrics import (bleu_from_stats, merge_bleu_stats, score_pair,  # noqa: E402
                                         strip_answer_block)
from finetune.cube_vl.dataset import (GRID, geometry_table, load_octo, loader_g2w, plan_layout_kw,  # noqa: E402
                                       study_image_label, study_prompt)
# the backbones (train.py's tables: builder, collator class, model inputs, default model id), the connector tags, the
# vision options of a checkpoint, the LoRA injection and the checkpoint read are train.py's own
from finetune.cube_vl.train import (BUILD, COLLATOR, CONNECTOR_TAGS, DEFAULT_MODEL_ID, LLM_PREFIXES,  # noqa: E402
                                     MODEL_KEYS, QWEN_BACKBONES, check_llm_base, inject_lora, layout_options, load_ckpt,
                                     load_llm_base, lora_targets, octo3d_module, vision_kw)
from cube.data.geometry_reformat import loader_grid_to_world  # noqa: E402
from cube.data.volume_preprocessing import resolve_npy_path  # noqa: E402

#: a <think>...</think> block in a Qwen3.5 output (the prompt already carries an empty one: none is expected)
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
from cube.vlm import cube_vl as octo3d  # noqa: E402

AA3_GEOM = REPO / "datasets/geometry/abdomenatlas3_geom.jsonl"
#: the manifest tasks scored as generated text (reports and Yes/No)
REPORT_TASKS = {"report", "impression",
                "report_chest", "report_abdomen", "report_pelvis", "region_report",
                # report_list: a report ending in "<answer> ... </answer>" (ctrate/mrrate_report_list);
                # yesno_*: NV-Reason-CT's per-abnormality questions. Without these the default filter
                # dropped every row of those manifests and the run died on "no rows with task in".
                "report_list", "yesno_terse", "yesno_sent"}
DATA_DIR = REPO / "finetune/vlm/data_meta"
RES_VLM = REPO / "finetune/results_vlm"
RES_REPORT = REPO / "finetune/results_report"
TRAINABLE_TAGS = CONNECTOR_TAGS + ("lora_",)            # = train.trainable_state's filter, the encoder / LLM apart


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="", help="train.py checkpoint (latest.pt / step<N>.pt)")
    p.add_argument("--tag", required=True, help="result file tag, e.g. q35_sft_s11734")
    p.add_argument("--datasets", nargs="+", default=["dtv2", "ctrate_report_list_val", "ctrate_yesno_terse_test",
                                                    "ctrate_yesno_sent_test"],
                   help="'dtv2' and/or manifest names in --data-dir (or .jsonl paths)")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--qa", default=str(QA_PATH), help="DTV2 benchmark test_qa.jsonl")
    p.add_argument("--backbone", choices=tuple(MODEL_KEYS), default=None, help="default: the checkpoint's")
    p.add_argument("--model-id", default=None, help="default: the checkpoint's")
    p.add_argument("--encoder-ckpt", default=None, help="default: the checkpoint's (overwritten by an SFT checkpoint)")
    p.add_argument("--max-tiles", type=int, default=None, help="default: the checkpoint's")
    p.add_argument("--attn", default=None, help="default: the checkpoint's (sdpa)")
    p.add_argument("--max-new-tokens", type=int, default=0,
                   help="reports / Yes-No; 0 = 896 for a list-trained checkpoint, else 512")
    p.add_argument("--yesno-max-new-tokens", type=int, default=8,
                   help="Yes/No rows (yesno_* tasks) generate at most this many (only the first word and the "
                        "prefill p_yes are scored); 0 = the report budget (--max-new-tokens)")
    p.add_argument("--dtv-max-new-tokens", type=int, default=8)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--max-samples", type=int, default=0, help="tests: at most this many rows per dataset per shard")
    p.add_argument("--res-vlm", default=str(RES_VLM))
    p.add_argument("--res-report", default=str(RES_REPORT))
    p.add_argument("--num-workers", type=int, default=2, help="volume prefetch processes")
    p.add_argument("--log-every", type=int, default=20, help="volumes")
    p.add_argument("--merge", action="store_true", help="merge the shard parts (no model) instead of evaluating")
    p.add_argument("--fresh", action="store_true",
                   help="a predictions file of this shard that another run wrote (no run record, or another "
                        "checkpoint / shard count / budget / layout / rows) is moved aside (*.stale_<n>, with its run "
                        "record and part) and that dataset starts over, instead of refusing to resume it")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-thumbnail", action="store_true",
                   help="ablation: the image block without the 64 thumbnail (Q-Former) tokens; see drop_thumbnail()")
    p.add_argument("--single-tile", choices=("crop", "resize"), default=None,
                   help="ablation: one 160^3 tile per volume in place of the trained tiling, centred on the foreground "
                        "box: crop = 2 mm (a 320 mm centre crop of a larger box), resize = the whole box at max(2 mm, "
                        "longest side / 160), the thumbnail's view (cube/vlm/cube_vl.py plan_layout single_tile)")
    return p.parse_args()


# ------------------------------------------------------------------------------------------------ geometry
@lru_cache(maxsize=1)
def _aa3_geometry() -> dict:
    return geometry_table(AA3_GEOM) if AA3_GEOM.is_file() else {}


def eval_g2w(path: str, meta: dict) -> np.ndarray:
    """dataset.loader_g2w + AbdomenAtlas3 (npy256/ct/AbdomenAtlas3/<id>/ct.npy[.zst]) from the mask-header table."""
    p = str(path)
    if "/npy256/ct/AbdomenAtlas3/" in p:
        case = Path(p).parent.name
        g = _aa3_geometry().get(case)
        if g is None:
            raise ValueError(f"no AbdomenAtlas3 geometry for {case} ({AA3_GEOM}; run scripts/data/prepare_abdomenatlas3_geom.py)")
        return loader_grid_to_world(g[0], g[1], GRID)
    return loader_g2w(p, meta)


def load_volume(path: str, max_tiles: int, layout_kw: dict | None = None):
    """Training's loader (dataset.load_octo) with eval_g2w, resolved after the load (layout_kw: plan_layout's options,
    from the checkpoint args)."""
    return load_octo(path, max_tiles, layout_kw or {}, g2w_of=eval_g2w)


class _VolumeSet(torch.utils.data.Dataset):
    """Volume (or, for a study-level record keyed "study:<uid>@<T1w path>", every volume of the study that loads, stacked, with
    lists of g2w / layouts) per work key -> (key, item or None, error, dropped). As training's _study_item, the first
    (T1w) volume must load (else the study is skipped) and a failing other one is dropped: dropped = [(index in the
    record's volumes, error)]."""

    def __init__(self, paths, max_tiles, layout_kw=None, study_of=None):
        self.paths, self.max_tiles, self.layout_kw = list(paths), max_tiles, layout_kw
        self.study_of = study_of or {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        try:
            if p in self.study_of:                                      # study record: its volumes, no dropout
                got, dropped = [], []
                for k, v in enumerate(self.study_of[p]):
                    try:
                        got.append(load_volume(v["path"], self.max_tiles, self.layout_kw))
                    except Exception as exc:                             # noqa: BLE001 -- the T1w must load
                        if k == 0:
                            raise
                        dropped.append((k, f"{type(exc).__name__}: {exc}"))
                return p, (torch.stack([g[0] for g in got]), [g[1] for g in got], [g[2] for g in got]), None, dropped
            return p, load_volume(p, self.max_tiles, self.layout_kw), None, []
        except Exception as exc:                                         # noqa: BLE001 -- the volume is skipped
            return p, None, f"{type(exc).__name__}: {exc}", []


# ------------------------------------------------------------------------------------------------ work lists
def dataset_rows(name: str, args) -> tuple[str, list[dict]]:
    """-> (kind, rows) with each row carrying 'uid' and 'volume'. kind 'dtv2' or 'report'."""
    if name == "dtv2":
        rows, missing = [], set()
        for i, line in enumerate(open(args.qa)):
            if not line.strip():
                continue
            r = json.loads(line)
            gold = (r.get("correct_option") or "").strip().upper()
            if not (r.get("mc_question") or "").strip() or gold not in OPTIONS:   # skipped: no question / gold not A-D
                continue
            # a row may name its own volume (the degraded copies of scripts/data/build_degraded_report_eval.py, --qa
            # dtv2_test_d200_<set>.jsonl); the benchmark rows name none and read the AbdomenAtlas3 .npy of their image_id
            vol = resolve_npy_path(r["volume"] if r.get("volume") else VOLROOT / r["image_id"] / "ct.npy")
            if not vol.is_file():
                missing.add(r["image_id"])
                continue
            rows.append({**r, "uid": f"dtv2:{i}", "volume": str(vol), "_gold": gold})
        if missing:
            print(f"[warn] dtv2: {len(missing)} volume(s) referenced but not local, skipped", flush=True)
        return "dtv2", rows
    path = Path(name) if name.endswith(".jsonl") else Path(args.data_dir) / f"{name}.jsonl"
    rows = []
    for i, line in enumerate(open(path)):
        r = json.loads(line)
        if r.get("task") not in REPORT_TASKS or len(r.get("conversations") or []) < 2:
            continue
        rows.append({**r, "uid": f"{path.stem}:{i}", "volume": str(r["volume"])})
    if not rows:
        raise SystemExit(f"[fatal] no rows with task in {sorted(REPORT_TASKS)} in {path}")
    return "report", rows


def ds_key(name: str) -> str:
    return "dtv2" if name == "dtv2" else Path(name).stem if name.endswith(".jsonl") else name


def work_key(r: dict) -> str:
    """Volume path, or "study:<study_uid>@<T1w path>" for a study-level record: its first (T1w) path is also the volume
    of that series' per-sequence row, which must not load the whole study, and the path keeps manifests that hold the
    same study as other files apart (the degraded sets of scripts/data/build_degraded_report_eval.py: under one key the
    last manifest's volumes served every manifest's rows)."""
    return f"study:{r.get('study_uid') or r['volume']}@{r['volume']}" if r.get("volumes") else r["volume"]


def out_paths(kind: str, ds: str, tag: str, shard: int, args) -> tuple[Path, Path]:
    if kind == "dtv2":
        root = Path(args.res_vlm) / "parts"
        return root / f"dtv2_{tag}_s{shard}.json", root / f"dtv2_{tag}_s{shard}.jsonl"
    root = Path(args.res_report)
    return root / "parts" / f"{ds}_{tag}_s{shard}.json", root / "predictions" / f"{ds}_{tag}_s{shard}.jsonl"


# ------------------------------------------------------------------------------------------------ run records
# A shard's predictions file is trusted on a restart / merge only next to the run record of the run that wrote it
# (taking every uid in the file as done whatever wrote it, a rerun of a tag with another shard count would count
# volumes twice, and one after latest.pt moved on would reuse the old step's rows).
SHARD_KEYS = ("shard", "rows", "written")                                # differ between the shards of one run
TAG_KEYS = ("tag", "num_shards", "ckpt", "layout", "vision", "no_thumbnail", "model",   # equal for all its datasets
            "llm_base")                                                  # (only a --lora-on-full checkpoint's has it)


def run_record_path(pred: Path) -> Path:
    """<predictions stem>.run.json next to the predictions file (parts/ for DTV2, predictions/ for reports)."""
    return pred.with_name((pred.name[:-len(".jsonl")] if pred.name.endswith(".jsonl") else pred.name) + ".run.json")


def read_run_record(pred: Path) -> dict | None:
    p = run_record_path(pred)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return {"unreadable": p.name}


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def ckpt_identity(path: str, step) -> dict:
    """The checkpoint the rows come from: absolute path, size, mtime, step (latest.pt is rewritten in place)."""
    if not path:
        return {"path": "", "size": None, "mtime_ns": None, "step": None}
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "step": step}


def _flat(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def run_diff(old: dict, new: dict, skip=("written",)) -> list[str]:
    """'key old -> new' for every (nested) field that differs, fields under skip ignored."""
    a = {k: v for k, v in _flat(old).items() if k.split(".")[0] not in skip}
    b = {k: v for k, v in _flat(new).items() if k.split(".")[0] not in skip}
    return [f"{k} {json.dumps(a.get(k))[:70]} -> {json.dumps(b.get(k))[:70]}" for k in sorted(set(a) | set(b))
            if a.get(k) != b.get(k)]


def move_aside(paths: list[Path]) -> int:
    """Rename those of paths that exist to <name>.stale_<n>, one n (the first free) for all -> n. Nothing is deleted."""
    n = 1
    while any(p.with_name(f"{p.name}.stale_{n}").exists() for p in paths):
        n += 1
    for p in paths:
        if p.exists():
            os.replace(p, p.with_name(f"{p.name}.stale_{n}"))
    return n


def trim_torn_tail(path: Path) -> int:
    """Cut a predictions file back to its last complete line -> bytes dropped (a shard killed mid-write leaves a torn
    last line; appending after it would glue the next row to the fragment and lose both)."""
    size = path.stat().st_size
    keep = 0
    with open(path, "rb+") as f:
        pos = size
        while pos > 0:
            n = min(1 << 16, pos)
            pos -= n
            f.seek(pos)
            i = f.read(n).rfind(b"\n")
            if i >= 0:
                keep = pos + i + 1
                break
        if keep < size:
            f.truncate(keep)
    return size - keep


# ------------------------------------------------------------------------------------------------ model
def load_checkpoint(path: str) -> dict:
    blob = load_ckpt(path)
    if not isinstance(blob, dict) or "trainable" not in blob:
        raise SystemExit(f"[fatal] {path} is not a finetune.cube_vl.train checkpoint (no 'trainable')")
    return blob


def ckpt_arg(cargs: dict, key: str, default=None):
    v = cargs.get(key, default)
    return str(v) if isinstance(v, Path) else v


def build_model(args, blob: dict | None):
    """-> (model, processor, info). Builder / LoRA / dtype as train.py, then the checkpoint's trainable tensors."""
    cargs = dict(blob.get("args") or {}) if blob else {}
    backbone = args.backbone or ckpt_arg(cargs, "backbone", "qwen35")
    model_id = args.model_id or ckpt_arg(cargs, "model_id") or DEFAULT_MODEL_ID[backbone]
    enc = args.encoder_ckpt or ckpt_arg(cargs, "encoder_ckpt", octo3d.DEFAULT_ENCODER)
    if enc and not os.path.isabs(enc):
        enc = str(REPO / enc)
    attn = args.attn or ckpt_arg(cargs, "attn", "sdpa")
    vis_kw = vision_kw(cargs) if backbone in QWEN_BACKBONES else {}    # train.py --grid-merge / --no-thumbnail / ...
    model, processor = BUILD[backbone](model_id, encoder_ckpt=enc, dtype=torch.bfloat16, attn_implementation=attn,
                                       grad_checkpointing=False, **vis_kw)
    sd = blob["trainable"] if blob else {}
    lora = any("lora_" in k for k in sd)
    llm_ckpt = any(k.startswith(LLM_PREFIXES) and "lora_" not in k for k in sd)   # a train.py --llm full checkpoint
    if (ckpt_arg(cargs, "llm", "lora") == "full") != llm_ckpt:
        raise SystemExit(f"[fatal] checkpoint args llm={ckpt_arg(cargs, 'llm', 'lora')!r}, but its trainable tensors "
                         f"{'include' if llm_ckpt else 'lack'} the LLM weights")
    base = cargs.get("llm_base")                                        # grpo.py --lora-on-full: LoRA over that LLM
    if base:
        path = check_llm_base(base, args.ckpt)                          # [fatal] unless the recorded file is there
        odd = "holds LLM weights" if llm_ckpt else "has no LoRA adapters" if not lora else f"is a {backbone} model"
        if llm_ckpt or not lora or backbone not in QWEN_BACKBONES:
            raise SystemExit(f"[fatal] {args.ckpt} names an LLM base ({path}) but {odd}")
        # the base's LLM first, while no adapter exists (an adapted Linear's weight then sits under .base_layer)
        n_base = load_llm_base(model, load_ckpt(path)["trainable"])["tensors"]
    if lora:
        inject_lora(model, int(ckpt_arg(cargs, "lora_r", 16)), int(ckpt_arg(cargs, "lora_alpha", 32)), 0.0,
                    lora_targets({**cargs, "backbone": backbone}))       # the checkpoint's targets (qwen35: + DeltaNet)
    info = {"backbone": backbone, "model_id": model_id, "encoder_ckpt": enc, "attn": attn, "lora": lora,
            "llm": "full" if llm_ckpt else ("lora" if lora else "base"),
            "lora_r": ckpt_arg(cargs, "lora_r") if lora else 0, "ckpt_stage": ckpt_arg(cargs, "stage"),
            "ckpt_step": blob.get("step") if blob else None, "n_ckpt_tensors": len(sd),
            "ckpt_dtypes": sorted({str(v.dtype) for v in sd.values()})}
    if base:
        info["llm_base"] = {**base, "tensors": n_base}
    if sd:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected:
            raise SystemExit(f"[fatal] {len(unexpected)} checkpoint key(s) this model lacks, e.g. {unexpected[:3]}")
        miss_tr = [k for k in missing if any(t in k for t in TRAINABLE_TAGS)]
        enc_in = any("octo3d.encoder." in k for k in sd)
        miss_enc = [k for k in missing if "octo3d.encoder." in k]
        miss_llm = [k for k in missing if k.startswith(LLM_PREFIXES)] if llm_ckpt else []
        if miss_tr or (enc_in and miss_enc) or miss_llm:
            raise SystemExit(f"[fatal] checkpoint lacks trainable tensors, e.g. {(miss_tr + miss_enc + miss_llm)[:3]}")
        info.update(encoder_from="checkpoint" if enc_in else "encoder_ckpt file",
                    llm_from="checkpoint" if llm_ckpt else "llm_base" if base else "model_id",
                    n_missing_frozen=len(missing))
    for prm in model.parameters():
        prm.requires_grad_(False)
    model.config.use_cache = True
    model.eval()
    return model, processor, info


class VisionCache:
    """Wraps the model's vision module so its output for the current volume is computed once and replayed for every
    prompt on that volume (both backbones' get_image_features call octo3d(volumes, g2w, layouts))."""

    def __init__(self, model):
        self.vis = octo3d_module(model)
        self._orig = self.vis.forward
        self.embeds = None
        self.calls = 0
        self.vis.forward = self._forward

    def _forward(self, volumes, g2w, layouts):
        if self.embeds is None:
            raise RuntimeError("VisionCache: no volume encoded")
        self.calls += 1
        return list(self.embeds)

    @torch.no_grad()
    def encode(self, model, vol, g2w, layout, device):
        multi = isinstance(layout, (list, tuple))                       # study record: [n, 1, D, H, W] + lists
        volumes = (vol if multi else vol.unsqueeze(0)).to(device)       # [n, 1, D, H, W] bf16, as the collator
        g2ws, lays = (list(g2w), list(layout)) if multi else ([g2w], [layout])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            emb = self._orig(volumes, g2ws, lays)
        if [e.shape[0] for e in emb] != [x.num_tokens for x in lays]:
            raise RuntimeError(f"vision gave {[e.shape[0] for e in emb]} tokens, layouts expect "
                               f"{[x.num_tokens for x in lays]}")
        self.embeds = emb
        octo3d.set_volume_context(model, volumes, g2ws, lays)


class YesNoProbe:
    """fp32 logit(Yes) - logit(No) of the first generated token from the lm_head input (eval_yesno_prob's method)."""

    def __init__(self, model, tok):
        ids = {w: tok.encode(w, add_special_tokens=False) for w in ("Yes", "No")}
        self.ok = all(len(v) == 1 for v in ids.values())
        if not self.ok:
            print(f"[warn] 'Yes'/'No' are not single tokens ({ids}); no p_yes", flush=True)
            return
        self.ids = (ids["Yes"][0], ids["No"][0])
        head = model.get_output_embeddings()
        self.w2 = head.weight[list(self.ids)].detach().float()
        self.cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
        self.h = None
        head.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if self.h is None:                                              # the prefill = first answer token
            self.h = inp[0][0, -1].detach().float()
            self.l_bf16 = out[0, -1, list(self.ids)].float().tolist()
            self.top = int(out[0, -1].argmax())

    def reset(self):
        self.h = None

    def read(self, tok) -> dict:
        if not self.ok or self.h is None:
            return {}
        l2 = self.w2.to(self.h.device) @ self.h
        if self.cap:
            l2 = torch.tanh(l2 / self.cap) * self.cap
        ly, ln = float(l2[0]), float(l2[1])
        if max(abs(ly - self.l_bf16[0]), abs(ln - self.l_bf16[1])) > 0.5:
            raise SystemExit(f"[fatal] fp32 Yes/No logits ({ly:.3f}, {ln:.3f}) disagree with the model's "
                             f"{self.l_bf16} -- wrong lm_head input?")
        return {"p_yes": round(float(torch.sigmoid(torch.tensor(ly - ln))), 6), "logit_yes": round(ly, 4),
                "logit_no": round(ln, 4), "top": tok.decode([self.top])}


# ------------------------------------------------------------------------------------------------ evaluation
class Generator:
    """Greedy batch-1 generation through the training collator (train=False) for one backbone."""

    def __init__(self, model, processor, backbone: str, device):
        coll_cls = COLLATOR[backbone]
        self.model, self.device = model, device
        self.keys = [k for k in MODEL_KEYS[backbone] if k != "labels"]
        self.coll = coll_cls(processor, train=False)
        self.coll_dtv = coll_cls(processor, train=False, suffix="Answer:")    # DTV2: after the generation prompt
        self.tok = processor.tokenizer
        self.cache = VisionCache(model)
        self.probe = YesNoProbe(model, self.tok)
        self.gen_kw = dict(do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                           pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None
                           else self.tok.eos_token_id)
        self.think = backbone == "qwen35"
        if self.think:                       # Qwen3.5 ships no generation_config: its default eos is <|endoftext|>
            stop = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")]
            self.gen_kw["eos_token_id"] = stop               # only, so stop at <|im_end|> as well

    @torch.no_grad()
    def __call__(self, conv, layout, vol, g2w, max_new_tokens: int, dtv: bool = False, image_labels=None):
        collator = self.coll_dtv if dtv else self.coll
        item = {"volume": vol, "g2w": g2w, "layout": layout, "conversations": conv, "path": "", "source": "",
                "task": ""}
        if image_labels is not None:
            item["image_labels"] = image_labels
        b = collator([item])
        n_img = int((b["input_ids"] == collator.image_id).sum())
        want = sum(x.num_tokens for x in layout) if isinstance(layout, (list, tuple)) else layout.num_tokens
        if n_img != want:
            raise RuntimeError(f"{n_img} image tokens, layout(s) {want}")
        inp = {k: b[k].to(self.device) for k in self.keys}
        self.probe.reset()
        gen = self.model.generate(**inp, max_new_tokens=max_new_tokens, **self.gen_kw)
        new = gen[0, b["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        if self.think:                       # <think> / </think> are not special tokens: decode keeps them
            text = THINK_RE.sub("", text)
        return text.strip(), int(new.shape[0]), n_img, b["input_ids"].shape[1]


def run(args) -> None:
    device = torch.device(args.device)
    blob = load_checkpoint(args.ckpt) if args.ckpt else None
    cargs = dict(blob.get("args") or {}) if blob else {}
    if cargs.get("llm_base"):                                            # grpo.py --lora-on-full: its LLM base must be
        check_llm_base(cargs["llm_base"], args.ckpt)                     # there before anything is written
    max_tiles = args.max_tiles or int(ckpt_arg(cargs, "max_tiles", 4))
    vk = vision_kw(cargs)
    layout_kw = plan_layout_kw(**layout_options(cargs))                 # = the training dataset's layout_kw
    if args.single_tile:                                                 # in the run record's layout too
        layout_kw["single_tile"] = args.single_tile
    backbone = args.backbone or ckpt_arg(cargs, "backbone", "qwen35")   # = build_model's
    if args.no_thumbnail:
        if not layout_kw["thumbnail"]:
            raise SystemExit("[fatal] --no-thumbnail: this checkpoint was trained without a thumbnail already")
        drop_thumbnail()
    manifests = [str(m) for m in (cargs.get("manifests") or [])] if not isinstance(cargs.get("manifests"), str) \
        else [cargs["manifests"]]
    list_trained = any("_list_" in m or "yesno" in m for m in manifests)
    max_new = args.max_new_tokens or (896 if list_trained else 512)
    yn_new = min(max_new, args.yesno_max_new_tokens) if args.yesno_max_new_tokens > 0 else max_new

    def budget(kind: str, task) -> int:                                  # max new tokens of a row
        return args.dtv_max_new_tokens if kind == "dtv2" else yn_new if str(task).startswith("yesno") else max_new

    # ---- work: volume (study: "study:<uid>@<T1w path>") -> [(dataset, row)], sharded by that key
    work: "OrderedDict[str, list]" = OrderedDict()
    study_of: dict[str, list] = {}                                       # study record key -> its volumes
    kinds, totals, own, sigs, budgets = {}, Counter(), {}, {}, {}
    for name in args.datasets:
        kind, rows = dataset_rows(name, args)
        ds = ds_key(name)
        kinds[ds] = kind
        keys = [work_key(r) for r in rows]
        vols = sorted(set(keys))
        mine = set(vols[args.shard::args.num_shards])
        taken, sig, own[ds] = 0, hashlib.sha256(), set()
        for r, k in zip(rows, keys):
            if k not in mine:
                continue
            own[ds].add(r["uid"])                                        # this shard's work (before --max-samples)
            sig.update(json.dumps(r, sort_keys=True).encode() + b"\n")
            if not args.max_samples or taken < args.max_samples:
                work.setdefault(k, []).append((ds, r))
                if r.get("volumes"):
                    study_of[k] = r["volumes"]
                taken += 1
        totals[ds] = taken
        sigs[ds] = {"n": len(own[ds]), "sha256": sig.hexdigest()}
        budgets[ds] = ({"dtv2": budget(kind, None)} if kind == "dtv2" else
                       {t: budget(kind, t) for t in sorted({str(r.get("task")) for r in rows})})

    # ---- run records: resume only a predictions file this same run wrote; --fresh moves others aside
    common = {"tag": args.tag, "num_shards": args.num_shards, "shard": args.shard,
              "ckpt": ckpt_identity(args.ckpt, blob.get("step") if blob else None),
              "layout": {"max_tiles": max_tiles, **layout_kw}, "vision": vk, "no_thumbnail": bool(args.no_thumbnail),
              "model": {k: getattr(args, k) for k in ("backbone", "model_id", "encoder_ckpt", "attn")}}
    if cargs.get("llm_base"):                                            # only then: other records stay as they were
        common["llm_base"] = cargs["llm_base"]
    want, stale, refuse = {}, {}, []
    for ds, kind in kinds.items():
        part, pred = out_paths(kind, ds, args.tag, args.shard, args)
        want[ds] = json.loads(json.dumps({**common, "dataset": ds, "max_new_tokens": budgets[ds], "rows": sigs[ds]}))
        if pred.is_file() and pred.stat().st_size:
            old = read_run_record(pred)
            why = ["no run record (written by another tool)"] if old is None \
                else run_diff(old, want[ds])
            if why:
                stale[ds] = why
                refuse.append(f"{pred}: " + "; ".join(why[:6]) + (f"; +{len(why) - 6} more" if len(why) > 6 else ""))
    if refuse and not args.fresh:
        raise SystemExit(f"[fatal] shard {args.shard}/{args.num_shards}: {len(refuse)} predictions file(s) were written "
                         f"by another run -- not resuming them (rerun with --fresh, run_cube_vl_eval.sh FRESH=1, to "
                         f"move them aside and start those datasets over; or use another --tag):\n  "
                         + "\n  ".join(refuse))
    # resume: rows already in this shard's predictions files
    done, outs = set(), {}
    for ds, kind in kinds.items():
        part, pred = out_paths(kind, ds, args.tag, args.shard, args)
        pred.parent.mkdir(parents=True, exist_ok=True)
        part.parent.mkdir(parents=True, exist_ok=True)
        if ds in stale:                                                  # --fresh
            n = move_aside([pred, run_record_path(pred), part])
            print(f"[eval] --fresh: {pred.name} (+ run record, part) moved aside to *.stale_{n}: "
                  + "; ".join(stale[ds][:3]), flush=True)
        old = read_run_record(pred)
        if old is None or run_diff(old, want[ds]):                       # new / empty file, or after --fresh
            write_json_atomic(run_record_path(pred), {**want[ds], "written": datetime.now(
                timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        if pred.is_file():
            cut = trim_torn_tail(pred)
            if cut:
                print(f"[eval] {pred.name}: torn last line cut ({cut} bytes)", flush=True)
            for line in open(pred):
                try:
                    done.add(json.loads(line)["uid"])
                except Exception:                                        # noqa: BLE001 -- an unreadable row
                    pass
        outs[ds] = open(pred, "a")
    todo_vols = [v for v, items in work.items() if any(r["uid"] not in done for _, r in items)]
    print(f"[eval] shard {args.shard + 1}/{args.num_shards}: {len(work):,} volumes, rows "
          + ", ".join(f"{d}={n:,}" for d, n in totals.items())
          + (f"; resuming, {len(done):,} rows done, {len(todo_vols):,} volumes left" if done else ""), flush=True)

    if not todo_vols:                                                   # finished earlier: rewrite the parts only
        step = blob.get("step") if blob else None
        info = {"ckpt_step": step,
                "lora_r": ckpt_arg(cargs, "lora_r") if blob and any("lora_" in k for k in blob["trainable"]) else 0}
        for f in outs.values():
            f.close()
        this = {"tag": args.tag, "num_shards": args.num_shards, "shard": args.shard, "ckpt": args.ckpt,
                "ckpt_step": step}
        for ds, kind in kinds.items():
            part, pred = out_paths(kind, ds, args.tag, args.shard, args)
            # the part keeps the meta of the run that generated its rows (model info, layout, timings); only a part
            # missing or naming another run gets this minimal one
            meta = part_meta(part, this) or {"ckpt": args.ckpt, "tag": args.tag, "info": info}
            write_part(kind, ds, pred, part, args, budgets[ds], {**meta, "resumed_complete": True}, keep=own[ds])
        print("[done] nothing left to generate", flush=True)
        return
    t_load = time.time()
    model, processor, info = build_model(args, blob)
    model.to(device)
    print(f"[model] {json.dumps(info)} max_tiles={max_tiles} layout={json.dumps(layout_kw)} max_new={max_new} "
          f"yesno_max_new={yn_new} list_trained={list_trained} "
          f"({time.time() - t_load:.0f} s)", flush=True)
    backbone = info["backbone"]
    G = Generator(model, processor, backbone, device)
    cache, probe, tok = G.cache, G.probe, G.tok

    loader = torch.utils.data.DataLoader(_VolumeSet(todo_vols, max_tiles, layout_kw, study_of), batch_size=None,
                                         shuffle=False,
                                         num_workers=args.num_workers, prefetch_factor=2 if args.num_workers else None)
    stats = defaultdict(float)
    n_skip_vol = n_drop_seq = 0
    t0 = time.time()
    for vi, (path, item, err, dropped) in enumerate(loader):
        if item is None:                                                 # unreadable / geometry-less -> skipped
            n_skip_vol += 1
            print(f"  [skip] {path}: {err}", flush=True)
            for ds, r in work[path]:
                if r["uid"] not in done:
                    outs[ds].write(json.dumps({"uid": r["uid"], "volume": r["volume"], "skipped": err}) + "\n")
            continue
        vol, g2w, layout = item
        shown = None                                                     # study volumes shown, when some were dropped
        if dropped:
            gone = {int(k) for k, _ in dropped}
            shown = [v for k, v in enumerate(study_of[path]) if k not in gone]
            n_drop_seq += len(dropped)
            for k, e in dropped:
                print(f"  [drop] {path}: {study_of[path][int(k)]['seq']} not loaded ({e})", flush=True)
        te = time.time()
        cache.encode(model, vol, g2w, layout, device)
        stats["encode_s"] += time.time() - te
        for ds, r in work[path]:
            if r["uid"] in done:
                continue
            tg = time.time()
            if kinds[ds] == "dtv2":
                conv = [{"role": "user", "content": IMAGE_PLACEHOLDER + "\n" + _official_user_text(r)}]
                text, n_new, n_img, n_in = G(conv, layout, vol, g2w, args.dtv_max_new_tokens, dtv=True)
                pred = extract_letter(text)
                rec = {"uid": r["uid"], "qid": r.get("qid"), "image_id": r["image_id"],
                       "question_type": r.get("question_type"), "question_subtype": r.get("question_subtype"),
                       "gold": r["_gold"], "pred": pred, "correct": int(pred == r["_gold"]), "raw_output": text}
            else:
                conv, labels = r["conversations"], r.get("image_labels")
                if shown is not None:                                    # = training's _study_item for these volumes
                    conv = [{"role": "user", "content": study_prompt(shown, r.get("patient", ""),
                                                                     r.get("clinical", ""), True)}, conv[1]]
                    labels = [study_image_label(v) for v in shown]
                text, n_new, n_img, n_in = G(conv, layout, vol, g2w, budget(kinds[ds], r.get("task")),
                                             image_labels=labels)
                gold = conv[1].get("content", "")
                _, rs = score_pair(strip_answer_block(text), strip_answer_block(gold))
                extra = {k: r[k] for k in ("finding", "label", "study_uid", "source") if k in r}
                rec = {"uid": r["uid"], "volume": r["volume"], "task": r.get("task", "?"),
                       "prompt": conv[0].get("content", ""), "gold": gold, "pred": text, **extra,
                       "new_tokens": n_new, **{k: round(v, 4) for k, v in rs.items()}}
                if shown is not None:
                    rec["dropped_seqs"] = [study_of[path][int(k)]["seq"] for k, _ in dropped]
                if str(r.get("task", "")).startswith("yesno"):
                    rec.update(probe.read(tok))
            rec.update(image_tokens=n_img, input_tokens=n_in,
                       tiles=[list(x.tiles) for x in layout] if isinstance(layout, (list, tuple)) else list(layout.tiles),
                       ckpt_step=info["ckpt_step"],
                       gen_s=round(time.time() - tg, 3))
            outs[ds].write(json.dumps(rec, ensure_ascii=False) + "\n")
            outs[ds].flush()
            stats[f"n_{kinds[ds]}"] += 1
            stats[f"s_{kinds[ds]}"] += time.time() - tg
        if (vi + 1) % args.log_every == 0 or vi + 1 == len(todo_vols):
            el = time.time() - t0
            print(f"[eval] vol {vi + 1}/{len(todo_vols)} {el / (vi + 1):.1f} s/vol (encode "
                  f"{stats['encode_s'] / (vi + 1):.2f} s) "
                  + " ".join(f"{k[2:]} {stats['s_' + k[2:]] / max(stats[k], 1):.2f} s/row" for k in stats
                             if k.startswith("n_"))
                  + f" eta {(len(todo_vols) - vi - 1) * el / (vi + 1) / 3600:.2f} h", flush=True)
    for f in outs.values():
        f.close()
    meta = {"ckpt": args.ckpt, "tag": args.tag, "backbone": backbone, "max_tiles": max_tiles, "info": info,  # RUN_META
            "seconds": round(time.time() - t0, 1), "n_skipped_volumes": n_skip_vol,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if device.type == "cuda" else 0,
            **({"n_dropped_sequences": n_drop_seq} if n_drop_seq else {})}
    for ds, kind in kinds.items():
        part, pred = out_paths(kind, ds, args.tag, args.shard, args)
        write_part(kind, ds, pred, part, args, budgets[ds], meta, keep=own[ds])
    print(f"[done] shard {args.shard} {json.dumps({k: v for k, v in stats.items()})} peak "
          f"{meta['peak_mem_gb']} GB", flush=True)


def _read_preds(pred: Path) -> list[dict]:
    rows, seen = [], set()
    for line in open(pred):
        try:
            r = json.loads(line)
        except Exception:                                                # noqa: BLE001
            continue
        if r["uid"] not in seen:
            seen.add(r["uid"]); rows.append(r)
    return rows


RUN_META = ("ckpt", "tag", "backbone", "max_tiles", "info", "seconds", "n_skipped_volumes", "peak_mem_gb",
            "n_dropped_sequences")                                       # the keys of run()'s meta, in its order


def part_meta(part: Path, this: dict) -> dict | None:
    """The run meta (RUN_META keys) an existing part json was written with, when the part names this run (this: tag /
    num_shards / shard / ckpt / ckpt_step, as write_part stores them); else None."""
    try:
        d = json.loads(part.read_text())
    except (OSError, ValueError):                                        # missing / unreadable
        return None
    info = d.get("info") if isinstance(d, dict) else None
    if not isinstance(info, dict) or not {"ckpt_step", "lora_r"} <= info.keys() \
            or any(d.get(k) != v for k, v in this.items()):              # write_part reads both info keys
        return None
    return {k: d[k] for k in RUN_META if k in d}


def write_part(kind, ds, pred: Path, part: Path, args, max_new, meta, keep=None) -> None:
    """Part json in the old evals' format, recomputed from the predictions file (so a resumed shard is exact) -- from
    the rows of this shard's own work only (keep: its uids; None = every row) -- whose run record run() checked.
    max_new: the generation budget, an int or {task: int} (Yes/No rows have their own). The predictions
    file is then rewritten without bookkeeping rows (skipped markers), duplicates and rows outside keep."""
    rows = _read_preds(pred)
    if keep is not None:
        out = [r for r in rows if r["uid"] not in keep]
        if out:
            print(f"[part] {ds}: {len(out):,} row(s) outside this shard's work dropped, e.g. {out[0]['uid']}", flush=True)
            rows = [r for r in rows if r["uid"] in keep]
    by_task = dict(max_new) if isinstance(max_new, dict) else {}

    def cap(r) -> int:                                                   # the budget the row was generated with
        return by_task.get(r.get("task"), max(by_task.values())) if by_task else max_new

    part_max_new = (by_task if len(set(by_task.values())) > 1 else next(iter(by_task.values()))) if by_task else max_new
    ok = [r for r in rows if "skipped" not in r]
    n_skip = len({r["volume"] for r in rows if "skipped" in r})
    common = {"num_shards": args.num_shards, "shard": args.shard, "shard_by": "volume", **meta,
              "ckpt_step": meta["info"]["ckpt_step"]}
    if kind == "dtv2":
        hit, cnt = defaultdict(int), defaultdict(int)
        for r in ok:
            for key in ("overall", r.get("question_type", "?"),
                        f"{r.get('question_type', '?')}/{r.get('question_subtype', '?')}"):
                hit[key] += r["correct"]; cnt[key] += 1
        res = {"benchmark": "DeepTumorVQA_2.0", "scoring": "generate", **common,
               "n_unparsed": sum(1 for r in ok if not r["pred"]), "predictions": str(pred),
               "tokens_per_volume": "per volume (layout)", "volumes": len({r["image_id"] for r in ok}),
               "questions": len(ok), "accuracy": {k: hit[k] / cnt[k] for k in sorted(cnt)},
               "counts": {k: cnt[k] for k in sorted(cnt)}, "max_new_tokens": args.dtv_max_new_tokens,
               "n_skipped_volumes": n_skip}
    else:
        bstats, rsum, per_task = [], defaultdict(float), defaultdict(int)
        for r in ok:
            bs, rs = score_pair(strip_answer_block(r["pred"]), strip_answer_block(r["gold"]))
            bstats.append(bs)
            for k, v in rs.items():
                rsum[k] += v; rsum[f"{r['task']}/{k}"] += v
            per_task[r["task"]] += 1
        n = len(ok)
        merged = merge_bleu_stats(bstats)
        res = {"manifest": ds, **common, "lora_r": meta["info"]["lora_r"], "n": n, "n_skipped": n_skip,
               "n_truncated": sum(int(r["new_tokens"] >= cap(r)) for r in ok),
               "n_empty": sum(int(not r["pred"].strip()) for r in ok), "max_new_tokens": part_max_new,
               "mean_pred_chars": round(sum(len(r["pred"]) for r in ok) / max(n, 1), 1),
               "mean_gold_chars": round(sum(len(r["gold"]) for r in ok) / max(n, 1), 1),
               "per_task_n": dict(per_task), "bleu_stats": merged,
               "rouge_sum": {k: round(v, 6) for k, v in rsum.items()},
               "scores": {**bleu_from_stats(merged), **{k: rsum[k] / max(n, 1) for k in ("rouge1", "rouge2", "rougeL")}}}
    write_json_atomic(part, res)
    tmp = pred.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for r in ok:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, pred)
    print(f"[part] {ds}: {len(ok):,} rows ({n_skip} skipped volumes) -> {part}", flush=True)


# ------------------------------------------------------------------------------------------------ merge + score
TYPES = ["recognition", "measurement", "visual reasoning", "medical reasoning"]


class MergeError(Exception):
    """One dataset of a tag cannot be merged: its parts are incomplete or inconsistent."""


def check_parts(kind: str, ds: str, tag: str, nsh: int, args) -> tuple[list[dict], dict | str]:
    """Before merging a dataset: every shard's part and predictions file present, all
    parts written for nsh shards, each part's row count = its predictions file's, no uid in two shards, and one run
    record for all shards (same checkpoint / budgets / layout; shard i's record says shard i of nsh). Parts written
    before the run records (none has one) are accepted with provenance 'unknown' when they name one checkpoint and
    step. -> (part jsons, provenance = the shared run record or 'unknown'); MergeError otherwise."""
    files = [out_paths(kind, ds, tag, s, args) for s in range(nsh)]
    lack = [s for s, (part, _) in enumerate(files) if not part.is_file()]
    if lack:
        found = sorted({int(json.loads(p.read_text()).get("num_shards", -1)) for p, _ in files if p.is_file()})
        raise MergeError(f"{nsh - len(lack)}/{nsh} parts on disk (missing e.g. s{lack[0]})"
                         + (f"; those on disk were written for num_shards {found}" if found else ""))
    parts = [json.loads(p.read_text()) for p, _ in files]
    other = sorted({int(d.get("num_shards", -1)) for d in parts} - {nsh})
    if other:
        raise MergeError(f"parts were written with another shard count ({other}) than {nsh}")
    lack = [pred.name for _, pred in files if not pred.is_file()]
    if lack:
        raise MergeError(f"{len(lack)} shard predictions file(s) missing, e.g. {lack[0]}")
    count, owner = ("questions" if kind == "dtv2" else "n"), {}
    for s, ((_, pred), d) in enumerate(zip(files, parts)):
        try:
            uids = [json.loads(line)["uid"] for line in open(pred)]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise MergeError(f"{pred.name}: unreadable row ({type(exc).__name__}: {exc})") from None
        if len(uids) != d.get(count):
            raise MergeError(f"{pred.name} holds {len(uids):,} rows, its part says {count}={d.get(count)}")
        for u in uids:
            if u in owner:
                raise MergeError(f"uid {u} is in shard {owner[u]} and shard {s} (rows of another run / shard count)"
                                 if owner[u] != s else f"uid {u} is twice in {pred.name}")
            owner[u] = s
    recs = [read_run_record(pred) for _, pred in files]
    if all(r is None for r in recs):
        named = sorted({json.dumps([d.get("ckpt"), d.get("ckpt_step")]) for d in parts})
        if len(named) > 1:
            raise MergeError(f"parts without run records name {len(named)} checkpoints / steps: {named[:3]}")
        return parts, "unknown"
    if any(r is None for r in recs):
        raise MergeError(f"shard(s) {[s for s, r in enumerate(recs) if r is None][:8]} have no run record while the "
                         f"others do (predictions of an earlier run)")
    for s, r in enumerate(recs):
        if (r.get("num_shards"), r.get("shard")) != (nsh, s):
            raise MergeError(f"the run record of s{s} says shard {r.get('shard')} of {r.get('num_shards')}")
        why = run_diff(recs[0], r, skip=SHARD_KEYS)
        if why:
            raise MergeError(f"shards 0 and {s} come from different runs: " + "; ".join(why[:4]))
    return parts, {k: v for k, v in recs[0].items() if k not in SHARD_KEYS}


def merge_dtv(tag: str, nsh: int, args, parts: list[dict] | None = None, provenance="unknown") -> dict:
    """Merge on hit counts (not shard accuracies), on the parts check_parts accepted."""
    res = Path(args.res_vlm)
    if parts is None:
        parts, provenance = check_parts("dtv2", "dtv2", tag, nsh, args)
    ds = parts
    if not sum(d["questions"] for d in ds):
        raise MergeError("0 questions in the parts (DTV2 volumes not local?)")
    hits, cnts = {}, {}
    for d in ds:
        for k, n in d["counts"].items():
            cnts[k] = cnts.get(k, 0) + n
            hits[k] = hits.get(k, 0.0) + d["accuracy"][k] * n
    merged = {**ds[0], "accuracy": {k: hits[k] / cnts[k] for k in sorted(cnts)},
              "counts": {k: cnts[k] for k in sorted(cnts)}, "volumes": sum(d["volumes"] for d in ds),
              "questions": sum(d["questions"] for d in ds), "n_unparsed": sum(d.get("n_unparsed", 0) for d in ds),
              "n_skipped_volumes": sum(d.get("n_skipped_volumes", 0) for d in ds), "shard": None,
              "merged_from": [f"dtv2_{tag}_s{s}.json" for s in range(nsh)], "provenance": provenance}
    (res / "predictions").mkdir(parents=True, exist_ok=True)
    out_pred = res / "predictions" / f"dtv2_{tag}.jsonl"
    with open(out_pred.with_name(out_pred.name + ".tmp"), "w") as out:
        for s in range(nsh):
            out.write((res / "parts" / f"dtv2_{tag}_s{s}.jsonl").read_text())
    os.replace(out_pred.with_name(out_pred.name + ".tmp"), out_pred)
    write_json_atomic(res / f"dtv2_{tag}.json", merged)
    a, unp, q = merged["accuracy"], merged["n_unparsed"], merged["questions"]
    hdr = f"{'checkpoint':<28}{'step':>7}{'overall':>9}" + "".join(f"{t.split()[0][:9]:>11}" for t in TYPES) \
        + f"{'unparsed':>14}"
    print("\n" + hdr); print("-" * len(hdr))
    print(f"{tag[:27]:<28}{str(merged.get('ckpt_step', '?')):>7}{100 * a['overall']:>8.2f}%"
          + "".join(f"{100 * a.get(t, float('nan')):>10.2f}%" for t in TYPES)
          + f"{unp:>7,} ({100 * unp / max(q, 1):>4.1f}%)")
    print(f"  questions {q:,} / volumes {merged['volumes']:,} (skipped volumes {merged['n_skipped_volumes']})")
    return merged


def merge_reports(datasets, tag: str, nsh: int, args, provenance: dict | None = None) -> list:
    """-> [(dataset, merged)] for those finetune.vlm.merge_report_parts.merge_one merged (the datasets check_parts
    accepted; provenance: dataset -> its run record or 'unknown', written into the merged json)."""
    import finetune.vlm.merge_report_parts as mrp
    root = Path(args.res_report)
    mrp.RES, mrp.PART, mrp.PREDS = root, root / "parts", root / "predictions"
    out = []
    for ds in datasets:
        if provenance is None or ds not in provenance:
            try:
                provenance = {**(provenance or {}), ds: check_parts("report", ds, tag, nsh, args)[1]}
            except MergeError as exc:
                print(f"  {ds:<22} not merged: {exc}")
                continue
        m = mrp.merge_one(ds, tag, nsh, extra={"provenance": provenance[ds]})
        if m:
            out.append((ds, m))
    w = max([26] + [len(ds) + 2 for ds, _ in out])                       # mrrate_study_report_list_test: 29 chars
    hdr = (f"{'dataset':<{w}}{'n':>7}{'B-1':>8}{'B-4':>8}{'R-1':>8}{'R-2':>8}{'R-L':>8}"
           f"{'len':>7}{'trunc':>8}{'empty':>7}")
    print("\n" + hdr); print("-" * len(hdr))
    for ds, m in out:
        s = m["scores"]
        print(f"{ds:<{w}}{m['n']:>7,}{100 * s['bleu1']:>7.2f}%{100 * s['bleu4']:>7.2f}%"
              f"{100 * s['rouge1']:>7.2f}%{100 * s['rouge2']:>7.2f}%{100 * s['rougeL']:>7.2f}%"
              f"{s['len_ratio']:>7.2f}{m['n_truncated']:>8,}{m['n_empty']:>7,}")
    return out


def score_yes_prob(pattern: str, out_json: str) -> dict:
    """p(Yes) AUROC per finding from our predictions files (rows carry p_yes / top), averaged over the 18 labels only
    (macro {"18": ...})."""
    from sklearn.metrics import roc_auc_score

    from finetune.vlm.build_manifests import CTRATE_LABELS
    from cube.data.ctrate_splits import filter_v2

    rows = [json.loads(l) for f in sorted(glob.glob(pattern)) for l in open(f)]
    rows = [r for r in rows if "p_yes" in r]
    if not rows:
        raise SystemExit(f"[fatal] no rows with p_yes matched {pattern}")
    res = {"parts": pattern, "n_rows": len(rows), "ckpt_step": rows[0].get("ckpt_step"), "tasks": {}}
    for task in sorted({r["task"] for r in rows}):
        seen, sub = set(), []
        for r in rows:
            if r["task"] == task and (r["volume"], r["finding"]) not in seen:
                seen.add((r["volume"], r["finding"]))
                sub.append(r)
        sub = filter_v2(sub, key=lambda r: r["volume"], version="v2")
        per = {}
        for lab in CTRATE_LABELS:
            y = np.array([int(r["label"]) for r in sub if r["finding"] == lab])
            p = np.array([r["p_yes"] for r in sub if r["finding"] == lab])
            if not len(y):
                continue
            d = (p > 0.5).astype(int)
            tp, fp, fn = int(((d == 1) & (y == 1)).sum()), int(((d == 1) & (y == 0)).sum()), int(((d == 0) & (y == 1)).sum())
            per[lab] = {"auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
                        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
                        "pred_yes_rate": float(d.mean()), "prevalence": float(y.mean()), "n": int(len(y))}
        au = [per[l]["auroc"] for l in per if per[l]["auroc"] is not None]
        macro = {"18": {"macro_auroc": float(np.mean(au)) if au else float("nan"),
                        "macro_f1": float(np.mean([per[l]["f1"] for l in per])) if per else float("nan"),
                        "n_labels": len(per)}}
        res["tasks"][task] = {"n_cells": len(sub), "n_volumes": len({r["volume"] for r in sub}),
                              "top_is_yes_or_no": float(np.mean([r["top"].strip() in ("Yes", "No") for r in sub])),
                              "macro": macro, "per_label": per}
        print(f"\n== {task}: {len(sub):,} cells / {res['tasks'][task]['n_volumes']:,} volumes, "
              f"top token Yes/No in {100 * res['tasks'][task]['top_is_yes_or_no']:.2f}%")
        for name, m in macro.items():
            print(f"   {name} labels: macro AUROC {m['macro_auroc']:.4f}  macro F1 (p>0.5) {m['macro_f1']:.4f}")
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=2))
        print(f"\n-> {out_json}")
    return res


def merged_outputs(keys, tag: str, args) -> list[Path]:
    """The files --merge writes for these datasets of a tag (merged json, concatenated predictions, p(Yes) AUROC)."""
    rv, rr, out = Path(args.res_vlm), Path(args.res_report), []
    for k in keys:
        if k == "dtv2":
            out += [rv / f"dtv2_{tag}.json", rv / "predictions" / f"dtv2_{tag}.jsonl"]
            continue
        out += [rr / f"{k}_{tag}.json", rr / "predictions" / f"{k}_{tag}.jsonl"]
        out += [rr / f"ctrate_yesno_prob_{f}_{tag}.json" for f in ("terse", "sent") if k == f"ctrate_yesno_{f}_test"]
    return out


def merge(args) -> None:
    """Merge every requested dataset of the tag: the tag's earlier merged files of these
    datasets are moved aside first (*.prev; a failed merge leaves nothing stale for the scorers), each dataset is
    checked (check_parts; their run records must name one checkpoint) and written via tmp + os.replace, and the
    process exits non-zero ([fatal]) naming every dataset it could not merge."""
    keys = list(dict.fromkeys(ds_key(d) for d in args.datasets))
    moved = [p for p in merged_outputs(keys, args.tag, args) if p.is_file()]
    for p in moved:
        os.replace(p, p.with_name(p.name + ".prev"))
    if moved:
        print(f"[merge] {args.tag}: {len(moved)} earlier merged file(s) moved aside (*.prev)", flush=True)
    failed, checked = {}, {}
    for k in keys:
        try:
            checked[k] = check_parts("dtv2" if k == "dtv2" else "report", k, args.tag, args.num_shards, args)
        except MergeError as exc:
            failed[k] = str(exc)
    runs = {k: json.dumps({f: p.get(f) for f in TAG_KEYS}, sort_keys=True) for k, (_, p) in checked.items()
            if isinstance(p, dict)}
    if len(set(runs.values())) > 1:                                      # one tag = one checkpoint / layout
        a = next(iter(runs))
        b = next(k for k in runs if runs[k] != runs[a])
        why = "; ".join(run_diff({f: checked[a][1].get(f) for f in TAG_KEYS},
                                 {f: checked[b][1].get(f) for f in TAG_KEYS})[:4])
        for k in runs:
            failed[k] = f"the tag's datasets come from different runs ({a} vs {b}: {why})"
            checked.pop(k)
    if "dtv2" in checked:
        try:
            merge_dtv(args.tag, args.num_shards, args, *checked["dtv2"])
        except MergeError as exc:
            failed["dtv2"] = str(exc)
    rep = [k for k in keys if k != "dtv2" and k in checked]
    if rep:
        done = dict(merge_reports(rep, args.tag, args.num_shards, args, {k: checked[k][1] for k in rep}))
        failed.update({k: "merge_one did not merge it (see above)" for k in rep if k not in done})
        for form in ("terse", "sent"):
            ds = f"ctrate_yesno_{form}_test"
            p = Path(args.res_report) / "predictions" / f"{ds}_{args.tag}.jsonl"
            if ds in done and p.is_file():
                print(f"\n=== CT-RATE Yes/No {form}: p(Yes) AUROC ===")
                score_yes_prob(str(p), str(Path(args.res_report) / f"ctrate_yesno_prob_{form}_{args.tag}.json"))
    if failed:
        for k, why in failed.items():
            print(f"[fatal] {k}: not merged -- {why}", flush=True)
        raise SystemExit(f"[fatal] --merge {args.tag}: {len(failed)} of {len(keys)} dataset(s) not merged: "
                         f"{', '.join(failed)}")


def drop_thumbnail() -> None:
    """--no-thumbnail (ablation): every image block holds only the grid tokens, without the 64 Q-Former
    tokens of the thumbnail. The grid tokens keep their trained MRoPE positions (start + 64 + cell) and the text after
    the block resumes where it did, so only the thumbnail's content leaves the input (the positions 64 wide in front of
    the grid stay unused). Patches octo3d in this process only: VolumeLayout.num_tokens (collator placeholders and the
    rope-index check), vision_position_ids, Octo3DVision.forward (its output minus the first 64 rows)."""
    nq = octo3d.NUM_QUERIES
    octo3d.VolumeLayout.num_tokens = property(lambda self: len(self.cells))

    def vision_position_ids(layout, start: int, device=None):
        c = torch.as_tensor(layout.cells, device=device)
        g0 = start + nq
        return torch.stack([c[:, 0], c[:, 2], c[:, 1]], 0) + g0, g0 + max(layout.canvas_cells)

    octo3d.vision_position_ids = vision_position_ids
    forward = octo3d.Octo3DVision.forward
    octo3d.Octo3DVision.forward = lambda self, volumes, g2w, layouts: [e[nq:] for e in forward(self, volumes, g2w,
                                                                                                layouts)]
    print(f"[eval] --no-thumbnail: image blocks without the {nq} thumbnail tokens (grid positions as trained)",
          flush=True)


def main():
    args = parse_args()
    merge(args) if args.merge else run(args)


if __name__ == "__main__":
    main()
