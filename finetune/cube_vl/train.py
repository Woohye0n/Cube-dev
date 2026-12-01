"""Train Cube-VL, the 3D VLM of cube/vlm/cube_vl.py (Qwen3.5-4B, --backbone qwen35): stage align (connectors only)
or sft (LoRA on the LLM + connectors + the 3D encoder at --encoder-lr-mult x lr, encoder drop path 0).

Trainable parameters are fp32 master weights (AdamW state fp32 too) and the forwards run under bf16 autocast; the frozen
LLM / encoder stay bf16 (with bf16 parameters most AdamW updates round away: between two SFT checkpoints 1,058 steps
apart only 23.5 % of the encoder's elements had changed). A bf16 --init-from / --resume checkpoint loads into the fp32
params.

Defaults: effective batch 256 sequences, lr 1e-3 align / 2e-4 sft, warmup 3 % + cosine, wd 0, LoRA r16 / a32 / 0.05
on the LLM's projections (lora_targets), clip 1.0, bf16, only assistant tokens carry loss.

sft --llm full (default lora): every LLM weight trains instead of LoRA adapters -- embeddings, every layer, the final
norm, the lm_head: fp32 masters at --llm-lr, while the connectors keep --lr and the encoder --encoder-lr-mult x --lr.
Its checkpoints carry the whole LLM (trainable_state; eval.py checks it is all there). Memory per GPU before
activations: fp32 weights + grads + AdamW ~68 GB, hence DDP gradient_as_bucket_view (the grads ARE the all-reduce
buckets, zeroed in place, not a second fp32 copy) and fused AdamW (no full-size foreach temporaries).

--resume continues the data order: step s = s x accum micro-batches, epoch e = micro-batches [e L, (e + 1) L) with
L = len(loader), and ResumableSampler skips what the resumed epoch already used; the first batch the loader draws
after a resume is checked against that position ([fatal] otherwise). A checkpoint that finds the output file system
full goes to /tmp/cube_ckpt_fallback/<run> instead of ending the run, and back once there is room (ckpt_store.py);
--resume reads the newer latest.pt of the two. --insert-steps AT:E:S:N trains N steps of epoch E's micro-batches (from
its step position S) at global step AT and then resumes the main order, the run N steps longer and its LR cosine
stretched to the new end (data_plan; the released SFT: 508 steps an interrupted resume had skipped).

--use-wandb (run_cube_vl.sh passes it unless SMOKE=1 / USE_WANDB=0) logs the train_log.jsonl records to W&B as
train/<key> and val/loss; the run id is kept in <output>/wandb_run_id.txt so a --resume continues the same run, and a
W&B failure only turns logging off. A run into an output directory that already holds wandb_run_id.txt /
train_log.jsonl stops at once unless it resumes from that directory's latest.pt (or names --wandb-run-id) (it would
log into the old W&B run, which drops the steps below its last one, and append to the old log; a --resume without a
latest.pt starts at step 0 too). Weights-only step<N>.pt at every 1/10 of the run (the 10th = the final
step<total>.pt) besides latest.pt, or every --keep-every-epochs epochs (the Qwen3.5 SFT: 0.5).

--init-from reads the file memory-mapped and lets it go after the load (a plain load stays resident on every rank
for the whole run: ~15.8 GiB x 8 for the --llm full weights), stops when the file lacks a connector tensor
this model trains (they stayed randomly initialised, e.g. a --no-thumbnail align under a thumbnail SFT) or was trained
with other vision layout options (--grid-merge / --no-thumbnail / --keep-all-cells / --max-tiles; --allow-layout-change
accepts both). Throughput options (compute only: no parameter, the same function, so --init-from does not compare
them): --thumb-from-tile, --loss-on-labels-only, --no-encoder-grad-ckpt. A grpo.py --lora-on-full checkpoint (LoRA
adapters over another checkpoint's LLM, args llm_base) stops --init-from with [fatal]: this script would put the
adapters on --model-id's own LLM (not supported; start from the SFT checkpoint it names).

--rotate-fractions: a source whose weight has a fractional part shows another part of its rows
each epoch, along a cycle through all its rows that puts the rows the --init-from run (the align) showed most at the
end (dataset.OctoVolumeDataset._rotate_fractions); the --init-from run's draw is replayed from its args and checked
against its info.json "examples". The step sampler prices every epoch's records.

    torchrun --nproc_per_node 8 -m finetune.cube_vl.train --stage align --manifests ... --manifest-weights ... \
        --output checkpoints/<run>
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from finetune.vlm.dataset import stratified_indices
from finetune.cube_vl.ckpt_store import append_line, resolve_latest, restore_fallback, write_checkpoint, write_text
from finetune.cube_vl.dataset import OctoVolumeDataset, Qwen35OctoCollator, replay_exposure
from finetune.cube_vl.sampler import StepBatchSampler, load_cost_table, sample_costs
from cube.vlm import cube_vl as octo3d

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
#: LoRA targets per --backbone (the default LORA_TARGETS): Qwen3.5 adds the Gated DeltaNet projections of its 24
#: linear-attention layers (q/k/v/o exist only in its 8 full-attention layers); never conv1d, whose weight the
#: causal-conv1d prefill and every cached decode step read directly, past a LoRA wrapper
LORA_TARGETS_BY = {"qwen35": LORA_TARGETS + ("in_proj_qkv", "in_proj_z", "out_proj")}
# model inputs per --backbone (qwen35: octo3d.build_qwen35_3d, Qwen3.5-4B with the 3D vision path)
MODEL_KEYS = {"qwen35": ("input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw", "mm_token_type_ids")}
BUILD = {"qwen35": octo3d.build_qwen35_3d}
COLLATOR = {"qwen35": Qwen35OctoCollator}
DEFAULT_MODEL_ID = {"qwen35": octo3d.QWEN35_MODEL}
#: backbones with the Qwen image block (mm_token_type_ids, MRoPE, study records, the octo3d layout options)
QWEN_BACKBONES = ("qwen35",)


def lora_targets(a) -> tuple:
    """The LoRA target modules of a run (args) or a checkpoint (its args dict): its saved list, else its backbone's."""
    a = a if isinstance(a, dict) else vars(a)
    saved = a.get("lora_targets")
    return tuple(saved) if saved else LORA_TARGETS_BY.get(a.get("backbone", "qwen35"), LORA_TARGETS)
LLM_PREFIXES = ("model.language_model.", "lm_head.")    # the LLM's state-dict keys
#: the vision module's connectors (setup()'s "connectors" group, trained in every stage; Octo3DVision's) and their
#: state-dict tags: trainable_state saves them, eval.py / grpo.py check them
CONNECTORS = ("thumb_projector", "grid_projector", "grid_pos")
CONNECTOR_TAGS = tuple(f"octo3d.{n}" for n in CONNECTORS)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("align", "sft"), required=True)
    p.add_argument("--backbone", choices=tuple(MODEL_KEYS), default="qwen35")
    p.add_argument("--model-id", default=None, help="default: Qwen/Qwen3.5-4B")
    p.add_argument("--encoder-ckpt", default=octo3d.DEFAULT_ENCODER)
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--manifest-weights", nargs="+", type=float, default=None)
    p.add_argument("--val-manifests", nargs="*", default=[])
    p.add_argument("--val-examples", type=int, default=400)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init-from", default="", help="sft: the align checkpoint (trainable weights only)")
    p.add_argument("--allow-layout-change", action="store_true",
                   help="--init-from: accept a checkpoint trained with other vision layout options (--grid-merge / "
                        "--no-thumbnail / --keep-all-cells / --max-tiles; the throughput options --thumb-from-tile / "
                        "--loss-on-labels-only / --no-encoder-grad-ckpt are never compared), or one that lacks "
                        "connector tensors of this model (they keep their random initialisation); a --grid-merge "
                        "change still cannot load (the grid projector's shape differs)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0, help="smoke tests")
    p.add_argument("--lr", type=float, default=None, help="default 1e-3 align / 2e-4 sft")
    p.add_argument("--encoder-lr-mult", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--min-lr-ratio", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=0, help="0: 256 sequences / (world x batch)")
    p.add_argument("--max-length", type=int, default=6144)
    p.add_argument("--max-tiles", type=int, default=4)
    p.add_argument("--grid-merge", type=int, choices=(1, 2), default=2,
                   help="space-to-depth of the grid tokens: 2 = 32 mm cells (the released Cube-VL), 1 = 16 mm "
                        "cells, one per encoder token (20^3 per tile)")
    p.add_argument("--no-thumbnail", action="store_true", help="no thumbnail / Q-Former tokens: the grid tokens only")
    p.add_argument("--thumb-from-tile", action="store_true",
                   help="throughput: a 1-tile layout whose thumbnail is that tile (thumb spacing 2 mm, e.g. brain MR): "
                        "the Q-Former reads the tile's encoder tokens instead of encoding the same 160^3 crop again "
                        "(cube/vlm/cube_vl.py; no parameter, the same outputs: any checkpoint continues with or without it)")
    p.add_argument("--seq-dropout", type=float, default=0.0,
                   help="study-level records (mrrate_study_*): each volume after the first (T1w) is dropped with this "
                        "probability in training (validation shows them all)")
    p.add_argument("--series-random", action="store_true",
                   help="study-level records: draw each sequence type's series from all its planes / repeats in "
                        "training (validation and evaluation use the preferred series)")
    p.add_argument("--no-grad-ckpt", action="store_true",
                   help="no gradient checkpointing (LLM and encoder): no recomputed forward, more activation memory")
    p.add_argument("--no-encoder-grad-ckpt", action="store_true",
                   help="no gradient checkpointing in the 3D encoder only (over half the per-sample compute); the LLM "
                        "keeps it")
    p.add_argument("--loss-on-labels-only", action="store_true",
                   help="logits only at the positions whose next token carries a label (the answer), not at every "
                        "position (image tokens, padding): the same loss up to the order of its fp32 sum, ~2 MB less "
                        "activation memory per other position")
    p.add_argument("--no-save", action="store_true", help="benchmarks: write no checkpoint at all")
    p.add_argument("--keep-all-cells", action="store_true",
                   help="every grid cell of the canvas (no dropping of cells outside the scan); with --max-tiles 1 "
                        "--grid-merge 1 --no-thumbnail every volume is exactly 8000 tokens")
    p.add_argument("--tile-rule", choices=octo3d.TILE_RULES, default="round",
                   help="tiles per axis: round(E / 320 mm), centre crop or pad, or ceil (the released Cube-VL): the "
                        "canvas pads only, never cuts the foreground (a layout over --max-tiles is skipped, not cropped)")
    p.add_argument("--cost-table", default="",
                   help="per-volume layouts (scripts/data/precompute_layout_costs.py, the run's layout options) for --balance-ranks / "
                        "--pair-by-length (finetune/cube_vl/sampler.py)")
    p.add_argument("--balance-ranks", action="store_true",
                   help="throughput: each optimizer step's samples go to the ranks by estimated cost (the same samples per step "
                        "as without it, so a --resume at a step boundary continues either way)")
    p.add_argument("--pair-by-length", action="store_true",
                   help="throughput: each rank's samples of a step sorted by estimated tokens before they are cut into "
                        "micro-batches (less right padding)")
    p.add_argument("--llm-ckpt-max-tokens", type=int, default=0,
                   help="throughput: LLM gradient checkpointing only for micro-batches of more than this many (padded) tokens "
                        "(0: always, the old behaviour); the same values, more activation memory below the limit")
    p.add_argument("--encoder-ckpt-max-tiles", type=int, default=0,
                   help="throughput (sft): encoder gradient checkpointing only for encoder batches of more than this many "
                        "160^3 tiles (0: always)")
    p.add_argument("--rotate-fractions", action="store_true",
                   help="a source with a fractional weight shows another part of its rows each epoch (a cycle through all "
                        "of them; the rows the --init-from run showed most come last) instead of the same subset every "
                        "epoch")
    p.add_argument("--raster", choices=octo3d.RASTERS, default="sra",
                   help="order of the grid tokens: (s, r, a) with a fastest, or (s, a, r) with r fastest = the MRoPE "
                        "(t, h, w) order (the released Cube-VL; Qwen3.5's DeltaNet layers read the order)")
    p.add_argument("--meta-dropout", type=float, default=0.5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--llm", choices=("lora", "full"), default="lora",
                   help="sft: LoRA adapters on the LLM (default) or every LLM weight trained (fp32 masters, --llm-lr)")
    p.add_argument("--llm-lr", type=float, default=1e-5,
                   help="--llm full: lr of the LLM weights (connectors keep --lr, the encoder --encoder-lr-mult x --lr)")
    p.add_argument("--dist-timeout-min", type=float, default=30.0,
                   help="NCCL timeout: the other ranks wait in the next all-reduce while rank 0 writes a checkpoint "
                        "(--llm full latest.pt ~51 GB)")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--insert-steps", default="", metavar="AT:EPOCH:START:N",
                   help="at global step AT, train N steps of epoch EPOCH's micro-batches from its step position START, then "
                        "continue the main order: the run gets N more steps and its LR schedule stretches to them (the "
                        "released SFT: 8000:1:1250:508, the 508 steps of epoch 1 an interrupted resume had skipped)")
    p.add_argument("--keep-every-epochs", type=float, default=0.0,
                   help="weights-only step<N>.pt every this many epochs (e.g. 0.5) instead of at each 1/10 of the run "
                        "(0); the last step's file is written either way, latest.pt still every --save-every steps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--use-wandb", action="store_true")
    p.add_argument("--wandb-project", default="woohyeon_med3d")
    p.add_argument("--wandb-entity", default="woohye0n-seoul-national-university")
    p.add_argument("--wandb-run-name", default="", help="default: the output directory's name")
    p.add_argument("--wandb-run-id", default="", help="resume logging into an existing run")
    return p.parse_args()


def init_wandb(args, info):
    """Rank 0 only. Returns the run, or None when W&B fails (the training goes on without it)."""
    try:
        import wandb
        id_file = args.output / "wandb_run_id.txt"
        run_id = args.wandb_run_id or (id_file.read_text().strip() if id_file.is_file() else "")
        cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        cfg.update({k: v for k, v in info.items() if k != "args"})
        kw = dict(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_run_name or args.output.name,
                  config=cfg)
        if run_id:
            kw.update(id=run_id, resume="allow")
        run = wandb.init(**kw)
        if not id_file.is_file() or id_file.read_text().strip() != run.id:   # a resume keeps it (the output may be full)
            id_file.write_text(run.id)
        print(f"[wandb] run={run.id} url={getattr(run, 'url', None)} {'(resumed)' if run_id else '(new)'}", flush=True)
        return run
    except Exception as exc:                                             # noqa: BLE001
        print(f"[wandb] disabled ({type(exc).__name__}: {exc})", flush=True)
        return None


def wandb_log(run, data: dict, step: int):
    """run.log, or None (logging off) after the first W&B error."""
    if run is None:
        return None
    try:
        run.log(data, step=step)
        return run
    except Exception as exc:                                             # noqa: BLE001
        print(f"[wandb] logging stopped at step {step} ({type(exc).__name__}: {exc})", flush=True)
        return None


def trainable_state(model) -> dict:
    """The trained tensors on the CPU (state_on_cpu): connectors, LoRA or (--llm full) every LLM weight, the SFT
    encoder."""
    enc, llm = _encoder_trained(model), _llm_trained(model)
    return state_on_cpu(model, lambda k: (any(t in k for t in CONNECTOR_TAGS) or "lora_" in k
                                          or ("octo3d.encoder" in k and enc) or (llm and k.startswith(LLM_PREFIXES))))


def state_on_cpu(model, keep) -> dict:
    """The state-dict tensors whose key keep(key) accepts, on the CPU (train.py's and grpo.py's checkpoints). A tied
    weight (an lm_head tied to embed_tokens) is ONE cpu tensor under both keys, so torch.save writes it once."""
    out, cpu = {}, {}
    for k, v in model.state_dict().items():
        if keep(k):
            alias = (v.data_ptr(), v.dtype, tuple(v.shape))
            if alias not in cpu:
                cpu[alias] = v.detach().cpu()
            out[k] = cpu[alias]
    return out


def load_ckpt(path) -> dict:
    """A checkpoint read memory-mapped on the CPU (--init-from / --resume here, eval.py, grpo.py): the tensors stay
    file-backed instead of resident on every rank."""
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


# grpo.py --lora-on-full: LoRA adapters trained over the whole LLM of a --llm full SFT checkpoint, frozen
# as their base. Its checkpoints hold the adapters + connectors + encoder only and name that file in args "llm_base" =
# {path (absolute), size, mtime_ns, sha256}; grpo.py --resume and eval.py load the base from there and refuse a file
# that is missing or not the same one (size or mtime_ns differ: a rewrite or a copy changes the mtime). The sha256 is
# hashed once, by rank 0 at the run's first start (~13 s for the 17 GB from the page cache), and kept as provenance:
# no other rank, resume or eval shard reads the 17 GB again for it.
def llm_base_record(path, sha256: str | None) -> dict:
    """The identity of an LLM base file, as checkpoints record it in args["llm_base"]."""
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256}


def file_sha256(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_llm_base(rec, who: str) -> str:
    """The path of the LLM base a --lora-on-full checkpoint names (rec = its args["llm_base"]; who = that checkpoint,
    for the message); [fatal] when the record is incomplete, the file is missing or its size / mtime_ns differ from the
    recorded ones -- the adapters are never put on another LLM."""
    if not isinstance(rec, dict) or not rec.get("path") or rec.get("size") is None or rec.get("mtime_ns") is None:
        raise SystemExit(f"[fatal] {who}: args llm_base {rec!r} is not a complete LLM base record (path, size, mtime_ns)")
    p = rec["path"]
    tail = (f"the LoRA adapters were trained over that file's LLM (size {rec['size']:,} B, sha256 {rec.get('sha256')}) "
            f"-- restore it there (on any other LLM they would be another model)")
    if not os.path.isfile(p):
        raise SystemExit(f"[fatal] {who}: its LLM base {p} is missing; {tail}")
    st = os.stat(p)
    diff = [f"{k} {rec[k]} -> {v}" for k, v in (("size", st.st_size), ("mtime_ns", st.st_mtime_ns)) if v != rec[k]]
    if diff:
        raise SystemExit(f"[fatal] {who}: its LLM base {p} is not the file it was trained on ({', '.join(diff)}); {tail}")
    return p


@torch.no_grad()
def load_llm_base(model, sd: dict, report: bool = False) -> dict:
    """The LLM of a --llm full checkpoint (sd: its trainable tensors; only the LLM_PREFIXES keys are read) into the
    model's LLM, cast to its parameters' dtype (bf16: the frozen base of grpo.py --lora-on-full, eval.py's model), BEFORE
    LoRA is injected (an adapted Linear's weight then moves to <name>.base_layer.weight). [fatal] unless sd holds
    exactly the model's LLM tensors. report: the cast's largest rounding against the file's tensors.
    -> {"tensors": n} (+ max_abs_rounding / its tensor / max_rel_rounding)"""
    own = {k: v for k, v in model.state_dict().items() if k.startswith(LLM_PREFIXES)}
    if any("lora_" in k or ".base_layer." in k for k in own):
        raise RuntimeError("load_llm_base: LoRA is already injected (load the base first)")
    llm = {k: v for k, v in sd.items() if k.startswith(LLM_PREFIXES) and "lora_" not in k}
    lack, extra = sorted(set(own) - set(llm)), sorted(set(llm) - set(own))
    if lack or extra:
        raise SystemExit(f"[fatal] LLM base: {len(lack)} of the model's {len(own)} LLM tensors missing (e.g. {lack[:2]}), "
                         f"{len(extra)} it lacks (e.g. {extra[:2]}) -- not a --llm full checkpoint of this model")
    model.load_state_dict(llm, strict=False)
    out = {"tensors": len(llm)}
    if report:
        worst, at, rel = 0.0, "", 0.0
        for k, v in llm.items():
            d = (own[k].float() - v.float()).abs()                       # own[k] shares the parameter's storage
            if not d.numel():
                continue
            if float(d.max()) > worst:
                worst, at = float(d.max()), k
            rel = max(rel, float((d / v.float().abs().clamp_min(1e-30)).max()))   # a zero rounds to zero
        out.update(max_abs_rounding=worst, max_abs_rounding_at=at, max_rel_rounding=rel)
    return out


def _encoder_trained(model) -> bool:
    return any(p.requires_grad for p in octo3d_module(model).encoder.parameters())


def _llm_trained(model) -> bool:
    """--llm full: the LLM's own weights train (LoRA adapters inside it do not count)."""
    m = model.module if hasattr(model, "module") else model
    return any(p.requires_grad for n, p in m.named_parameters() if n.startswith(LLM_PREFIXES) and "lora_" not in n)


def octo3d_module(model):
    m = model.module if hasattr(model, "module") else model
    while not hasattr(m, "octo3d") and hasattr(m, "model"):
        m = m.model
    return m.octo3d


def setup(args, model):
    """requires_grad + param groups per stage."""
    for p in model.parameters():
        p.requires_grad_(False)
    vis = octo3d_module(model)
    groups = [{"params": [p for n in CONNECTORS if hasattr(vis, n) for p in getattr(vis, n).parameters()],
               "lr_mult": 1.0, "name": "connectors"}]                     # (no thumb_projector without a thumbnail)
    if args.stage == "sft" and getattr(args, "llm", "lora") == "full":   # grpo.py's namespace has no llm: LoRA
        llm = [p for n, p in model.named_parameters() if n.startswith(LLM_PREFIXES)]   # a tied lm_head once
        # its own lr, not a multiple of --lr (group_lr, train.py's and grpo.py's optimizers): --lr x (llm_lr / lr)
        # raised ZeroDivisionError under --lr 0 (an lr-free val re-measure, or the LLM alone at --llm-lr)
        groups.append({"params": llm, "lr": args.llm_lr, "name": "llm"})
        groups.append({"params": list(vis.encoder.parameters()), "lr_mult": args.encoder_lr_mult, "name": "encoder"})
    elif args.stage == "sft":
        lm = inject_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout, lora_targets(args))
        lora = [p for n, p in lm.named_parameters() if "lora_" in n]
        groups.append({"params": lora, "lr_mult": 1.0, "name": "lora"})
        groups.append({"params": list(vis.encoder.parameters()), "lr_mult": args.encoder_lr_mult, "name": "encoder"})
    for g in groups:
        for p in g["params"]:
            p.requires_grad_(True)
            # fp32 master weights (the forward runs under bf16 autocast): with the bf16 weights the model loads in,
            # AdamW steps below a weight's bf16 spacing round to nothing -- measured on the smoke checkpoints, only
            # 38.9 % of the encoder's elements changed over 5 sft steps at its peak lr 2e-5
            p.data = p.data.float()
    return groups


def inject_lora(model, r: int, alpha: int, dropout: float, targets=LORA_TARGETS):
    """LoRA adapters (rank r, alpha, dropout; no bias) on the LLM's `targets` projections (LORA_TARGETS; a run's
    lora_targets()) -> the LLM module (setup(); eval.py with the checkpoint's r / alpha / targets and dropout 0)."""
    from peft import LoraConfig, inject_adapter_in_model
    lm = model.model.language_model
    inject_adapter_in_model(LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                       target_modules=list(targets), bias="none"), lm)
    return lm


def group_lr(args, g: dict) -> float:
    """A param group's initial lr in train.py's and grpo.py's optimizers (the schedule scales it): its own "lr" (the
    --llm full LLM: --llm-lr) or --lr x its lr_mult (connectors and LoRA 1, the encoder --encoder-lr-mult)."""
    return g["lr"] if "lr" in g else args.lr * g["lr_mult"]


# train.py args that shape the vision layout, with the value of every run before the option existed
LAYOUT_ARGS = (("grid_merge", octo3d.MERGE), ("no_thumbnail", False), ("keep_all_cells", False), ("max_tiles", 4),
               ("tile_rule", "round"), ("raster", "sra"))


def layout_changes(args, cargs: dict) -> list[str]:
    """--init-from: the vision layout options of the checkpoint's args that differ from this run's ("key a -> b"). A
    key the checkpoint lacks is the old default (it predates the option). Not thumb_from_tile: a throughput option
    (no parameter, the same outputs; octo3d), any checkpoint continues with or without it."""
    out = []
    for k, default in LAYOUT_ARGS:
        theirs = cargs.get(k)
        theirs = default if theirs is None else theirs
        if str(theirs) != str(getattr(args, k)):                         # str: as grpo.py's adopt_shape
            out.append(f"{k} {theirs!r} -> {getattr(args, k)!r}")
    return out


# the vision options of a run (train.py's args) or of a checkpoint (its args dict; a key it lacks = the LAYOUT_ARGS
# value, the one before the option existed) as each consumer takes them -- train.py, eval.py and grpo.py alike
def vision_kw(a) -> dict:
    """build_qwen35_3d kwargs: {} at the defaults (grid_merge / thumbnail only when either differs), thumb_from_tile
    only when set and only with a thumbnail (it saves compute, see octo3d)."""
    a, d = (a if isinstance(a, dict) else vars(a)), dict(LAYOUT_ARGS)
    merge, thumb = int(a.get("grid_merge", d["grid_merge"])), not bool(a.get("no_thumbnail", d["no_thumbnail"]))
    kw = {} if (merge, thumb) == (octo3d.MERGE, True) else dict(grid_merge=merge, thumbnail=thumb)
    if thumb and bool(a.get("thumb_from_tile", False)):
        kw["thumb_from_tile"] = True
    return kw


def layout_options(a) -> dict:
    """OctoVolumeDataset's layout kwargs (grid_merge / thumbnail / keep_all_cells / tile_rule / raster; max_tiles apart;
    plan_layout's names: dataset.plan_layout_kw). A checkpoint without tile_rule / raster predates them: round / sra."""
    a, d = (a if isinstance(a, dict) else vars(a)), dict(LAYOUT_ARGS)
    return dict(grid_merge=int(a.get("grid_merge", d["grid_merge"])),
                thumbnail=not bool(a.get("no_thumbnail", d["no_thumbnail"])),
                keep_all_cells=bool(a.get("keep_all_cells", d["keep_all_cells"])),
                tile_rule=str(a.get("tile_rule") or d["tile_rule"]), raster=str(a.get("raster") or d["raster"]))


def layout_line(a) -> str:
    """The vision layout of these args in words (train.py's and grpo.py's start-up line)."""
    return (f"max_tiles {a.max_tiles}, grid cells {16 * a.grid_merge} mm (merge {a.grid_merge}), thumbnail "
            f"{'off' if a.no_thumbnail else 'on (64 Q-Former tokens)'}"
            f"{' (1-tile layouts at 2 mm: from the encoder tokens of the tile)' if a.thumb_from_tile else ''}, "
            f"{'every cell kept' if a.keep_all_cells else 'cells outside the scan dropped'}, tiles "
            f"{'ceil (pad only)' if getattr(a, 'tile_rule', 'round') == 'ceil' else 'round (crop or pad)'}, grid order "
            f"{'(s, a, r), r fastest' if getattr(a, 'raster', 'sra') == 'sar' else '(s, r, a), a fastest'}")


def load_init(args, model, groups, main_proc: bool) -> None:
    """--init-from: the checkpoint's trainable tensors into the (fp32) params. Memory-mapped and released on return
    (a plain torch.load keeps the whole file resident on every rank for the run: ~15.8 GiB x 8 ranks for the
    --llm full weights, ~47.5 GiB x 8 for a latest.pt with its optimizer). Stops when the checkpoint was trained
    with other vision layout options or lacks a connector tensor this model trains (that tensor would stay randomly
    initialised: e.g. a --no-thumbnail align under a thumbnail SFT, 78 thumb_projector tensors) unless
    --allow-layout-change. Encoder / LoRA / LLM tensors may be absent (an align checkpoint has the connectors only)."""
    blob = load_ckpt(args.init_from)
    sd = blob.get("trainable", blob)
    cargs = blob.get("args") if "trainable" in blob else None
    if isinstance(cargs, dict) and cargs.get("llm_base"):               # grpo.py --lora-on-full: LoRA over its LLM
        raise SystemExit(f"[fatal] --init-from {args.init_from}: a grpo.py --lora-on-full checkpoint (LoRA adapters over "
                         f"the LLM of {cargs['llm_base'].get('path')}); continuing it here is not supported (the "
                         f"adapters would sit on --model-id's own LLM) -- start from that SFT checkpoint instead")
    if isinstance(cargs, dict) and cargs.get("backbone", "qwen35") != args.backbone:
        raise SystemExit(f"[fatal] --init-from {args.init_from}: trained with --backbone {cargs.get('backbone', 'qwen35')}, this "
                         f"run is --backbone {args.backbone} (its connectors map into another LLM's embedding space)")
    if isinstance(cargs, dict) and cargs.get("model_id") and Path(str(cargs["model_id"])).name != Path(str(args.model_id)).name \
            and main_proc:
        print(f"[warn] --init-from {args.init_from}: trained on --model-id {cargs['model_id']}, this run uses {args.model_id}",
              flush=True)
    changes = layout_changes(args, dict(cargs)) if isinstance(cargs, dict) else []
    names = {id(p): n for n, p in model.named_parameters()}
    conn = [names[id(p)] for g in groups if g["name"] == "connectors" for p in g["params"]]
    lack = [n for n in conn if n not in sd]
    why = (([f"trained with other vision layout options ({', '.join(changes)})"] if changes else [])
           + ([f"lacks {len(lack)} of this model's {len(conn)} connector tensors, e.g. {lack[:3]} (they would stay "
               f"randomly initialised)"] if lack else []))
    if why and not args.allow_layout_change:
        raise SystemExit(f"[fatal] --init-from {args.init_from}: {'; '.join(why)} -- launch with the checkpoint's "
                         f"options, or --allow-layout-change to start from it anyway")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"--init-from has keys this model lacks: {unexpected[:5]}")
    if main_proc:
        print(f"[init] {len(sd)} tensors from {args.init_from}", flush=True)
        if cargs is None:
            print("[warn] --init-from has no train.py args: its vision layout options are not checked", flush=True)
        if why:
            print(f"[init] --allow-layout-change: {'; '.join(why)}", flush=True)


def keep_steps(total: int, steps_per_epoch: int, every_epochs: float = 0.0) -> set[int]:
    """Steps whose weights-only step<N>.pt is kept besides latest.pt: each 1/10 of the run (the 10th = the final
    step, whose file the end of main() writes either way), or every `every_epochs` epochs (--keep-every-epochs; the
    released SFT: 0.5)."""
    if every_epochs > 0:
        every = every_epochs * steps_per_epoch
        return {int(round(k * every)) for k in range(1, int(total / every + 1e-9) + 1)}
    return {math.ceil(k * total / 10) for k in range(1, 10)}


def parse_insert(spec: str, accum: int) -> dict | None:
    """--insert-steps AT:E:S:N -> micro-batch units: at the global step AT, N steps of epoch E's micro-batches from its
    step position S (each step = accum micro-batches per rank)."""
    if not spec:
        return None
    at, e, s0, n = (int(x) for x in spec.split(":"))
    if min(at, e, s0) < 0 or n < 1:
        raise SystemExit(f"[fatal] --insert-steps {spec}: want AT:EPOCH:START:N with N >= 1")
    return {"at": at * accum, "epoch": e, "start": s0 * accum, "n": n * accum, "steps": n, "at_step": at}


def data_plan(gmicro: int, total_micro: int, per_epoch: int, ins: dict | None):
    """Segments (kind, epoch, first micro-batch, count) from the global micro-batch gmicro to total_micro: the main order
    (epoch e = its micro-batches [e * per_epoch, (e + 1) * per_epoch), cut at epoch ends), and with `ins` its N inserted
    micro-batches of epoch E at ins["at"], after which the main order continues where it stopped (its data position is the
    global position minus the inserted micro-batches). A resume anywhere gets the rest of the same plan."""
    while gmicro < total_micro:
        if ins and ins["at"] <= gmicro < ins["at"] + ins["n"]:
            off = gmicro - ins["at"]
            n = min(ins["n"] - off, total_micro - gmicro)
            yield "insert", ins["epoch"], ins["start"] + off, n
            gmicro += n
            continue
        data = gmicro if not ins or gmicro < ins["at"] else gmicro - ins["n"]
        stop = ins["at"] if ins and gmicro < ins["at"] else total_micro
        epoch, first = divmod(data, per_epoch)
        n = min(stop - gmicro, per_epoch - first)
        yield "main", epoch, first, n
        gmicro += n


def rotation_prior(args, main_proc: bool) -> dict:
    """--rotate-fractions: the copies of each manifest row in the --init-from run (its args' manifests / weights / seed
    replayed: dataset.replay_exposure); {} without --init-from (the cycles are then plain shuffles). [fatal] when the
    replay does not give that run's number of examples (its info.json): a manifest changed since."""
    if not args.init_from:
        if main_proc:
            print("[warn] --rotate-fractions without --init-from: no earlier run whose rows go last; the cycles are "
                  "shuffles", flush=True)
        return {}
    cargs = load_ckpt(args.init_from).get("args")
    if not isinstance(cargs, dict) or not cargs.get("manifests"):
        raise SystemExit(f"[fatal] --rotate-fractions: {args.init_from} carries no train.py args (manifests) to replay")
    prior = replay_exposure(list(cargs["manifests"]), cargs.get("manifest_weights"), int(cargs.get("seed", 0)))
    n = sum(int(v.sum()) for v in prior.values())
    info = Path(args.init_from).parent / "info.json"
    want = json.loads(info.read_text()).get("examples") if info.is_file() else None
    if want is not None and int(want) != n:
        raise SystemExit(f"[fatal] --rotate-fractions: replaying the draw of {args.init_from} gives {n:,} examples, its "
                         f"info.json {int(want):,} (a manifest changed since that run)")
    if main_proc:
        print(f"[init] rotate: the draw of {args.init_from} replayed ({len(prior)} manifests, {n:,} examples"
              f"{' = its info.json' if want is not None else '; no info.json to check'})", flush=True)
    return prior


class LabelLogits:
    """--loss-on-labels-only: a forward pre-hook on the LLM's lm_head hands it only the hidden states of the positions
    whose next token carries a label (the answer), so the logits are [n_labels, vocab] instead of [B, T, vocab] for
    every image / pad position too (bf16 logits, their fp32 copy and log-softmax, the gradients: ~2 MB per position at
    a 151,936-token vocabulary). loss() = transformers' ForCausalLMLoss (fp32 logits, labels shifted left by
    one, the mean cross entropy over the unignored positions) on those rows: the same terms, only the order of the
    fp32 sum differs."""

    def __init__(self, head):
        self.rows = None
        head.register_forward_pre_hook(self._select)

    def _select(self, module, inputs):
        if self.rows is None:
            return None
        h = inputs[0]
        return (h.reshape(-1, h.shape[-1]).index_select(0, self.rows),) + tuple(inputs[1:])

    def loss(self, model, kw: dict, labels: torch.Tensor, dev) -> torch.Tensor:
        """kw = the model inputs without labels; labels = the batch's (CPU) labels -> the mean token loss."""
        shift = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:].reshape(-1)   # = ForCausalLMLoss's shift
        rows = (shift != -100).nonzero().squeeze(1)                      # on the CPU: no GPU sync
        self.rows = rows.to(dev, non_blocking=True)
        try:
            logits = model(**kw).logits                                  # [n_labels, vocab]
        finally:
            self.rows = None
        return torch.nn.functional.cross_entropy(logits.float(), shift[rows].to(dev, non_blocking=True))


def main():
    args = parse_args()
    args.lr = args.lr if args.lr is not None else (1e-3 if args.stage == "align" else 2e-4)
    if args.llm == "full" and args.stage != "sft":
        raise SystemExit("--llm full is an sft option (align trains the connectors only)")
    full = args.llm == "full" and args.stage == "sft"
    latest = resolve_latest(args.output)            # or its /tmp fallback copy when a full output put a newer one there
    old = [n for n in ("wandb_run_id.txt", "train_log.jsonl") if (args.output / n).exists()]
    if old and not args.wandb_run_id and not (args.resume and latest.exists()):   # no latest.pt: --resume = step 0
        how = "no latest.pt, so --resume would start at step 0 and" if args.resume else "a fresh run would"
        raise SystemExit(f"[fatal] {args.output} holds {' and '.join(old)} of an earlier run and {how} continue it "
                         f"(W&B drops the steps below the old run's last one; train_log.jsonl is appended to) -- move "
                         f"them (or the directory) away{', or --resume that run' if latest.exists() else ''}")
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=args.dist_timeout_min))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    main_proc = rank == 0
    torch.manual_seed(args.seed + rank)
    args.output.mkdir(parents=True, exist_ok=True)

    args.model_id = args.model_id or DEFAULT_MODEL_ID[args.backbone]
    args.lora_targets = list(lora_targets(args))                         # saved with the args: eval.py / grpo.py re-inject these
    build = BUILD[args.backbone]
    keys = MODEL_KEYS[args.backbone]
    if (args.grid_merge != 2 or args.no_thumbnail or args.tile_rule != "round" or args.raster != "sra") \
            and args.backbone not in QWEN_BACKBONES:
        raise SystemExit("--grid-merge 1 / --no-thumbnail / --tile-rule / --raster: the qwen35 backbone only")
    if args.thumb_from_tile and (args.backbone not in QWEN_BACKBONES or args.no_thumbnail):
        raise SystemExit("--thumb-from-tile: the qwen35 backbone with its thumbnail only")
    vis_kw = vision_kw(args)
    if args.loss_on_labels_only and args.backbone not in QWEN_BACKBONES:
        raise SystemExit("--loss-on-labels-only: the qwen35 backbone only")
    if args.no_grad_ckpt or args.no_encoder_grad_ckpt:
        vis_kw["grad_checkpointing"] = False
    model, processor = build(args.model_id, encoder_ckpt=args.encoder_ckpt,
                                               attn_implementation=args.attn, **vis_kw)
    groups = setup(args, model)
    if args.init_from:
        load_init(args, model, groups, main_proc)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if main_proc and args.no_encoder_grad_ckpt:
            print("[init] gradient checkpointing off in the encoder (the LLM keeps it)", flush=True)
    elif main_proc:
        print("[init] gradient checkpointing off (LLM and encoder)", flush=True)
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:          # Qwen3.5 reads text_config.use_cache (true
        model.config.text_config.use_cache = False                       # there): no hybrid cache in train / val forwards
    model.to(dev)
    if args.stage == "align":
        octo3d_module(model).encoder.eval()

    lay_kw = layout_options(args)
    if main_proc:
        print(f"[init] vision layout: {layout_line(args)}", flush=True)
    # max_length: a study sample drops optional sequences until its image blocks fit (the collator's ValueError would
    # end the whole run); check_token_budget: [fatal] at startup when a fixed layout cannot fit at all
    prior = rotation_prior(args, main_proc) if args.rotate_fractions else None
    ds = OctoVolumeDataset(args.manifests, weights=args.manifest_weights, seed=args.seed,
                           meta_dropout=args.meta_dropout, max_tiles=args.max_tiles, seq_dropout=args.seq_dropout,
                           series_random=args.series_random, max_length=args.max_length,
                           rotate=args.rotate_fractions, prior=prior, **lay_kw)
    ds.check_token_budget(args.max_length)
    if main_proc and args.rotate_fractions:
        for line in ds.rotation_lines() or ["no source has a fractional weight: nothing rotates"]:
            print(f"[init] rotate {line}", flush=True)
    if main_proc and args.series_random:
        print("[init] study records: each sequence type's series drawn from all its planes / repeats", flush=True)
    if main_proc and args.seq_dropout > 0:
        print(f"[init] study records: T1w always, every other sequence dropped with p {args.seq_dropout:g}", flush=True)
    collate = COLLATOR[args.backbone](processor, max_length=args.max_length, train=True)
    accum = args.grad_accum or max(1, 256 // (world * args.batch_size))
    if args.balance_ranks or args.pair_by_length:
        # the same epoch order and samples per step as the ResumableSampler below (finetune/cube_vl/sampler.py)
        if not args.cost_table:
            raise SystemExit("[fatal] --balance-ranks / --pair-by-length need --cost-table")
        table = load_cost_table(args.cost_table)                         # parsed once: rotation prices each epoch
        cost_kw = dict(stage=args.stage, thumb_from_tile=bool(args.thumb_from_tile),
                       ckpt_max_tokens=args.llm_ckpt_max_tokens, batch=args.batch_size)
        costs, toks = sample_costs(ds.records, table, **cost_kw)
        sampler = StepBatchSampler(len(ds), world=world, rank=rank, batch=args.batch_size, accum=accum, seed=args.seed,
                                   costs=costs, tokens=toks, balance=args.balance_ranks, pair=args.pair_by_length)
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.num_workers, collate_fn=collate, pin_memory=True,
                            persistent_workers=args.num_workers > 0, prefetch_factor=2 if args.num_workers else None)
        if main_proc:
            print(f"[init] step sampler: balance {args.balance_ranks}, pair {args.pair_by_length}, costs of {len(ds)} "
                  f"samples from {args.cost_table} (median {int(np.median(toks))} tokens)", flush=True)
    else:
        sampler = ResumableSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
        loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
                            collate_fn=collate, pin_memory=True, persistent_workers=args.num_workers > 0,
                            prefetch_factor=2 if args.num_workers else None)
    val_loader = None
    if args.val_manifests:
        vds = OctoVolumeDataset(args.val_manifests, seed=args.seed, meta_dropout=0.0, max_tiles=args.max_tiles,
                                max_length=args.max_length, **lay_kw)
        vds.check_token_budget(args.max_length)
        idx = stratified_indices(vds.source_ranges, args.val_examples) if args.val_examples < len(vds) else range(len(vds))
        vset = Subset(vds, list(idx)[rank::world])
        val_loader = DataLoader(vset, batch_size=args.batch_size, num_workers=2, collate_fn=collate)
    steps_per_epoch = max(1, len(loader) // accum)
    main_total = args.max_steps or int(math.ceil(steps_per_epoch * args.epochs))
    ins_micro = parse_insert(args.insert_steps, accum)
    if ins_micro and not isinstance(sampler, StepBatchSampler):
        raise SystemExit("[fatal] --insert-steps needs the step sampler (--balance-ranks / --pair-by-length)")
    total = main_total + (ins_micro["steps"] if ins_micro else 0)        # the cosine below runs to the end of it
    warmup = max(1, int(args.warmup_ratio * main_total))
    opt = torch.optim.AdamW([{"params": g["params"], "lr": group_lr(args, g)} for g in groups],
                            lr=args.lr, weight_decay=args.weight_decay,
                            fused=True if full else None)                # foreach would add ~17 GB of temporaries

    def lr_at(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(total - warmup, 1))
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    start, latest_step = 0, -1                                           # latest_step: the step latest.pt holds
    if args.resume and latest.exists():
        # mmap: every rank maps the same file (one page-cache copy) instead of reading its own -- 8 x 51 GB for --llm full
        blob = load_ckpt(latest)
        missing, unexpected = model.load_state_dict(blob["trainable"], strict=False)
        names = {id(p): n for n, p in model.named_parameters()}
        lack = [names[id(p)] for g in groups for p in g["params"] if names[id(p)] not in blob["trainable"]]
        if unexpected or lack:
            raise SystemExit(f"[fatal] --resume {latest}: {len(unexpected)} unexpected / {len(lack)} trainable tensors "
                             f"missing, e.g. {(unexpected + lack)[:3]}")
        opt.load_state_dict(blob["optimizer"]); sched.load_state_dict(blob["scheduler"])
        start = latest_step = int(blob["step"])
        del blob
        if main_proc:
            print(f"[resume] {latest}: step {start}", flush=True)
    elif args.resume and main_proc:                                      # no earlier run there, or --wandb-run-id
        print(f"[resume] no {latest}: starting at step 0", flush=True)
    raw = model
    label_logits = LabelLogits(raw.get_output_embeddings()) if args.loss_on_labels_only else None
    # --llm-ckpt-max-tokens: the LLM's decoder layers check their own gradient_checkpointing flag at each call
    # (transformers GradientCheckpointingLayer), so it is switched per micro-batch by its padded token count
    llm_ckpt = [m for n, m in raw.named_modules() if n.startswith("model.language_model.")
                and hasattr(m, "_gradient_checkpointing_func")] if (args.llm_ckpt_max_tokens > 0 and not args.no_grad_ckpt) else []
    if args.encoder_ckpt_max_tiles > 0:
        octo3d_module(raw).ckpt_max_tiles = int(args.encoder_ckpt_max_tiles)
    if main_proc and (llm_ckpt or args.encoder_ckpt_max_tiles > 0):
        print(f"[init] gradient checkpointing: LLM above {args.llm_ckpt_max_tokens} tokens per micro-batch "
              f"({len(llm_ckpt)} layers), encoder above {args.encoder_ckpt_max_tiles or 'any'} tiles", flush=True)
    if world > 1:
        model = DDP(model, device_ids=[local], find_unused_parameters=False,
                    gradient_as_bucket_view=full)                        # --llm full: grads = the buckets, no 2nd copy
    wb = None
    kept = keep_steps(main_total, steps_per_epoch, args.keep_every_epochs)
    if ins_micro:                              # the same data positions: steps after the inserted ones move by N
        kept = {k if k <= ins_micro["at_step"] else k + ins_micro["steps"] for k in kept}
    if main_proc:
        n_tr = {g["name"]: sum(p.numel() for p in g["params"]) for g in groups}
        info = {"args": {k: str(v) for k, v in vars(args).items()}, "trainable": n_tr, "examples": len(ds),
                "world": world, "batch": args.batch_size, "accum": accum, "effective": world * args.batch_size * accum,
                "steps_per_epoch": steps_per_epoch, "total_steps": total, "warmup": warmup,
                "main_steps": main_total, "insert_steps": args.insert_steps,
                "kept_steps": sorted(kept | {total}),
                "llm": args.llm if args.stage == "sft" else "frozen",
                "lr_per_group": {g["name"]: group_lr(args, g) for g in groups},
                "trainable_dtypes": sorted({str(p.dtype) for g in groups for p in g["params"]})}
        info_path = write_text(args.output, "info.json", json.dumps(info, indent=1))   # output full: the fallback
        if info_path is None or info_path.parent != args.output:
            print(f"[init] info.json {'not written' if info_path is None else f'written to {info_path}'} (output full)",
                  flush=True)
        print(f"[init] {json.dumps(info)}", flush=True)
        if args.use_wandb:
            wb = init_wandb(args, info)

    def save(step, name="latest.pt", optimizer=True):
        # a full output file system: the file goes to /tmp/cube_ckpt_fallback/<run> instead of ending the run, and
        # back to args.output after the next checkpoint written there (ckpt_store.py)
        if main_proc and not args.no_save:
            t0 = time.time()
            blob = {"trainable": trainable_state(raw), "step": step, "args": vars(args)}
            if optimizer:
                blob.update(optimizer=opt.state_dict(), scheduler=sched.state_dict())
            log = lambda m: print(m, flush=True)                         # noqa: E731
            path = write_checkpoint(blob, args.output, name, log=log)
            home = path.parent == args.output
            print(f"[save] {name} step {step}: {path.stat().st_size / 2**30:.1f} GiB in {time.time() - t0:.0f} s"
                  f"{'' if home else f' into the fallback {path.parent} (output full)'}", flush=True)
            if home:
                restore_fallback(args.output, log=log)

    def model_inputs(b, labels=True):
        kw = {k: b[k].to(dev, non_blocking=True) for k in keys if labels or k != "labels"}
        return kw

    def forward_loss(b):
        """The batch's mean token loss (under the caller's autocast); the model output (its logits) is not kept."""
        if label_logits is None:
            return model(**model_inputs(b)).loss
        return label_logits.loss(model, model_inputs(b, labels=False), b["labels"], dev)

    def evaluate():
        if val_loader is None:
            return None
        model.eval()
        tot = torch.zeros(2, device=dev)
        with torch.no_grad():
            for b in val_loader:
                octo3d.set_volume_context(raw, b["volumes"].to(dev, non_blocking=True), b["g2w"], b["layouts"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = forward_loss(b)
                n = (b["labels"][:, 1:] != -100).sum().to(dev)
                tot += torch.stack([loss.float() * n, n.float()])
        if world > 1:
            dist.all_reduce(tot)
        model.train()
        if args.stage == "align":
            octo3d_module(raw).encoder.eval()
        return (tot[0] / tot[1].clamp(min=1)).item()

    model.train()
    if args.stage == "align":
        octo3d_module(raw).encoder.eval()
    # step s = s * accum micro-batches of the data order, which data_plan() splits into segments: the main order (epoch e =
    # its micro-batches [e * len(loader), (e + 1) * len(loader))) and, with --insert-steps AT:E:S:N, N steps of epoch E's
    # micro-batches from step position S put at global step AT, the main order resuming after them. A resume continues
    # inside the plan; every segment checks that the first batch the loader draws is its planned position ([fatal]
    # otherwise).
    step, micro = start, start * accum
    plan = list(data_plan(micro, total * accum, len(loader), ins_micro))
    if main_proc:
        print(f"[resume] step {start}: " if start else "[plan] ", end="", flush=True)
        print("; ".join(f"{k} epoch {e} micro-batches {f}-{f + n} ({n // accum} steps)" for k, e, f, n in plan[:6])
              + (f"; ... {len(plan)} segments" if len(plan) > 6 else ""), flush=True)
    t_last, n_acc, tok_acc, n_noc = time.time(), 0, 0, 0
    # the loss sum stays on the GPU (fp64: the same sum as the Python floats of .item()) and is read once per logged
    # step -- .item() on every micro-batch was a GPU sync each
    loss_acc = torch.zeros((), dtype=torch.float64, device=dev)
    log_dir = [args.output]
    mem = None

    def log_line(rec):           # rank 0: train_log.jsonl, or its fallback copy while the output is full (no crash)
        p = append_line(args.output, "train_log.jsonl", json.dumps(rec) + "\n")
        where = None if p is None else p.parent
        if where != log_dir[0]:
            print(f"[log] train_log.jsonl lines now {'lost' if p is None else f'go to {p}'}", flush=True)
            log_dir[0] = where

    def train_micro(b, epoch, inserted):
        """One micro-batch: forward / backward, and at each accum-th the optimiser step, logging, validation and saves."""
        nonlocal step, micro, n_acc, tok_acc, n_noc, t_last, wb, latest_step, mem
        octo3d.set_volume_context(raw, b["volumes"].to(dev, non_blocking=True), b["g2w"], b["layouts"])
        if llm_ckpt:
            on = int(b["input_ids"].numel()) > args.llm_ckpt_max_tokens
            if on != llm_ckpt[0].gradient_checkpointing:
                for m in llm_ckpt:
                    m.gradient_checkpointing = on
            n_noc += not on
        sync = (micro + 1) % accum == 0
        ctx = model.no_sync() if (world > 1 and not sync) else _null()
        with ctx:
            with torch.autocast("cuda", dtype=torch.bfloat16):      # fp32 trainable weights, bf16 compute
                loss = forward_loss(b)
            (loss / accum).backward()
        loss_acc.add_(loss.detach().double()); n_acc += 1; tok_acc += int(b["attention_mask"].sum())
        micro += 1
        if not sync:
            return False
        gnorm = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step(); sched.step()
        opt.zero_grad(set_to_none=not full)                          # --llm full: keep the bucket views
        step += 1
        if step % args.log_every == 0 or step == 1:                  # every rank: the memory max is a collective
            mem = torch.tensor([torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev)],
                               dtype=torch.float64, device=dev) / 2**30
            if world > 1:
                dist.all_reduce(mem, op=dist.ReduceOp.MAX)
            torch.cuda.reset_peak_memory_stats(dev)
        if main_proc and (step % args.log_every == 0 or step == 1):
            dt = (time.time() - t_last) / (args.log_every if step > 1 else 1)
            rec = {"step": step, "loss": loss_acc.item() / max(n_acc, 1), "lr": sched.get_last_lr()[0],
                   "grad_norm": float(gnorm), "s_per_step": dt,
                   "tokens_per_seq": tok_acc / max(n_acc * args.batch_size, 1),
                   "eta_h": dt * (total - step) / 3600, "epoch": epoch,
                   **({"inserted": 1} if inserted else {}),
                   "max_alloc_gb": round(float(mem[0]), 1), "max_reserved_gb": round(float(mem[1]), 1)}
            if llm_ckpt:
                rec["llm_ckpt_off"] = round(n_noc / max(n_acc, 1), 3)    # micro-batches without LLM recompute
            print(f"[train] {json.dumps(rec)}", flush=True)
            log_line(rec)
            wb = wandb_log(wb, {f"train/{k}": v for k, v in rec.items() if k != "step"}, step)
            t_last, n_acc, tok_acc, n_noc = time.time(), 0, 0, 0
            loss_acc.zero_()
        if args.val_every and step % args.val_every == 0:
            v = evaluate()
            if main_proc and v is not None:
                print(f"[val] step {step} loss {v:.4f}", flush=True)
                log_line({"step": step, "val_loss": v})
                wb = wandb_log(wb, {"val/loss": v}, step)
        if step % args.save_every == 0:
            save(step)
            latest_step = step
        if step in kept:
            save(step, f"step{step}.pt", optimizer=False)
        return True

    for kind, epoch, first, n in plan:
        sampler.set_epoch(epoch); ds.set_epoch(epoch)
        if ds.rotating and epoch and isinstance(sampler, StepBatchSampler):   # this epoch's rows: the sampler's costs
            sampler.costs, sampler.tokens = sample_costs(ds.epoch_records(epoch), table, **cost_kw)
            if main_proc:
                print(f"[epoch] {epoch}: rotated sources priced (median {int(np.median(sampler.tokens))} tokens)",
                      flush=True)
        if kind == "insert":                         # the persistent loader draws the listed micro-batches (sampler.override)
            sampler.override = sampler.epoch_batches()[first:first + n]
            want = sampler.override[0]
        else:
            sampler.skip = first * args.batch_size
            want = (sampler.epoch_batches()[first] if isinstance(sampler, StepBatchSampler)
                    else sampler.epoch_indices()[first * args.batch_size])
        done = 0
        for b in loader:
            if done == 0:
                # the batch the DataLoader drew first (from the iterator it uses: it calls iter() on the sampler twice)
                if sampler.first_drawn != want:
                    raise SystemExit(f"[fatal] step {step}: the loader drew {str(sampler.first_drawn)[:80]} first, not "
                                     f"{kind} epoch {epoch}'s micro-batch {first} {str(want)[:80]}")
                if main_proc and (step == start or kind == "insert" or first):
                    print(f"[resume] check: the first batch drawn is micro-batch {first} of epoch {epoch} ({kind})",
                          flush=True)
            train_micro(b, epoch, kind == "insert")
            done += 1
            if done == n:
                break
        if done != n:
            raise SystemExit(f"[fatal] {kind} epoch {epoch} from micro-batch {first}: {done} of {n} drawn")
        sampler.skip, sampler.override = 0, None
    if step != total:
        raise SystemExit(f"[fatal] the plan ended at step {step}, not {total}")
    v = evaluate()
    if main_proc and v is not None:
        print(f"[val] final step {step} loss {v:.4f}", flush=True)
        log_line({"step": step, "val_loss": v, "final": True})
        wb = wandb_log(wb, {"val/loss": v}, step)
    # the final step file is weights-only like the other nine (it was a second full copy of latest.pt, +31.7 GiB for
    # --llm full), and latest.pt is not written again when the loop's save_every just wrote this step
    if latest_step != step:
        save(step)
    if step not in kept:                                                 # a short run's last tenth can be the end
        save(step, f"step{step}.pt", optimizer=False)
    if main_proc:
        print(f"[done] {args.stage} {args.output} step {step}", flush=True)
    if wb is not None:
        try:
            wb.finish()                                                  # without it the last points can be lost
        except Exception as exc:                                         # noqa: BLE001
            print(f"[wandb] finish failed ({type(exc).__name__}: {exc})", flush=True)
    if world > 1:
        dist.destroy_process_group()


class ResumableSampler(DistributedSampler):
    """DistributedSampler whose next pass can start `skip` indices in, so a --resume continues the epoch's order
    instead of replaying it from its first batch; first_drawn as StepBatchSampler's (an index here)."""
    skip = 0
    first_drawn = None

    def epoch_indices(self) -> list[int]:
        return list(super().__iter__())

    def __iter__(self):
        idx = list(super().__iter__())
        return self._draw(idx[self.skip:])              # kept until train.py clears it at the epoch's end (StepBatchSampler)

    def _draw(self, idx):
        for k, i in enumerate(idx):
            if k == 0:
                self.first_drawn = i
            yield i


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
