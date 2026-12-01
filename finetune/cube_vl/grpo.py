"""GRPO for Cube-VL (cube/vlm/cube_vl.py, SFT by finetune/cube_vl/train.py).

The recipe (NV-Reason-CT S3.7-3.8): reward w_set x set-F1 of the <answer> block (zero unless exactly one well-formed
block) + a bounded length penalty (finetune/cube_vl/rewards.py); advantage (r - group mean) / (std over the whole
distributed batch + eps); token-level aggregation (each completion's summed log-prob x its advantage / the token count
of the whole distributed batch); one update per sampled batch, so the clipped objective's ratio is exactly 1; no
reference KL unless --kl-coef > 0. Details:

  * --kl-coef B: each completion's reward becomes r - B x KL, KL = the mean over its tokens of the k1 estimate
    log pi(c_t) - log pi_ref(c_t) of KL(pi || pi_ref): log pi from generation (the sampling policy, want_logprobs),
    log pi_ref from a frozen copy of --kl-ref (default --init-from) under teacher forcing, built as the policy (fp32
    masters, bf16 autocast, its own GroupVision). In the reward (no gradient through it) k1 gives the policy gradient
    of E[r] - B x KL(pi || pi_ref); the k3 estimate exp(d) - d - 1 (d = log pi_ref - log pi) there would give that of
    KL(pi || pi_ref) - KL(pi_ref || pi), no pull towards the reference (a sharper policy is pushed sharper). The KL
    enters before the group-relative advantage; logged as kl (k1 per token), kl_k3 (k3 per token, >= 0: a read-out of
    the same KL, not in the reward) and kl_pen (B x kl); --resume refuses another B or reference.

  * model: train.py's BUILD (build_qwen35_3d) + LoRA with the SFT checkpoint's r / alpha (dropout 0) + the SFT checkpoint's trainable
    tensors -- connectors, LoRA AND the SFT-trained encoder. Shape (model id, encoder file, attention, max tiles, LoRA
    r / alpha, and train.py's vision layout options --grid-merge / --no-thumbnail / --keep-all-cells) is read from the
    checkpoint and builds the model, the dataset's layouts and the saved args; an explicit value that disagrees
    aborts (a GRPO on another layout than its SFT's would train under the wrong layout while its saved args name the
    SFT's). --thumb-from-tile is a throughput option (no parameter, the same outputs; cube/vlm/cube_vl.py), never a conflict: the
    SFT's setting, or on with the flag. Trainable = train.setup's groups at train.group_lr (connectors + LoRA at
    --lr, encoder at --encoder-lr-mult x --lr; --freeze-encoder drops the encoder), fp32 master weights cast BEFORE
    loading (a bf16 cast first would round the fp32 SFT weights), bf16 autocast forwards.
  * every checkpoint stores the encoder, trained or not. eval.py / --resume rebuild the encoder from the PRETRAINED
    file when a checkpoint lacks it, under connectors trained on the SFT encoder, without an error.
  * the volume is encoded once without grad for the G samples and once with grad for the policy gradient, and the
    embeddings are replayed for every row (GroupVision); the policy-gradient rows get them through a detached leaf,
    so the vision backward runs once per group however many microbatches the rows are split into.
  * length band from THIS tokenizer: ctrate_report_list_train targets + <|im_end|> are p5 183 / p95 643 Qwen3 tokens
    -> default band 183-643; max_new 896 truncates 0.33 % of targets. MR-RATE
    records have their own band (--len-band-mr): mrrate_study_report_list_train targets + <|im_end|> p5 150 / p95 570
    (the per-sequence manifest's 150 / 566; 896 truncates 0.33 % of them too), measured the same way.
  * study records (MR-RATE mrrate_study_report_list_*: a study's sequences, one image block each): every
    volume of the study (the preferred series, no sequence dropout -- what eval.py scores) is encoded in one vision
    forward and every row of the group gets the images' blocks in prompt order (GroupVision); the collator writes one
    image_grid_thw / pixel_values row per IMAGE, as generate(num_return_sequences=G) splits them per sample.
  * stops: <|im_end|> and <|endoftext|> (stop_ids_for), pad <|endoftext|>; the model's sampling defaults are
    overridden -- plain sampling at --temperature.
  * policy-gradient forwards in train mode with gradient checkpointing (LLM + encoder, as the SFT); dropout is 0
    everywhere (LoRA injected with 0, checked at start), so train and eval mode compute the same function, and the
    gradient is taken through the distribution the samples were drawn from. Generation in eval mode with the KV cache.
  * generation: the default seq path is unchanged. --gen-mode batched combines prompts already in this step;
    input rows, layouts and embeddings are pre-expanded together, so MRoPE keeps the existing coordinate rule.
    --rollout-group-size 2/4 combines this step's prompts across training ranks on each group's leader and returns
    responses to their owners. This keeps the effective batch, sampler, LR schedule and optimizer updates unchanged.
    No stale-policy responses are reused. Batched floating-point arithmetic and RNG consumption may differ.
  * reward parse (--reward-parse strict, the default): the answer block counts only
    when every comma-separated item is an inventory label (up to case, inner spaces and a trailing period) or the block
    is exactly the no-finding phrase; an empty block, a negated ("No cardiomegaly") or unknown item, or the
    no-finding phrase next to labels scores r_set 0. The eval scorer's parse_block (lenient) fuzzy-matches: it reads
    "No cardiomegaly" as Cardiomegaly and drops unknown items, so a reward on it paid as much for those as for the
    right answer. Every step logs the share of each invalid kind (bad_*); --dump-every writes rank 0's first group
    (text, parsed set, status, reward parts) to samples.jsonl. Policy-gradient log-probs use logits / --temperature.
    --miss-penalty P (default 0 = plain set F1) makes the r_set term -P for an invalid block and
    for the no-finding answer to a study with findings: under plain set F1 both score 0 like a wrong label, so where
    the policy cannot name the findings nothing ranks against "no finding", which scores 1 on normal studies, and the
    lr-1e-5 CT + MR run drifted to it (r_set 23.49 -> 18.59, block 98.66 -> 93.90 %). r_set is logged as set F1; miss =
    the share of penalised completions.
  * --merged-sampling: generate() runs every LoRA Linear on a bf16 buffer = bf16(W + scale x B @ A) with the adapter
    skipped (MergedSampler); the frozen base weights are never written and the policy gradient runs the unmerged
    model. Decode is launch-bound (per-token time ~flat from 8 to 32 rows) and peft's extra kernels are a large part
    of it; generation vs policy-gradient log-probs agree as closely as with the unmerged sampler.
  * --graph-decode (with --merged-sampling, seq generation): generate() still runs the prompt (prefill, M-RoPE
    positions, first draw) into a StaticCache, and every later token is one replay of a CUDA graph captured per cache
    length (finetune/cube_vl/graph_decode.py): the same positions, attention mask and draw algorithm
    (torch.multinomial's), fp32 attention scores over the KV heads; launch-bound decode ~27 -> ~7-13 ms per token.
  * --llm full (default lora): every LLM weight trains (embeddings, all layers, final norm, the lm_head) as fp32
    masters at --llm-lr
    (default --lr; its own lr, not a multiple of --lr, so --lr 0 with --llm-lr > 0 trains the LLM alone),
    connectors at --lr, encoder at --encoder-lr-mult x --lr. From a LoRA SFT
    checkpoint the adapters are merged into the base weights in fp32 (W + scale x B @ A, the function the LoRA model
    computed) and removed; a train.py --llm full SFT checkpoint or this run's own latest.pt loads as is. Generation
    runs every floating LLM tensor on a bf16 buffer refilled from its fp32 master per generate() (FullSamplerAll), so
    --graph-decode works as with merged LoRA. Checkpoints carry the whole LLM (args llm "full", as a train.py --llm full checkpoint for eval.py);
    fused AdamW.
  * --lora-on-full (a LoRA GRPO on top of a full-LLM SFT): --llm lora from a train.py --llm full SFT checkpoint. Its
    whole LLM goes into the bf16 model as the frozen base (the start-up line prints the cast's largest rounding against the fp32 SFT tensors), before FRESH LoRA adapters are
    injected (--lora-r / --lora-alpha, default 16 / 32 = the LoRA SFT's; dropout 0 as always here; A drawn from --seed,
    alike on every rank, B = 0, so step 0 computes the SFT model); adapters + connectors + encoder then train as in the
    LoRA runs (encoder at --encoder-lr-mult, --freeze-encoder honoured), and merged sampling / the CUDA-graph decode
    merge the adapters into that base. Checkpoints hold the trainable tensors only and name the base in args llm_base
    = {path, size, mtime_ns, sha256} (hashed once by rank 0 at the first start; train.llm_base_record): --resume,
    --init-from-grpo and eval.py load the base from there and stop with [fatal] when it is missing or not the same file
    (size / mtime_ns), or when such a checkpoint is continued without --lora-on-full. Without the flag a --llm full SFT
    checkpoint under --llm lora still stops with [fatal].
  * data order: class-balanced by default (--class-balance 1): each epoch holds the records repeated
    in proportion to per-record weights under which every CT-RATE class is equally often in the reference set
    (ctrate_report_list_train: 7.24-45.35 % -> 19.18 % each), with the no-finding share (11.08 %) and the findings
    per prompt (3.45) kept and no study drawn more than --class-balance-cap x as often as the mean study
    (class_balance_weights); --class-balance 0 = a plain seeded permutation per epoch. Either way rank-strided and
    seeded per epoch, so --resume continues at the prompt it stopped at. MR-RATE records are raked the same way over
    the MR-RATE inventory (--class-balance-mr, default = --class-balance; a study is its study_uid), each source
    within its own records, so CT-RATE and MR-RATE keep their manifest shares of the prompts (source_weights; a
    CT-RATE-only manifest gets exactly the single-source weights). --no-finding-share-mr S rakes the
    MR-RATE no-finding share to S instead of keeping it natural (43.94 %), the class targets
    scaled so that an abnormal study keeps its natural findings count (2.02).
  * run length: --max-steps, or --epochs E -> ceil(E x steps per epoch) steps (steps per epoch = prompts // world //
    prompts per rank; run_cube_vl_grpo.sh passes --epochs 5 by default); the cosine spans the whole run.
  * checkpoints: latest.pt (+ optimizer / scheduler) every --save-every and at the end, weights-only step<N>.pt at
    every 1/10 of --max-steps; args = the SFT's (shape) + this run's + stage "grpo", so
    finetune/cube_vl/eval.py loads them like an SFT checkpoint (and picks max_new 896 from the list manifest).

  * Qwen3.5: a --backbone qwen35 SFT checkpoint
    (octo3d.build_qwen35_3d; train.py's model, LoRA targets incl. the Gated DeltaNet projections, Qwen35OctoCollator with
    its non-thinking chat) runs the same loop with --llm lora (--lora-on-full over a --llm full SFT). Its tile rule /
    raster order are layout options adopted like the others, and the collator and dataset take the SFT's --max-length
    (a study drops optional sequences until its image blocks fit, as in its SFT). Generation is generate() with the
    model's own hybrid cache (DeltaNet states + KV), or with --graph-decode (graph_decode.py: transformers' StaticCache holds
    the DeltaNet states too, at static addresses). --len-band / --len-band-mr: measure the targets with its
    tokenizer (CT-RATE 184-640, MR-RATE 155-579; 896 new tokens cut 0.32 / 0.36 %).
    --llm full: the --llm full SFT's LLM trains as fp32
    masters; generation runs on FullSamplerAll (every floating LLM tensor on a bf16 buffer = the bf16 model eval.py
    samples).

    python -m torch.distributed.run --nproc_per_node 8 -m finetune.cube_vl.grpo \\
        --init-from checkpoints/vlm_q35p_qwen35_sft/step11734.pt --output checkpoints/<run>
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from finetune.vlm.build_manifests import (ANSWER_CLOSE, ANSWER_OPEN, CTRATE_LABELS,  # noqa: E402
                                          MRRATE_NO_FINDING, NO_FINDING, _mrrate_label_sets, mrrate_labels_path)
from finetune.vlm.score_findings_list import parse_block  # noqa: E402
from finetune.cube_vl import train as T  # noqa: E402
from finetune.cube_vl.dataset import OctoVolumeDataset  # noqa: E402
from finetune.cube_vl.rewards import r_len, r_set, reference_set  # noqa: E402
from finetune.cube_vl.sampling import (RolloutGroup, encode_prompts, image_layouts, image_maps,  # noqa: E402
                                        sample_encoded)
from cube.vlm import cube_vl as octo3d  # noqa: E402

#: model shape, read from the SFT checkpoint (None here = adopt; an explicit value must agree)
SHAPE_ARGS = ("backbone", "model_id", "encoder_ckpt", "attn", "max_tiles", "lora_r", "lora_alpha",
              "grid_merge", "no_thumbnail", "keep_all_cells", "tile_rule", "raster")
#: SHAPE_ARGS that train.py gained later (its vision layout options, train.LAYOUT_ARGS): a checkpoint without the key
#: was trained with this value
LAYOUT_DEFAULTS = {k: v for k, v in T.LAYOUT_ARGS if k != "max_tiles"}
GEN_KEYS = tuple(k for k in T.MODEL_KEYS["qwen35"] if k != "labels")
#: what a checkpoint stores: the SFT's trainable tensors (train.py's connectors, LoRA) + the encoder, always
SAVE_TAGS = T.CONNECTOR_TAGS + ("lora_", "octo3d.encoder.")
#: --lora-on-full: r / alpha of the fresh adapters unless --lora-r / --lora-alpha (= the LoRA SFT's, train.py defaults)
LOF_LORA = (16, 32)
#: answer-block status: only VALID_STATUS carries a reward; every BAD_STATUS kind is logged per step as bad_<kind>
VALID_STATUS = ("ok", "none")
BAD_STATUS = ("missing", "malformed", "empty_block", "negated", "unknown", "mixed")
_NEGATION = ("no ", "not ", "without ", "absence of ", "absent ", "negative for ", "free of ")


def _norm_item(s: str) -> str:
    return " ".join(s.split()).rstrip(".").strip().lower()


def parse_answer_strict(text: str, canon: dict[str, str], no_finding: str) -> tuple[set[str], str]:
    """The <answer> block as the reward reads it -> (labels, status): "ok" = every comma-separated item is an
    inventory label (up to case, inner spaces and a trailing period), "none" = exactly the no-finding phrase;
    otherwise missing / malformed (tag count) / empty_block / negated / unknown / mixed (no-finding next to labels)."""
    if ANSWER_OPEN not in text and ANSWER_CLOSE not in text:
        return set(), "missing"
    if text.count(ANSWER_OPEN) != 1 or text.count(ANSWER_CLOSE) != 1:
        return set(), "malformed"
    a, b = text.index(ANSWER_OPEN) + len(ANSWER_OPEN), text.index(ANSWER_CLOSE)
    if b < a:
        return set(), "malformed"
    items = [k for k in (_norm_item(p) for p in text[a:b].split(",")) if k]
    if not items:
        return set(), "empty_block"
    nf = no_finding.lower()
    if items == [nf]:
        return set(), "none"
    out = set()
    for k in items:
        if k == nf:
            return set(), "mixed"
        if k not in canon:
            return set(), "negated" if k.startswith(_NEGATION) else "unknown"
        out.add(canon[k])
    return out, "ok"


def reward_strict(text: str, ref: set[str], canon: dict[str, str], no_finding: str) -> tuple[float, set[str], str]:
    """Set F1 against the reference, 0 for an invalid block -> (r_set, stated labels, status)."""
    got, status = parse_answer_strict(text, canon, no_finding)
    if status not in VALID_STATUS:
        return 0.0, got, status
    if not got and not ref:
        return 1.0, got, status
    return 2 * len(got & ref) / (len(got) + len(ref)), got, status


def miss_penalty(status: str, ref: set[str], p: float) -> float:
    """--miss-penalty: p for an invalid answer block and for the no-finding answer ("none") to a study with findings,
    else 0 (subtracted from r_set in the reward; strict parse only)."""
    return p if p > 0.0 and (status not in VALID_STATUS or (status == "none" and ref)) else 0.0


def reference_strict(gold: str, canon: dict[str, str], no_finding: str) -> set[str]:
    """The reference set from the target's own answer block; a target the strict parse rejects is a data error."""
    got, status = parse_answer_strict(gold, canon, no_finding)
    if status not in VALID_STATUS:
        raise ValueError(f"reference answer block is {status!r}: ...{gold[-160:]!r}")
    return got


def reward_lenient(text: str, ref: set[str], canon: dict[str, str], no_finding: str) -> tuple[float, set[str], str]:
    """The lenient reward: rewards.r_set on the eval scorer's fuzzy parse_block."""
    got, status = parse_block(text, canon, no_finding)
    return r_set(text, ref, canon, no_finding), got, ("none" if status == "empty" else status)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init-from", default="", help="the SFT checkpoint (finetune/cube_vl/train.py, stage sft)")
    p.add_argument("--init-from-grpo", action="store_true",
                   help="--init-from may be a finished GRPO checkpoint (stage grpo): its weights, the model shape of the "
                        "SFT it started from (its sft_args); optimizer, schedule and data order start fresh (to train "
                        "on, e.g., with another --class-balance); off = SFT checkpoints only, as before")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="continue <output>/latest.pt (this run's own state)")
    p.add_argument("--manifests", nargs="+", default=["finetune/vlm/data_meta/ctrate_report_list_train.jsonl"])
    p.add_argument("--manifest-weights", nargs="+", type=float, default=None)
    p.add_argument("--meta-dropout", type=float, default=0.0,
                   help="0 = every prompt with its metadata block, as eval.py scores (the SFT drew 0.5)")
    p.add_argument("--class-balance", type=float, default=1.0,
                   help="1 (default) = every CT-RATE class equally often among the prompts' reference sets (no-finding "
                        "share and findings per prompt kept); 0 < x < 1 = class shares proportional to natural^(1 - x); "
                        "0 = prompts in manifest proportion. Each source over its own records and labels, keeping its "
                        "share of the prompts")
    p.add_argument("--class-balance-mr", type=float, default=None,
                   help="the same for the MR-RATE records over the MR-RATE inventory (default: --class-balance). On "
                        "mrrate_study_report_list_train 1 cannot be reached under the default cap (the rarest of the "
                        "37 classes, 0.18 %%, would need 17x): the raking stops where the cap holds it and warns; 0.5 "
                        "(28 sweeps) and 0.7 (87) are reached exactly")
    p.add_argument("--no-finding-share-mr", type=float, default=None,
                   help="with MR-RATE class balance: the no-finding studies' share of the MR-RATE prompts (default: "
                        "natural, 43.94 %% on mrrate_study_report_list_train). The class targets "
                        "are scaled so that an abnormal study keeps its natural findings count, so the findings per "
                        "prompt rise as the no-finding share falls")
    p.add_argument("--class-balance-cap", type=float, default=10.0,
                   help="no study (its reconstructions / sequences together) drawn more than this many times as often "
                        "as the mean study")
    # shape: None = from the checkpoint
    p.add_argument("--backbone", default=None)
    p.add_argument("--model-id", default=None)
    p.add_argument("--encoder-ckpt", default=None, help="only builds the architecture; the SFT encoder overwrites it")
    p.add_argument("--attn", default=None)
    p.add_argument("--max-tiles", type=int, default=None)
    p.add_argument("--lora-r", type=int, default=None, help="--lora-on-full: of the fresh adapters (default 16)")
    p.add_argument("--lora-alpha", type=int, default=None, help="--lora-on-full: of the fresh adapters (default 32)")
    # train.py's vision layout options, also from the checkpoint (a flag = an explicit value that must agree)
    p.add_argument("--grid-merge", type=int, choices=(1, 2), default=None)
    p.add_argument("--no-thumbnail", action="store_const", const=True, default=None)
    p.add_argument("--keep-all-cells", action="store_const", const=True, default=None)
    p.add_argument("--tile-rule", default=None, help="the SFT's (round / ceil)")
    p.add_argument("--raster", default=None, help="the SFT's image-token order (sra / sar)")
    # train.py's throughput option, not a layout one: never a conflict with the checkpoint
    p.add_argument("--thumb-from-tile", action="store_const", const=True, default=None,
                   help="a 1-tile layout's Q-Former reads that tile's encoder tokens instead of encoding the same "
                        "crop again (cube/vlm/cube_vl.py; no parameter, the same outputs): on with the flag even when the SFT "
                        "ran without it; absent = the SFT checkpoint's setting")
    # what trains
    p.add_argument("--llm", choices=("lora", "full"), default="lora",
                   help="lora: the SFT's LoRA adapters train; full: every LLM weight (LoRA merged in first)")
    p.add_argument("--llm-lr", type=float, default=None, help="--llm full: lr of the LLM weights (default --lr)")
    p.add_argument("--lora-on-full", action="store_true",
                   help="--llm lora from a train.py --llm full SFT checkpoint: its whole LLM is the frozen bf16 base, "
                        "FRESH LoRA adapters (B = 0: step 0 = the SFT model) train with the connectors and the encoder; "
                        "checkpoints hold those only and name the base file (args llm_base), which --resume and eval.py "
                        "load (and refuse when it is missing or changed)")
    p.add_argument("--freeze-encoder", action="store_true", help="LoRA + connectors only (the encoder is still saved)")
    p.add_argument("--encoder-lr-mult", type=float, default=None, help="default: the SFT's (0.1)")
    p.add_argument("--lora-lr", type=float, default=None,
                   help="--llm lora: the LoRA adapters' own lr (default --lr, shared with the connectors). The fresh "
                        "adapters of --lora-on-full moved the LLM 1/3 as far as the LoRA SFT's adapters at the same "
                        "--lr 1e-6, and lr 1e-5 for every group drifted within ~1k steps")
    # GRPO
    p.add_argument("--group-size", type=int, default=8, help="completions sampled per prompt")
    p.add_argument("--prompts-per-step", type=int, default=1, help="prompts per rank per step")
    p.add_argument("--gen-mode", choices=("seq", "batched"), default="seq",
                   help="batch only prompts already assigned to this optimizer step; does not increase training batch")
    p.add_argument("--rollout-group-size", type=int, default=1,
                   help="1 = each rank generates locally; 2/4 = coalesce current-step prompts across that many ranks "
                        "on their leader, keeping training ownership and effective batch unchanged; benchmark first")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--merged-sampling", action="store_true",
                   help="generate with the LoRA merged into a bf16 copy of the adapted base weights (faster decode); "
                        "the policy gradient always runs the unmerged model")
    p.add_argument("--graph-decode", action="store_true",
                   help="with --merged-sampling and --gen-mode seq: every token after the first is drawn by a captured "
                        "CUDA graph (finetune/cube_vl/graph_decode.py); same prefill, positions and distribution")
    p.add_argument("--graph-max-graphs", type=int, default=4,
                   help="CUDA graphs (one per cache length, 512-token buckets) kept per rank, the least recently used "
                        "evicted beyond it. MR-RATE study prompts span 5+ cache lengths: at 4 they were evicted ~8-15 "
                        "times per 1,000 steps (CT-RATE alone ~1) and the CUDA illegal-address errors seen "
                        "came from the replay loop of such runs; 8 keeps every length (KV cache ~1.18 MB x length each)")
    p.add_argument("--max-new-tokens", type=int, default=896,
                   help="a completion cut before </answer> scores r_set = 0 and would teach shorter reports; the "
                        "targets (Qwen3 tokens incl. <|im_end|>) are p99 806 / p99.5 861 / max 1,398: 896 cuts 0.33 %%")
    p.add_argument("--w-set", type=float, default=2.0)
    p.add_argument("--miss-penalty", type=float, default=0.0,
                   help="r_set term = -P for an invalid answer block and for the no-finding answer to a study with "
                        "findings (default 0 = plain set F1, where both score 0 like a wrong label); "
                        "--reward-parse strict only")
    p.add_argument("--kl-coef", type=float, default=0.0,
                   help="beta of the reference KL in the reward: r - beta x KL per completion, KL = the mean over its "
                        "tokens of the k1 estimate log pi - log pi_ref (default 0 = no KL)")
    p.add_argument("--kl-ref", default="",
                   help="the frozen reference for --kl-coef (default: --init-from); an SFT checkpoint, or a GRPO one "
                        "with --init-from-grpo")
    p.add_argument("--reward-parse", choices=("strict", "lenient"), default="strict",
                   help="strict: exact inventory labels or the no-finding phrase, anything else r_set 0; lenient: the "
                        "eval scorer's fuzzy parse")
    p.add_argument("--dump-every", type=int, default=50,
                   help="every N steps rank 0 appends its first group's completions with parse + reward to "
                        "samples.jsonl (0 = off)")
    p.add_argument("--len-band", type=int, nargs=2, default=(183, 643),
                   help="zero length penalty inside = the targets' p5..p95 in Qwen3 tokens incl. the stop token "
                        "(ctrate_report_list_train; every source but MR-RATE)")
    p.add_argument("--len-band-mr", type=int, nargs=2, default=(150, 570),
                   help="the MR-RATE records' band: mrrate_study_report_list_train targets p5 / p95, measured as "
                        "--len-band's")
    p.add_argument("--len-slack", type=int, default=240, help="tokens over which the penalty ramps to -1")
    p.add_argument("--adv-eps", type=float, default=1e-4)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--epochs", type=float, default=None,
                   help="run length in epochs of the prompt set: ceil(epochs x steps per epoch) steps, which depends "
                        "on the world size; overrides --max-steps")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--pg-microbatch", type=int, default=0, help="completions per policy-gradient forward; 0 = G")
    p.add_argument("--save-every", type=int, default=100, help="latest.pt (+ optimizer)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--min-block-rate", type=float, default=0.05,
                   help="abort if fewer first-step completions carry a well-formed answer block (0: wiring tests)")
    p.add_argument("--max-skipped-steps", type=int, default=50)
    p.add_argument("--logprob-check", type=int, default=0,
                   help="first N steps: compare each sampled token's log-prob at generation (KV cache, eval mode) "
                        "with the policy-gradient forward's (full sequence, padded batch, train mode)")
    p.add_argument("--device", default="cuda", help="cuda | cpu (tests)")
    p.add_argument("--use-wandb", action="store_true")
    p.add_argument("--wandb-project", default="woohyeon_med3d")
    p.add_argument("--wandb-entity", default="woohye0n-seoul-national-university")
    p.add_argument("--wandb-run-name", default="", help="default: the output directory's name")
    p.add_argument("--wandb-run-id", default="")
    return p.parse_args(argv)


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16)


def all_sum(x: torch.Tensor, world: int) -> torch.Tensor:
    if world > 1:
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


# --------------------------------------------------------------------------------------------------- model
def load_blob(path) -> dict:
    blob = T.load_ckpt(path)
    if not isinstance(blob, dict) or "trainable" not in blob or not blob.get("args"):
        raise SystemExit(f"[fatal] {path} is not a finetune.cube_vl train / grpo checkpoint (trainable + args)")
    return blob


def adopt_shape(args, cargs: dict, skip=()) -> None:
    """Fill every shape arg (but `skip`) from the checkpoint's args; abort on an explicit disagreement. thumb_from_tile
    (throughput only) is the flag's, else the checkpoint's (absent: off)."""
    def same(k, a, b):
        if k in ("model_id", "encoder_ckpt"):                          # relative in one place, absolute in another
            return (REPO / str(a)).resolve() == (REPO / str(b)).resolve()
        return str(a) == str(b)

    for k in SHAPE_ARGS:
        if k in skip:
            continue
        mine, theirs = getattr(args, k), cargs.get(k)
        theirs = str(theirs) if isinstance(theirs, Path) else theirs
        if theirs is None and k in LAYOUT_DEFAULTS:                     # the checkpoint predates the option
            theirs = LAYOUT_DEFAULTS[k]
        if mine is None:
            setattr(args, k, theirs)
        elif theirs is not None and not same(k, mine, theirs):
            raise SystemExit(f"[fatal] --{k.replace('_', '-')}={mine!r} but the checkpoint was trained with {theirs!r}")
    if args.thumb_from_tile is None:                                    # no parameter: any value loads, no conflict
        args.thumb_from_tile = cargs.get("thumb_from_tile") or False
    args.backbone = args.backbone or "qwen35"
    if args.backbone not in T.QWEN_BACKBONES:
        raise SystemExit(f"[fatal] backbone {args.backbone}: this GRPO drives the Qwen3.5 path only")
    args.grid_merge, args.no_thumbnail = int(args.grid_merge), bool(args.no_thumbnail)
    args.keep_all_cells, args.thumb_from_tile = bool(args.keep_all_cells), bool(args.thumb_from_tile)
    if args.thumb_from_tile and args.no_thumbnail:
        raise SystemExit("[fatal] --thumb-from-tile: the checkpoint was trained without a thumbnail")
    if args.encoder_lr_mult is None:
        args.encoder_lr_mult = float(cargs.get("encoder_lr_mult", 0.1))


def lora_on_full_shape(args, own: dict) -> None:
    """--lora-on-full: r / alpha of the adapters -- the run's own (own = a --lora-on-full checkpoint's args, on --resume
    / --init-from-grpo; an explicit value must agree), else --lora-r / --lora-alpha, else LOF_LORA. Never the SFT's
    args: a --llm full SFT trained no adapters (its lora_r / lora_alpha are train.py's unused defaults)."""
    for k, default in zip(("lora_r", "lora_alpha"), LOF_LORA):
        mine, theirs = getattr(args, k), own.get(k)
        if mine is None:
            setattr(args, k, int(theirs) if theirs is not None else default)
        elif theirs is not None and int(mine) != int(theirs):
            raise SystemExit(f"[fatal] --{k.replace('_', '-')}={mine}, but the run's adapters have {theirs}")


def llm_base_of(args, src: str, base, resume: bool, main_proc: bool) -> dict:
    """--lora-on-full: the record of the frozen LLM's file (args llm_base, train.llm_base_record). A fresh start: the
    --init-from SFT checkpoint itself, hashed once by rank 0 (the other ranks record no sha256; only rank 0 saves);
    --resume / --init-from-grpo: the file the run recorded, which must still be that file (train.check_llm_base), and on
    --resume an --init-from (run_cube_vl_grpo.sh passes SFT_CKPT every time) must name it too."""
    if base is None:
        return T.llm_base_record(src, T.file_sha256(src) if main_proc else None)
    path = T.check_llm_base(base, src)
    if resume and args.init_from and os.path.realpath(args.init_from) != os.path.realpath(path):
        raise SystemExit(f"[fatal] --resume: {src} was trained over the LLM of {path}, but --init-from names "
                         f"{args.init_from}")
    return dict(base)


def dataset_kw(args) -> dict:
    """OctoVolumeDataset kwargs of the adopted layout (train.layout_options): the SFT's layouts (study records: every
    sequence, preferred series, as eval.py scores)."""
    return dict(max_tiles=int(args.max_tiles), **T.layout_options(args))


def len_band(args, rec) -> tuple:
    """The length band of a record's completions: its source's targets' p5..p95 (MR-RATE: --len-band-mr, else
    --len-band, as the reward vocabulary is MR-RATE's or CT-RATE's)."""
    return tuple(args.len_band_mr) if rec.get("source") == "mr-rate" else tuple(args.len_band)


def assert_no_dropout(model) -> None:
    """Train-mode forwards must compute the eval-mode function (the samples come from eval mode)."""
    bad = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Dropout) and m.p > 0:
            bad.append(f"{n} (Dropout {m.p})")
        elif isinstance(m, nn.MultiheadAttention) and m.dropout > 0:
            bad.append(f"{n} (MultiheadAttention dropout {m.dropout})")
        elif float(getattr(m, "drop_prob", 0.0) or 0.0) > 0:
            bad.append(f"{n} (drop path {m.drop_prob})")
    if float(getattr(model.config.get_text_config(), "attention_dropout", 0.0) or 0.0) > 0:
        bad.append("text attention_dropout")
    if bad:
        raise SystemExit(f"[fatal] stochastic modules would make train-mode log-probs differ from sampling: {bad[:5]}")


def build(args, device, main_proc: bool):
    """-> (model, processor, param groups, init blob, resume blob or None)."""
    if args.lora_on_full and args.llm != "lora":
        raise SystemExit("[fatal] --lora-on-full trains LoRA adapters over a full SFT's LLM: --llm lora, not --llm full")
    latest = args.output / "latest.pt"
    resume = load_blob(latest) if (args.resume and latest.exists()) else None
    if args.resume and resume is None and main_proc:
        print(f"[grpo] --resume: no {latest}, starting from --init-from", flush=True)
    src = args.init_from if resume is None else str(latest)
    if not src:
        raise SystemExit("[fatal] give --init-from (an SFT checkpoint) or --resume with an existing latest.pt")
    blob = resume or load_blob(src)
    if resume is not None:                                              # the data order must continue, not change
        def order(a):                       # (a run before --class-balance-mr: = cb; before --no-finding-share-mr: None)
            cb, cbm = float(a.get("class_balance", 0.0) or 0.0), class_balance_mr(a)
            return (cb, cbm, (float(a.get("class_balance_cap", 10.0)) if (cb or cbm) else None),
                    a.get("no_finding_share_mr"))
        if order(blob["args"]) != order(vars(args)):
            raise SystemExit(f"[fatal] --resume with (class balance, MR-RATE class balance, cap, MR-RATE no-finding "
                             f"share) {order(vars(args))}, but {latest} was drawn with {order(blob['args'])}")
        if int(blob["args"].get("prompts_per_step", 1)) != args.prompts_per_step:
            raise SystemExit("[fatal] changing prompts-per-step on resume would change the data offset and effective "
                             "batch; use gen-mode / rollout-group-size to change only generation execution")
        if float(blob["args"].get("miss_penalty", 0.0) or 0.0) != args.miss_penalty:
            raise SystemExit(f"[fatal] --resume with --miss-penalty {args.miss_penalty}, but {latest} was trained with "
                             f"{float(blob['args'].get('miss_penalty', 0.0) or 0.0)} (another reward)")
        old_kl = (float(blob["args"].get("kl_coef", 0.0) or 0.0), blob["args"].get("kl_ref") or "")
        if old_kl != (args.kl_coef, args.kl_ref):
            raise SystemExit(f"[fatal] --resume with --kl-coef {args.kl_coef} / --kl-ref {args.kl_ref!r}, but {latest} "
                             f"was trained with {old_kl[0]} / {old_kl[1]!r} (another reward)")
        if blob["args"].get("lora_lr") != args.lora_lr:                 # the optimizer state keeps its group lrs
            raise SystemExit(f"[fatal] --resume with --lora-lr {args.lora_lr}, but {latest} was trained with "
                             f"{blob['args'].get('lora_lr')}")
    base = blob["args"].get("llm_base")                                 # a --lora-on-full run's checkpoint: its LLM
    if base and not args.lora_on_full:
        raise SystemExit(f"[fatal] {src} holds LoRA adapters trained over the LLM of {base.get('path')} (a "
                         f"--lora-on-full run): continue it with --lora-on-full (without, they would sit on the model "
                         f"id's own LLM)")
    if args.lora_on_full and resume is not None and not base:
        raise SystemExit(f"[fatal] --resume --lora-on-full, but {latest} was trained without --lora-on-full")
    cargs = dict(blob["args"].get("sft_args") or blob["args"]) if resume else dict(blob["args"])
    if resume is None and args.init_from_grpo and cargs.get("stage") == "grpo":
        if not cargs.get("sft_args"):
            raise SystemExit(f"[fatal] {src} is a GRPO checkpoint without its sft_args")
        if cargs.get("llm", "lora") != args.llm:
            raise SystemExit(f"[fatal] {src} trained --llm {cargs.get('llm', 'lora')}, this run --llm {args.llm}")
        if main_proc:
            print(f"[grpo] init-from a GRPO checkpoint (step {blob.get('step')}, class balance "
                  f"{cargs.get('class_balance')}): weights only, fresh optimizer / schedule / data order", flush=True)
        cargs = dict(cargs["sft_args"])
    if resume is None and cargs.get("stage") != "sft":
        raise SystemExit(f"[fatal] {src} is stage {cargs.get('stage')!r}; GRPO continues an SFT checkpoint")
    if resume is not None and blob["args"].get("llm", "lora") != args.llm:
        raise SystemExit(f"[fatal] --resume with --llm {args.llm}, but {latest} trained --llm "
                         f"{blob['args'].get('llm', 'lora')}")
    sd = blob["trainable"]
    src_llm = any(k.startswith(T.LLM_PREFIXES) and "lora_" not in k for k in sd)   # whole LLM in the checkpoint
    if args.llm == "lora" and src_llm and not args.lora_on_full:
        raise SystemExit(f"[fatal] {src} holds the whole LLM (a --llm full checkpoint): run with --llm full, or with "
                         f"--lora-on-full (fresh LoRA adapters over that LLM as their frozen base)")
    if args.lora_on_full and not (base or src_llm):
        raise SystemExit(f"[fatal] --lora-on-full: {src} holds no LLM weights (a LoRA SFT checkpoint: drop the flag)")
    fresh = args.lora_on_full and not base                              # --lora-on-full adapters start here (B = 0)
    if args.lora_on_full:
        lora_on_full_shape(args, blob["args"] if base else {})
    adopt_shape(args, cargs, skip=("lora_r", "lora_alpha") if args.lora_on_full else ())
    if args.lora_on_full:                                               # the base file checked before any load
        args.llm_base = llm_base_of(args, src, base, resume is not None, main_proc)
    if args.llm_lr is None:
        args.llm_lr = args.lr
    enc = args.encoder_ckpt if os.path.isabs(str(args.encoder_ckpt)) else str(REPO / str(args.encoder_ckpt))
    model, processor = T.BUILD[args.backbone](args.model_id, encoder_ckpt=enc, dtype=torch.bfloat16,
                                              attn_implementation=args.attn, grad_checkpointing=True,
                                              **T.vision_kw(args))              # the adopted layout options
    # backbone: train.lora_targets picks its LoRA targets (qwen35: LORA_TARGETS + the DeltaNet ones)
    lora_ns = SimpleNamespace(stage="sft", lora_r=int(args.lora_r), lora_alpha=int(args.lora_alpha), lora_dropout=0.0,
                              encoder_lr_mult=args.encoder_lr_mult, backbone=args.backbone)
    full_ns = SimpleNamespace(stage="sft", llm="full", llm_lr=args.llm_lr, encoder_lr_mult=args.encoder_lr_mult)
    n_merged, base_rep = 0, None
    if args.lora_on_full:
        # the base LLM into the bf16 model while no adapter exists (an adapted Linear's weight then moves under
        # .base_layer): the SFT checkpoint's own on a fresh start, the recorded file's on --resume / --init-from-grpo
        base_rep = T.load_llm_base(model, sd if fresh else T.load_ckpt(args.llm_base["path"])["trainable"],
                                   report=main_proc)
        sd = {k: v for k, v in sd.items() if not (k.startswith(T.LLM_PREFIXES) and "lora_" not in k)}
        with torch.random.fork_rng(devices=[]):                         # fresh lora_A from --seed, alike on every
            torch.manual_seed(args.seed)                                # rank (no DDP broadcast here; replica_spread)
            groups = T.setup(lora_ns, model)                            # connectors / LoRA / encoder -> fp32
    else:
        # fp32 masters are cast BEFORE loading (a bf16 cast first would round the fp32 SFT weights)
        groups = T.setup(full_ns if src_llm else lora_ns, model)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise SystemExit(f"[fatal] {len(unexpected)} checkpoint tensors this model lacks, e.g. {unexpected[:3]}")
    names = dict(model.named_parameters())
    full_llm = src_llm and not args.lora_on_full                        # the checkpoint's LLM trains (--llm full)
    need = [n for n in names if any(t in n for t in SAVE_TAGS if not (fresh and t == "lora_"))
            or (full_llm and n.startswith(T.LLM_PREFIXES))]
    lacking = [n for n in need if n not in sd]
    if lacking:
        raise SystemExit(f"[fatal] {src} lacks {len(lacking)} tensors GRPO needs (connectors / LoRA / SFT encoder"
                         f"{' / LLM' if full_llm else ''}), e.g. {lacking[:3]} -- an align checkpoint, or an SFT run "
                         f"that did not train the encoder")
    if args.llm == "full" and not src_llm:                              # LoRA SFT -> one fp32 LLM, then all of it
        n_merged = merge_lora_(model)
        groups = T.setup(full_ns, model)
    if args.freeze_encoder:
        for p in T.octo3d_module(model).encoder.parameters():
            p.requires_grad_(False)                                      # stays fp32: saved exactly as loaded
        groups = [g for g in groups if g["name"] != "encoder"]
    if args.lora_lr is not None:                                        # train.group_lr reads a group's own "lr"
        if args.llm != "lora" or args.lora_lr <= 0:
            raise SystemExit(f"[fatal] --lora-lr {args.lora_lr}: --llm lora only, > 0")
        for g in groups:
            if g["name"] == "lora":
                g["lr"] = float(args.lora_lr)
    assert_no_dropout(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:          # Qwen3.5 reads text_config.use_cache (as
        model.config.text_config.use_cache = False                       # train.py); generate() passes use_cache=True
    model.to(device)
    if main_proc:
        n_tr = {g["name"]: sum(p.numel() for p in g["params"]) for g in groups}
        if args.lora_on_full:                                           # the base (and fresh adapters) came apart
            missing = [k for k in missing if not k.startswith(T.LLM_PREFIXES)]
        print(f"[grpo] {'resume' if resume else 'init-from'} {src}: {len(sd)} tensors (missing frozen "
              f"{len(missing)}), trainable {n_tr}, dtypes {sorted({str(p.dtype) for g in groups for p in g['params']})}"
              f", encoder {'frozen' if args.freeze_encoder else f'x{args.encoder_lr_mult} lr'}, llm {args.llm}"
              f"{f' (lr {args.llm_lr:g}; {n_merged} LoRA Linears merged into fp32 weights)' if args.llm == 'full' else ''}",
              flush=True)
        if args.lora_on_full:
            b, r = args.llm_base, base_rep
            ad = "fresh LoRA adapters" if fresh else "the run's LoRA adapters"
            print(f"[grpo] --lora-on-full: LLM base {b['path']} ({b['size']:,} B, sha256 {b['sha256']}): "
                  f"{r['tensors']} tensors -> the frozen bf16 base (cast rounding vs its fp32: max abs "
                  f"{r['max_abs_rounding']:.3g} in {r['max_abs_rounding_at']}, max relative {r['max_rel_rounding']:.3g})"
                  f"; {ad} r {args.lora_r} / alpha {args.lora_alpha}"
                  f"{' (B = 0: step 0 computes the SFT model)' if fresh else ''}", flush=True)
        own = " + this run's --thumb-from-tile" if args.thumb_from_tile and not cargs.get("thumb_from_tile") else ""
        print(f"[grpo] vision layout (the SFT's{own}): {T.layout_line(args)}", flush=True)
    return model, processor, groups, cargs, resume


@torch.no_grad()
def merge_lora_(model) -> int:
    """Fold every LoRA adapter of the language model into its base weight as fp32 W + scale x B @ A (the function the
    LoRA model computed) and put the plain base Linear back in its place -> number of Linears merged."""
    from peft.tuners.lora import Linear as LoraLinear
    lm = model.model.language_model
    n = 0
    for name, m in list(lm.named_modules()):
        if not isinstance(m, LoraLinear):
            continue
        (a,) = m.active_adapters
        if m.use_dora.get(a) or m.fan_in_fan_out or getattr(m, "lora_bias", {}).get(a):
            raise SystemExit(f"[fatal] merge: {name} is DoRA / fan_in_fan_out / bias LoRA")
        base = m.base_layer
        base.weight.data = (base.weight.float()
                            + (m.lora_B[a].weight.float() @ m.lora_A[a].weight.float()) * m.scaling[a])
        parent, _, child = name.rpartition(".")
        setattr(lm.get_submodule(parent) if parent else lm, child, base)
        n += 1
    left = [k for k in model.state_dict() if "lora_" in k]
    if not n or left:
        raise SystemExit(f"[fatal] merge: {n} LoRA Linears merged, {len(left)} lora_ tensors left (e.g. {left[:2]})")
    return n


class GroupVision:
    """octo3d's forward replaced by a replay: encode() computes the current volume's embeddings (with or without
    grad) and every image block of the next forward / generate gets them (the rows of a group share one volume). A
    study item's volumes are encoded together and kept as one tensor (their blocks concatenated in prompt order,
    `sizes` = tokens per image); each row of the group gets all of its image blocks, row after row."""

    def __init__(self, model):
        self.model = model
        self.vis = T.octo3d_module(model)
        self._orig = self.vis.forward
        self.emb, self.sizes = None, None
        self.vis.forward = self._forward

    def _forward(self, volumes, g2w, layouts):
        if self.emb is None:
            raise RuntimeError("GroupVision: no volume encoded")
        if isinstance(self.emb, list):
            if len(self.emb) != len(layouts):
                raise RuntimeError("GroupVision: replay rows do not match volume layouts")
            return self.emb
        if self.sizes is None:
            return [self.emb] * len(layouts)
        k, rest = divmod(len(layouts), len(self.sizes))                 # a study: its images per row, prompt order
        if rest or [lay.num_tokens for lay in layouts] != self.sizes * k:
            raise RuntimeError("GroupVision: the study's image blocks do not match the rows' layouts")
        return list(self.emb.split(self.sizes)) * k

    def replay(self, embeddings, g2w, layouts):
        """Pre-expanded prompt-major features and layouts for a multi-prompt generation call (one entry per image
        block, row after row: a study prompt's rows carry several)."""
        if not embeddings or len(embeddings) != len(layouts) or len(g2w) != len(layouts):
            raise ValueError("replay features, maps and layouts must have the same nonzero length")
        if any(e.shape[0] != lay.num_tokens for e, lay in zip(embeddings, layouts)):
            raise ValueError("replay image features do not match their own layouts")
        self.emb, self.sizes = embeddings, None
        # _forward only replays embeddings; no raw volume is consumed on this path.
        octo3d.set_volume_context(self.model, embeddings[0].new_empty(0), g2w, layouts)

    def encode(self, item, device, grad: bool) -> torch.Tensor:
        """-> the item's image embeddings [image tokens, hidden] (a study: its images' blocks concatenated)."""
        lays = item["layout"]
        if isinstance(lays, (list, tuple)):                             # study record: [n, 1, D, H, W] already
            vol = item["volume"].to(device)
            with torch.set_grad_enabled(grad), autocast(device):
                out = self._orig(vol, list(item["g2w"]), list(lays))
                emb = torch.cat(out)
            sizes = [lay.num_tokens for lay in lays]
            if [e.shape[0] for e in out] != sizes:
                raise RuntimeError(f"vision gave {[e.shape[0] for e in out]} tokens, layouts expect {sizes}")
            self.emb, self._vol, self.sizes = emb, vol, sizes
            return emb
        vol = item["volume"].unsqueeze(0).to(device)                    # [1, 1, D, H, W] bf16, as the collator
        with torch.set_grad_enabled(grad), autocast(device):
            emb = self._orig(vol, [item["g2w"]], [item["layout"]])[0]
        if emb.shape[0] != item["layout"].num_tokens:
            raise RuntimeError(f"vision gave {emb.shape[0]} tokens, layout expects {item['layout'].num_tokens}")
        self.emb, self._vol, self.sizes = emb, vol, None
        return emb

    def rows(self, item, n: int) -> None:
        """Volume context for a forward over n rows of this volume (get_rope_index reads one layout per image block,
        row after row: a study's layouts n times over)."""
        octo3d.set_volume_context(self.model, self._vol, image_maps(item["layout"], item["g2w"]) * n,
                                  image_layouts(item["layout"]) * n)


class MergedSampler:
    """Context for generate(): every LoRA Linear runs its base layer on a bf16 buffer holding bf16(W + scale x B @ A)
    (fp32 math) with the adapter skipped; on exit the base tensors and the adapters come back. The frozen base
    weights are never written (peft's in-place merge / unmerge in bf16 would round them at every step)."""

    def __init__(self, model):
        from peft.tuners.lora import Linear as LoraLinear
        self.layers = [m for m in model.modules() if isinstance(m, LoraLinear)]
        if not self.layers:
            raise SystemExit("[fatal] --merged-sampling: no LoRA Linear in the model")
        for m in self.layers:                                           # plain LoRA only: W + scale x B @ A
            (name,) = m.active_adapters
            if m.use_dora.get(name) or m.fan_in_fan_out or getattr(m, "lora_bias", {}).get(name):
                raise SystemExit(f"[fatal] --merged-sampling: {type(m).__name__} with DoRA / fan_in_fan_out / bias")
        self.bufs, self.orig = None, None

    @torch.no_grad()
    def __enter__(self):
        if self.bufs is None:                                           # one bf16 copy of the adapted weights
            self.bufs = [torch.empty_like(m.base_layer.weight) for m in self.layers]
        self.orig = []
        with torch.autocast(self.bufs[0].device.type, enabled=False):  # fp32 B @ A inside a caller's autocast too
            for m, buf in zip(self.layers, self.bufs):
                (name,) = m.active_adapters
                w = m.base_layer.weight
                buf.copy_(w.float() + (m.lora_B[name].weight.float() @ m.lora_A[name].weight.float()) * m.scaling[name])
                self.orig.append(w.data)
                w.data = buf
                m._disable_adapters = True                              # not enable_adapters(False): that also
        return self                                                     # flips the LoRA params' requires_grad

    @torch.no_grad()
    def __exit__(self, *exc):
        for m, orig in zip(self.layers, self.orig):
            m.base_layer.weight.data = orig
            m._disable_adapters = False
        self.orig = None
        return False


class FullSamplerAll:
    """--llm full: context for generate() in which EVERY floating tensor of the language model (embeddings = the tied
    lm_head, norms, Linears, the Gated DeltaNet's conv1d / A_log / dt_bias; an untied lm_head too) runs on a bf16 buffer
    refilled from its fp32 master: the bf16 model eval.py samples (and the frozen base of the --lora-on-full runs).
    Qwen3.5's norms and DeltaNet gates compute in fp32 internally either way. The policy-gradient pass keeps
    the fp32 masters under autocast, so its embeddings and norm weights differ from the sampler's by bf16 rounding
    (--logprob-check measures it). The buffers keep their addresses, so CUDA graphs captured on them stay valid; on exit
    the masters come back."""

    def __init__(self, model):
        lm = model.model.language_model
        self.params = [p for p in lm.parameters() if p.is_floating_point()]
        head = model.get_output_embeddings().weight
        self.tied = any(head is p for p in self.params)
        if not self.tied:
            self.params.append(head)
        if any(p.dtype != torch.float32 for p in self.params):
            raise SystemExit("[fatal] FullSamplerAll: the LLM weights are not fp32 masters")
        self.what = f"bf16 copies of all {len(self.params)} LLM tensors"
        self.bufs, self.orig = None, None

    @torch.no_grad()
    def __enter__(self):
        if self.bufs is None:
            self.bufs = [torch.empty_like(p, dtype=torch.bfloat16) for p in self.params]
        self.orig = []
        for p, buf in zip(self.params, self.bufs):
            buf.copy_(p)
            self.orig.append(p.data)
            p.data = buf
        return self

    @torch.no_grad()
    def __exit__(self, *exc):
        for p, orig in zip(self.params, self.orig):
            p.data = orig
        self.orig = None
        return False


def stop_ids_for(model, tok) -> tuple[list[int], int]:
    gc = getattr(model.generation_config, "eos_token_id", None)
    stops = set(gc if isinstance(gc, (list, tuple)) else ([gc] if gc is not None else []))
    stops |= {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    stops.discard(None)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return sorted(int(s) for s in stops), int(pad)


def cut_at_stop(row: torch.Tensor, stop_t: torch.Tensor) -> torch.Tensor:
    """Up to and INCLUDING the first stop token (the decision to stop carries gradient)."""
    hit = torch.isin(row, stop_t).nonzero()
    return row[: int(hit[0]) + 1] if hit.numel() else row


@torch.no_grad()
def sample_group(model, vision, coll, item, args, stops, pad_id, device, want_logprobs=False, merged=None,
                 gdec=None):
    """G completions for one prompt -> (prompt ids [1, Lp], completions [1-D], generation log-probs or None);
    `merged` = a MergedSampler to generate with, `gdec` = a GraphDecoder for the tokens after the first."""
    b = coll([item])
    n_img = int((b["input_ids"] == coll.image_id).sum())
    want = sum(lay.num_tokens for lay in image_layouts(item["layout"]))   # a study: its images' blocks together
    if n_img != want:
        raise RuntimeError(f"{n_img} image tokens, layout(s) {want}")
    model.eval()
    vision.encode(item, device, grad=False)
    vision.rows(item, args.group_size)
    inp = {k: b[k].to(device) for k in GEN_KEYS}
    kw = dict(num_return_sequences=args.group_size, max_new_tokens=args.max_new_tokens, do_sample=True,
              temperature=args.temperature, top_k=0, top_p=1.0, min_p=None, repetition_penalty=1.0,
              eos_token_id=stops, pad_token_id=pad_id, use_cache=True)
    if gdec is not None:                                                # same prefill + first draw, then graphs
        with autocast(device), merged:
            seq, lps = gdec.generate(inp, {k: v for k, v in kw.items() if k != "max_new_tokens"}, want_logprobs)
        stop_t = torch.tensor(stops, device=seq.device)
        comps = [cut_at_stop(r, stop_t) for r in seq]
        glp = [lps[i, :c.numel()] for i, c in enumerate(comps)] if want_logprobs else None
        return b["input_ids"].to(device), comps, glp
    if want_logprobs:
        kw.update(return_dict_in_generate=True, output_scores=True)
    with autocast(device), (merged if merged is not None else contextlib.nullcontext()):
        out = model.generate(**inp, **kw)
    seq = out.sequences if want_logprobs else out
    lp_len = b["input_ids"].shape[1]
    stop_t = torch.tensor(stops, device=seq.device)
    comps = [cut_at_stop(r, stop_t) for r in seq[:, lp_len:]]
    glp = None
    if want_logprobs:                                                   # T = 1, no warpers: scores = the logits
        sc = torch.stack(out.scores, 1).float().log_softmax(-1)         # [G, T, V]
        tok = seq[:, lp_len:lp_len + sc.shape[1]]
        glp = [sc[i, :c.numel()].gather(-1, tok[i, :c.numel(), None])[:, 0] for i, c in enumerate(comps)]
        del sc
    return b["input_ids"].to(device), comps, glp


def sample_step(model, vision, coll, batch, args, stops, pad_id, device,
                want_logprobs=False, merged=None, rollout_group=None, gdec=None):
    """Same owner/order/count as batch, irrespective of generation placement."""
    if rollout_group is not None:
        return rollout_group.sample(model, vision, coll, batch, args, stops, pad_id, device,
                                    want_logprobs, merged)
    if args.gen_mode == "batched" and len(batch) > 1:
        return sample_encoded(model, vision, encode_prompts(model, vision, coll, batch, device), args,
                              stops, pad_id, device, want_logprobs, merged)
    # Preserve the existing RNG/call path exactly when no batching is requested (including P=1).
    return [sample_group(model, vision, coll, item, args, stops, pad_id, device, want_logprobs, merged, gdec)
            for item in batch]


def policy_gradient(model, vision, item, prompt, comps, adv, n_tok_global: float, args, device, pad_id: int,
                    image_id: int, keep_logprobs: bool = False):
    """Accumulate -(A_i x sum_t log pi(c_it)) / n_tok_global into .grad for one group -> (completions used,
    per-completion log-prob tensors when keep_logprobs)."""
    model.train()
    emb = vision.encode(item, device, grad=True)                        # graph: connectors (+ encoder)
    leaf = emb.detach().float().requires_grad_(True)
    vision.emb = leaf
    live = [(i, c) for i, c in enumerate(comps) if c.numel() > 0]
    lp_len = int(prompt.shape[1])
    mb = args.pg_microbatch if args.pg_microbatch > 0 else len(live)
    n_img = len(image_layouts(item["layout"]))                          # image blocks per row (a study: several)
    kept = {}
    for s in range(0, len(live), mb):
        chunk = live[s:s + mb]
        b, lc = len(chunk), max(int(c.numel()) for _, c in chunk)
        ids = torch.full((b, lp_len + lc), pad_id, dtype=torch.long, device=device)
        att = torch.zeros_like(ids)
        ids[:, :lp_len], att[:, :lp_len] = prompt[0], 1
        for k, (_, c) in enumerate(chunk):                              # right padding: no real token sees a pad
            ids[k, lp_len:lp_len + c.numel()] = c
            att[k, lp_len:lp_len + c.numel()] = 1
        vision.rows(item, b)
        with autocast(device):
            # the last lc + 1 positions: the prompt's final token predicts the first completion token; the very
            # last position predicts nothing and is dropped
            out = model(input_ids=ids, attention_mask=att, mm_token_type_ids=(ids == image_id).int(),
                        image_grid_thw=torch.ones(b * n_img, 3, dtype=torch.long, device=device),
                        pixel_values=torch.zeros(b * n_img, 1, device=device), logits_to_keep=lc + 1, use_cache=False)
        logits = out.logits[:, :-1].float() / args.temperature            # the distribution generate() sampled
        tgt, m = ids[:, lp_len:], att[:, lp_len:].float()
        lp = -nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                          reduction="none").view(b, lc)
        a = adv[torch.tensor([i for i, _ in chunk], device=adv.device)]
        loss = -(a * (lp * m).sum(1)).sum() / n_tok_global
        loss.backward()
        if keep_logprobs:
            for k, (i, c) in enumerate(chunk):
                kept[i] = lp[k, :c.numel()].detach()
        del out, logits, lp, loss
    if leaf.grad is not None:
        emb.backward(leaf.grad.to(emb.dtype))                           # the vision backward, once per group
    vision.emb = None
    return len(live), kept


@torch.no_grad()
def reference_logprobs(model, vision, item, prompt, comps, args, device, pad_id: int, image_id: int) -> list:
    """Per-token log pi_ref of each completion under teacher forcing (the frozen reference, eval mode) -> one 1-D
    tensor per completion (None for an empty one); the inputs are built as in policy_gradient."""
    model.eval()
    vision.encode(item, device, grad=False)
    live = [(i, c) for i, c in enumerate(comps) if c.numel() > 0]
    lp_len = int(prompt.shape[1])
    mb = args.pg_microbatch if args.pg_microbatch > 0 else max(len(live), 1)
    n_img = len(image_layouts(item["layout"]))
    out = [None] * len(comps)
    for s in range(0, len(live), mb):
        chunk = live[s:s + mb]
        b, lc = len(chunk), max(int(c.numel()) for _, c in chunk)
        ids = torch.full((b, lp_len + lc), pad_id, dtype=torch.long, device=device)
        att = torch.zeros_like(ids)
        ids[:, :lp_len], att[:, :lp_len] = prompt[0], 1
        for k, (_, c) in enumerate(chunk):
            ids[k, lp_len:lp_len + c.numel()] = c
            att[k, lp_len:lp_len + c.numel()] = 1
        vision.rows(item, b)
        with autocast(device):
            res = model(input_ids=ids, attention_mask=att, mm_token_type_ids=(ids == image_id).int(),
                        image_grid_thw=torch.ones(b * n_img, 3, dtype=torch.long, device=device),
                        pixel_values=torch.zeros(b * n_img, 1, device=device), logits_to_keep=lc + 1, use_cache=False)
        logits = res.logits[:, :-1].float() / args.temperature
        lp = -nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, lp_len:].reshape(-1),
                                          reduction="none").view(b, lc)
        for k, (i, c) in enumerate(chunk):
            out[i] = lp[k, :c.numel()]
        del res, logits, lp
    vision.emb = None
    return out


def kl_estimates(lp_ref: torch.Tensor, lp_pol: torch.Tensor) -> tuple:
    """Means over the tokens of two estimates of KL(pi || pi_ref), d = log pi_ref - log pi: k1 = -d (the reward's)
    and k3 = exp(d) - d - 1 (>= 0, a read-out only)."""
    d = lp_ref.float() - lp_pol.float().to(lp_ref.device)
    return float((-d).mean()), float((d.exp() - d - 1).mean())


# --------------------------------------------------------------------------------------------------- data
class StepSampler(torch.utils.data.Sampler):
    """A seeded permutation per epoch, rank-strided to equal lengths, started at `offset` (resume). With `weights`,
    the epoch permutes a multiset of n records instead: each record floor or ceil of n x its weight times, by a
    systematic draw (one seeded offset), so an epoch holds the weighted class shares to rounding and a record is
    repeated about as often as its weight says (i.i.d. draws would add Poisson spread to both)."""

    def __init__(self, n: int, rank: int, world: int, seed: int, epoch: int, offset: int = 0, weights=None):
        g = torch.Generator()
        g.manual_seed(int(seed) * 1_000_003 + int(epoch))
        per = n // world
        if weights is None:
            order = torch.randperm(n, generator=g)
        else:
            if len(weights) != n:
                raise ValueError(f"{len(weights)} weights for {n} records")
            cum = torch.cumsum(weights.double() * (n / float(weights.sum())), 0)
            pos = torch.arange(n, dtype=torch.float64) + float(torch.rand(1, generator=g, dtype=torch.float64))
            order = torch.searchsorted(cum, pos, right=True).clamp_(max=n - 1)[torch.randperm(n, generator=g)]
        self.idx = order.tolist()[rank::world][:per][offset:]

    def __iter__(self):
        return iter(self.idx)

    def __len__(self):
        return len(self.idx)


def label_matrix(records, labels_of, labels=CTRATE_LABELS) -> torch.Tensor:
    """[n, len(labels)] bool: the classes of each record's reference set (as the reward reads it) over `labels`, the
    inventory of the records' one source (CT-RATE's 18 by default; source_weights splits the records by source)."""
    y = torch.zeros(len(records), len(labels), dtype=torch.bool)
    for i, r in enumerate(records):
        for c in labels_of(r):
            y[i, labels.index(c)] = True
    return y


def study_ids(records) -> torch.Tensor:
    """[n] long: the study of each record -- its study_uid (MR-RATE: the sequences of a study share its report), else
    the CT-RATE name train_<patient>_<scan>_<reconstruction> -> train_<patient>_<scan>, whose reconstructions share one
    report and one label set."""
    names = [r.get("study_uid") or Path(r["volume"]).name.split(".")[0].rsplit("_", 1)[0] for r in records]
    index = {s: i for i, s in enumerate(dict.fromkeys(names))}
    return torch.tensor([index[s] for s in names])


def class_balance_weights(y: torch.Tensor, study: torch.Tensor, power: float, cap: float, max_sweeps: int = 20_000,
                          tol: float = 1e-7, labels=CTRATE_LABELS, patience: int = 200,
                          no_finding: float | None = None) -> tuple[torch.Tensor, dict]:
    """Per-record sampling weights under which the classes are equally common among the prompts.

    Each class's share (the weight of the records whose reference set holds it) and the no-finding share are raked
    -- iterative proportional fitting -- to their targets. The result is the distribution closest to the manifest's
    own (minimum KL) with those shares: a product of one factor per class over each record's findings, truncated so
    that no study (its reconstructions together) holds more than `cap` x the mean study share -- untruncated, the few
    studies with only rare findings reach 82 x and one study would fill ~55 of a 16,000-prompt run. Targets: share_c ~
    natural_c^(1 - power), scaled to the natural findings per prompt (the policy is not taught to list more or fewer),
    no-finding share natural; power 1 = all at the mean share. When the cap makes the targets unreachable (MR-RATE at
    power 1: its rarest class would need 17 x) the error stops falling: the raking ends after `patience` sweeps
    without a 0.1 % gain (converged False, main() warns; it ran all 20,000 sweeps before, ~15 min for MR-RATE) --
    CT-RATE converges in 23 sweeps, MR-RATE at power 0.5 / 0.7 in 28 / 87. `labels` names y's columns in the report.
    `no_finding` (--no-finding-share-mr) = the no-finding share's target instead of the natural one; the class targets
    are then scaled by (1 - no_finding) / (1 - natural) so that an abnormal record keeps its natural findings count.
    -> (weights [n] float64 summing to 1, report)
    """
    if not 0.0 < power <= 1.0:
        raise SystemExit(f"[fatal] --class-balance {power}: 0 (off) or in (0, 1]")
    if cap <= 1.0:
        raise SystemExit(f"[fatal] --class-balance-cap {cap}: must exceed 1 (1 x the mean study share everywhere is "
                         f"the only distribution under it)")
    n = y.shape[0]
    n_study = int(study.max()) + 1
    per_study = torch.bincount(study, minlength=n_study)
    limit = cap / (n_study * per_study[study].double())                # each record's part of its study's cap
    normal = ~y.any(1)
    nat = y.double().mean(0)
    act = [c for c in range(y.shape[1]) if 0.0 < float(nat[c]) < 1.0]   # a class on no / every record cannot move
    t = nat.clone()
    t[act] = nat[act] ** (1.0 - power)
    t[act] *= nat[act].sum() / t[act].sum()
    t0 = t0_nat = float(normal.double().mean())
    if no_finding is not None:
        if not (0.0 < no_finding < 1.0 and 0.0 < t0_nat < 1.0):
            raise SystemExit(f"[fatal] no-finding share {no_finding}: must be in (0, 1), over records with and without "
                             f"findings (natural share {t0_nat:.4f})")
        t[act] *= (1.0 - no_finding) / (1.0 - t0_nat)                  # findings per abnormal record stay natural
        t0 = float(no_finding)
    margins = [(y[:, c], float(t[c])) for c in act] + ([(normal, t0)] if 0.0 < t0 < 1.0 else [])
    margins = [(m, ~m, tgt) for m, tgt in margins]
    w = torch.full((n,), 1.0 / n, dtype=torch.float64)
    err, sweep, best, best_at = float("inf"), 0, float("inf"), 0
    while err >= tol and sweep < max_sweeps and sweep - best_at < patience:
        sweep += 1
        for m, not_m, tgt in margins:
            p = float(w[m].sum())
            w[m] *= tgt / p
            w[not_m] *= (1.0 - tgt) / (1.0 - p)
        w = torch.minimum(w, limit)
        w /= w.sum()
        err = max(abs(float(w[m].sum()) - tgt) for m, _, tgt in margins)
        if err < 0.999 * best:
            best, best_at = err, sweep
    got = (y.double() * w[:, None]).sum(0)
    rel = w * n
    ws = torch.zeros(n_study, dtype=torch.float64).index_add_(0, study, w) * n_study
    rep = {"power": power, "cap": cap, "sweeps": sweep, "max_share_error": err, "converged": err < tol,
           "records": n, "studies": n_study, "share_natural": dict(zip(labels, nat.tolist())),
           "share_target": dict(zip(labels, t.tolist())), "share_weighted": dict(zip(labels, got.tolist())),
           "no_finding_natural": t0_nat, "no_finding_target": t0, "no_finding_weighted": float(w[normal].sum()),
           "findings_per_prompt_natural": float(nat.sum()), "findings_per_prompt_weighted": float(got.sum()),
           "record_weight_over_uniform": {"min": float(rel.min()), "median": float(rel.median()), "max": float(rel.max())},
           "study_share_over_mean": {"min": float(ws.min()), "median": float(ws.median()), "max": float(ws.max())},
           "effective_records": float(1.0 / (w ** 2).sum())}
    return w, rep


def source_weights(records, labels_of, inventory: dict, powers: dict, cap: float, no_finding: dict | None = None):
    """Class balance per source: each source's records (CT-RATE, MR-RATE) raked over its own inventory at its own
    power (class_balance_weights; 0 = its records uniform), each source keeping its share of the records (the manifest
    proportion, as without balance); `no_finding` {source: its no-finding share's target} (absent / None = natural).
    -> (weights [n] float64 summing to 1, or None when no source is balanced;
    {source: (record indices, label matrix, study ids, report)}, report = class_balance_weights' or, at power 0, the
    natural shares only). A manifest of one source gets its weights exactly as class_balance_weights gives them
    (CT-RATE alone: class_balance_weights' weights)."""
    no_finding = {s: v for s, v in (no_finding or {}).items() if v is not None}
    by_src: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        by_src.setdefault(r.get("source", ""), []).append(i)
    if not any(powers.get(s, 0.0) > 0 for s in by_src):
        return None, {}
    other = sorted(s for s in by_src if s not in inventory)
    if other:
        raise SystemExit(f"[fatal] --class-balance is defined over the CT-RATE and MR-RATE labels; the manifests also "
                         f"hold {other} (--class-balance 0 for the manifest proportion)")
    n, w, out = len(records), torch.zeros(len(records), dtype=torch.float64), {}
    for s, idx in by_src.items():
        recs, labels = [records[i] for i in idx], inventory[s]
        y, study = label_matrix(recs, labels_of, labels), study_ids(recs)
        if powers[s] > 0:
            ws, rep = class_balance_weights(y, study, powers[s], cap, labels=labels, no_finding=no_finding.get(s))
        elif s in no_finding:
            raise SystemExit(f"[fatal] a no-finding share for {s} needs its class balance on (power > 0)")
        else:                                                           # this source in manifest proportion
            ws = torch.full((len(idx),), 1.0 / len(idx), dtype=torch.float64)
            rep = {"power": 0.0, "records": len(idx), "studies": int(study.max()) + 1,
                   "share_natural": dict(zip(labels, y.double().mean(0).tolist())),
                   "no_finding_natural": float((~y.any(1)).double().mean())}
        out[s] = (torch.tensor(idx), y, study, rep)
        if len(by_src) == 1:
            return ws, out
        w[out[s][0]] = ws * (len(idx) / n)
    return w, out


def run_balance(out: dict, take: torch.Tensor, n: int) -> None:
    """Adds to each source's report of source_weights what the run's prompts `take` (record indices) hold of it."""
    for s, (idx, y, study, rep) in out.items():
        loc = torch.full((n,), -1, dtype=torch.long)
        loc[idx] = torch.arange(len(idx))
        mine = loc[take][loc[take] >= 0]                                # its prompts, as its own record indices
        sel = y[mine]
        rep.update(run_prompts=len(mine), run_share=dict(zip(rep["share_natural"], sel.double().mean(0).tolist())),
                   run_no_finding=float((~sel.any(1)).double().mean()),
                   run_max_prompts_of_a_study=int(torch.bincount(study[mine]).max()) if len(mine) else 0)


def balance_line(b: dict, src: str = "") -> str:
    """main()'s log line for one source's report (source_weights + run_balance); src "" = the CT-RATE-only line."""
    pct = (lambda d: f"{100 * min(d.values()):.2f}-{100 * max(d.values()):.2f} %")
    run = (f"the run's {b['run_prompts']:,} prompts: classes {pct(b['run_share'])}, no finding "
           f"{100 * b['run_no_finding']:.2f} %, at most {b['run_max_prompts_of_a_study']} from one study")
    if not b["power"]:
        return (f"[grpo] {src}no class balance (its records in manifest proportion): {b['records']:,} records "
                f"({b['studies']:,} studies), class shares {pct(b['share_natural'])}, no finding "
                f"{100 * b['no_finding_natural']:.2f} %; {run}")
    return (f"[grpo] {src}class balance {b['power']:g} (cap x{b['cap']:g}): class shares {pct(b['share_natural'])} "
            f"-> {pct(b['share_weighted'])} (target {pct(b['share_target'])}), no finding "
            f"{100 * b['no_finding_natural']:.2f} -> {100 * b['no_finding_weighted']:.2f} %, findings / prompt "
            f"{b['findings_per_prompt_natural']:.2f} -> {b['findings_per_prompt_weighted']:.2f}, study share / mean "
            f"{b['study_share_over_mean']['min']:.3f}-{b['study_share_over_mean']['max']:.2f}, effective records "
            f"{b['effective_records']:,.0f} of {b['records']:,} ({b['studies']:,} studies; {b['sweeps']} sweeps, "
            f"max share error {b['max_share_error']:.1e}); {run}")


def class_balance_mr(a) -> float:
    """The MR-RATE records' class balance power of args (or a checkpoint's args dict): --class-balance-mr, else
    --class-balance."""
    a = a if isinstance(a, dict) else vars(a)
    cb, cbm = float(a.get("class_balance", 0.0) or 0.0), a.get("class_balance_mr")
    if cbm is None:
        return cb
    if not 0.0 <= float(cbm) <= 1.0:
        raise SystemExit(f"[fatal] --class-balance-mr {cbm}: 0 (off) or in (0, 1]")
    return float(cbm)


def run_prompts(n: int, weights, world: int, prompts_per_step: int, seed: int, steps: int) -> torch.Tensor:
    """The record indices that steps 1..`steps` fetch on all ranks, from the samplers themselves."""
    per_epoch = (n // world) // prompts_per_step
    take = []
    for epoch in range(math.ceil(steps / per_epoch)):
        k = min(per_epoch, steps - epoch * per_epoch) * prompts_per_step
        for r in range(world):
            take += StepSampler(n, r, world, seed, epoch, 0, weights).idx[:k]
    return torch.tensor(take)


def epoch_loader(ds, args, rank, world, epoch, offset, weights=None):
    ds.set_epoch(epoch)                                                 # the meta-dropout split (if any)
    sampler = StepSampler(len(ds), rank, world, args.seed, epoch, offset, weights)
    return torch.utils.data.DataLoader(ds, batch_size=args.prompts_per_step, sampler=sampler, drop_last=True,
                                       num_workers=args.num_workers, collate_fn=lambda b: b,
                                       prefetch_factor=2 if args.num_workers else None)


# --------------------------------------------------------------------------------------------------- checkpoints
def save_state(model, llm: bool = False) -> dict:
    """SAVE_TAGS tensors (+ every LLM weight with llm) on the CPU (train.state_on_cpu: a tied weight, lm_head =
    embed_tokens, is one CPU tensor under both keys, so torch.save writes it once)."""
    return T.state_on_cpu(model, lambda k: any(t in k for t in SAVE_TAGS) or (llm and k.startswith(T.LLM_PREFIXES)))


def saved_args(args, cargs: dict) -> dict:
    """The SFT's args (shape, data) with this run's on top, so eval.py reads the shape as from an SFT checkpoint."""
    out = dict(cargs)
    out.update({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()})
    out.update(stage="grpo", sft_args=cargs, init_from=args.init_from or cargs.get("init_from"))
    return out


def replica_spread(params, world: int) -> float:
    """Gradients are summed by hand (no DDP: generate() and a wrapper do not mix), so a missed all-reduce would let
    the ranks drift while rank 0 alone is saved. Same init + same summed gradients -> bit-identical replicas."""
    if world <= 1:
        return 0.0
    with torch.no_grad():
        fp = torch.stack([torch.cat([p.detach().float().flatten()[:4096] for p in params]).sum(),
                          torch.cat([p.detach().float().flatten()[-4096:] for p in params]).abs().sum()])
    allfp = [torch.zeros_like(fp) for _ in range(world)]
    dist.all_gather(allfp, fp)
    return max(float((a - allfp[0]).abs().max()) for a in allfp)


# --------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    args = parse_args(argv)
    rank, world, local = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
    if args.rollout_group_size < 1 or world % args.rollout_group_size:
        raise SystemExit("[fatal] --rollout-group-size must be positive and divide WORLD_SIZE")
    if args.prompts_per_step < 1 or args.group_size < 1 or args.temperature <= 0:
        raise SystemExit("[fatal] prompts-per-step, group-size and temperature must be positive")
    if args.miss_penalty < 0 or (args.miss_penalty > 0 and args.reward_parse != "strict"):
        raise SystemExit(f"[fatal] --miss-penalty {args.miss_penalty}: >= 0, and > 0 only with --reward-parse strict "
                         f"(the lenient parse has no no-finding status)")
    if args.graph_max_graphs < 1:
        raise SystemExit(f"[fatal] --graph-max-graphs {args.graph_max_graphs} must be >= 1")
    if args.kl_coef < 0:
        raise SystemExit(f"[fatal] --kl-coef {args.kl_coef} must be >= 0")
    if args.kl_coef > 0 and not args.kl_ref:
        args.kl_ref = args.init_from                                    # the reference = where the policy starts
    if args.kl_coef > 0 and not Path(args.kl_ref).is_file():
        raise SystemExit(f"[fatal] --kl-ref {args.kl_ref!r} is not a file")
    if args.device == "cuda":
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=datetime.timedelta(hours=2))
    rollout_group = (RolloutGroup(rank, world, args.rollout_group_size)
                     if args.rollout_group_size > 1 else None)
    main_proc = rank == 0
    args.output.mkdir(parents=True, exist_ok=True)

    model, processor, groups, cargs, resume = build(args, device, main_proc)
    tok = processor.tokenizer
    # qwen35: its collator (non-thinking chat) and the SFT's --max-length, for the collator and the dataset's study drop
    max_len = int(cargs.get("max_length") or 0) if args.backbone == "qwen35" else 0
    coll = (T.COLLATOR[args.backbone](processor, train=False, max_length=max_len) if max_len
            else T.COLLATOR[args.backbone](processor, train=False))
    stops, pad_id = stop_ids_for(model, tok)
    vision = GroupVision(model)
    ref_model = ref_vision = None
    if args.kl_coef > 0:                                                # a frozen copy, built as the policy was
        ref_args = copy.deepcopy(args)
        ref_args.init_from, ref_args.resume, ref_args.init_from_grpo = args.kl_ref, False, True
        ref_model = build(ref_args, device, False)[0]
        for p_ in ref_model.parameters():
            p_.requires_grad_(False)
        ref_model.eval()
        ref_vision = GroupVision(ref_model)
        if main_proc:
            print(f"[grpo] reference KL: beta {args.kl_coef:g}, frozen reference {args.kl_ref} "
                  f"({sum(p_.numel() for p_ in ref_model.parameters()):,} parameters)", flush=True)
    if args.llm == "full" and args.merged_sampling:
        raise SystemExit("[fatal] --merged-sampling merges LoRA adapters; --llm full has none (it always samples "
                         "from bf16 copies of its fp32 weights)")
    merged = FullSamplerAll(model) if args.llm == "full" else (MergedSampler(model) if args.merged_sampling else None)
    gdec = None
    if args.graph_decode:
        if not (merged is not None and args.gen_mode == "seq" and args.rollout_group_size == 1
                and device.type == "cuda"):
            raise SystemExit("[fatal] --graph-decode needs --merged-sampling (or --llm full), --gen-mode seq, "
                             "--rollout-group-size 1 and a CUDA device")
        from finetune.cube_vl.graph_decode import GraphDecoder
        gdec = GraphDecoder(model, args.group_size, args.max_new_tokens, stops, pad_id, args.temperature,
                            max_graphs=args.graph_max_graphs)
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW([{"params": g["params"], "lr": T.group_lr(args, g)} for g in groups],   # LLM: --llm-lr
                            lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0,
                            fused=True if (args.llm == "full" and device.type == "cuda") else None)  # no 16 GB foreach temps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(args.warmup_steps, 1))
        * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(args.max_steps, 1))))))
    step = 0
    if resume is not None:
        opt.load_state_dict(resume["optimizer"])
        sched.load_state_dict(resume["scheduler"])
        step = int(resume["step"])
    del resume

    mr_labels = _mrrate_label_sets()[1]
    canon_ct = {l.lower(): l for l in CTRATE_LABELS}
    canon_mr = {l.lower(): l for l in mr_labels}

    def vocab_for(rec):                                                 # CT-RATE and MR-RATE inventories differ
        return (canon_mr, MRRATE_NO_FINDING) if rec.get("source") == "mr-rate" else (canon_ct, NO_FINDING)

    reward_fn, ref_fn = ((reward_strict, reference_strict) if args.reward_parse == "strict"
                         else (reward_lenient, reference_set))

    ds = OctoVolumeDataset(args.manifests, weights=args.manifest_weights, seed=args.seed,
                           meta_dropout=args.meta_dropout, max_length=max_len, **dataset_kw(args))
    sources = sorted({r.get("source", "") for r in ds.records})
    if "mr-rate" in sources and not mr_labels:
        raise SystemExit(f"[fatal] the manifests hold MR-RATE records, but its label inventory {mrrate_labels_path()} "
                         f"is missing: no reference set, no reward")
    per_epoch = (len(ds) // world) // args.prompts_per_step
    if per_epoch < 1:
        raise SystemExit(f"[fatal] {len(ds)} examples cannot give every one of {world} ranks a batch")
    if args.epochs is not None:                                         # before anything reads max_steps (the lr
        if args.epochs <= 0:                                            # lambda reads it at every step)
            raise SystemExit(f"[fatal] --epochs {args.epochs} must be > 0")
        args.max_steps = math.ceil(args.epochs * per_epoch)

    def labels_of(rec):
        canon, no_find = vocab_for(rec)
        return ref_fn(rec["conversations"][1]["content"], canon, no_find)

    if args.no_finding_share_mr is not None and ("mr-rate" not in sources or class_balance_mr(args) <= 0):
        raise SystemExit(f"[fatal] --no-finding-share-mr {args.no_finding_share_mr} needs MR-RATE records under MR-RATE "
                         f"class balance (--class-balance-mr / --class-balance > 0)")
    # every rank: the same deterministic weights (None: no source balanced, a plain permutation per epoch)
    weights, by_src = source_weights(ds.records, labels_of, {"ct-rate": CTRATE_LABELS, "mr-rate": mr_labels},
                                     {"ct-rate": args.class_balance, "mr-rate": class_balance_mr(args)},
                                     args.class_balance_cap, no_finding={"mr-rate": args.no_finding_share_mr})
    balance = None
    if weights is not None:
        balance = next(iter(by_src.values()))[3] if len(by_src) == 1 else {
            "sources": {s: v[3] for s, v in by_src.items()},
            "source_share": {s: len(v[0]) / len(ds) for s, v in by_src.items()}}
        if main_proc:                                                   # what the run will see, exactly
            take = run_prompts(len(ds), weights, world, args.prompts_per_step, args.seed, args.max_steps)
            run_balance(by_src, take, len(ds))
            if len(by_src) > 1:
                balance.update(run_prompts=len(take), run_source_share={
                    s: v[3]["run_prompts"] / len(take) for s, v in by_src.items()})
    tenths = {math.ceil(k * args.max_steps / 10) for k in range(1, 11)}
    wb = None
    if main_proc:
        info = {"args": saved_args(args, cargs), "examples": len(ds), "steps_per_epoch": per_epoch, "world": world,
                "completions_per_step": args.group_size * args.prompts_per_step * world, "stops": stops, "pad": pad_id,
                "rollout_group_size": args.rollout_group_size, "gen_mode": args.gen_mode,
                "graph_decode": args.graph_decode,
                "trainable": {g["name"]: sum(p.numel() for p in g["params"]) for g in groups},
                "class_balance": balance}
        (args.output / "info.json").write_text(json.dumps(info, indent=1, default=str))
        print(f"[grpo] G={args.group_size} prompts/rank={args.prompts_per_step} world={world} -> "
              f"{info['completions_per_step']} completions/step, {len(ds):,} prompts = {per_epoch:,} steps/epoch, "
              f"lr {args.lr:g} ({f'LoRA {args.lora_lr:g}, ' if args.lora_lr is not None else ''}"
              f"encoder x{0 if args.freeze_encoder else args.encoder_lr_mult}"
              f"{f', LLM {args.llm_lr:g}' if args.llm == 'full' else ''}), steps {args.max_steps}"
              f", max_new {args.max_new_tokens}, T {args.temperature}, stops {stops}, pad {pad_id}, sampling "
              f"{f'full LLM, {merged.what}' if args.llm == 'full' else (f'LoRA merged ({len(merged.layers)} Linears)' if merged else 'peft adapters')}"
              f"{', CUDA-graph decode' if gdec else ''}", flush=True)
        mr_band = f", MR-RATE band={tuple(args.len_band_mr)}" if "mr-rate" in sources else ""
        miss = (f" (r_set -> -{args.miss_penalty:g} for an invalid block or no finding on a study with findings)"
                if args.miss_penalty > 0 else "")
        print(f"[grpo] reward = {args.w_set}*r_set{miss} + r_len(band={tuple(args.len_band)}{mr_band}, "
              f"slack={args.len_slack}); answer block parsed {args.reward_parse}; no structure term, "
              f"{f'minus {args.kl_coef:g} x KL(pi || pi_ref) (k1 = log pi - log pi_ref, mean per token)' if args.kl_coef > 0 else 'no reference KL'}; "
              f"from step {step}{f'; CUDA graphs kept per rank {args.graph_max_graphs}' if gdec else ''}", flush=True)
        print(f"[grpo] generation mode={args.gen_mode}, rollout ranks/call={args.rollout_group_size}; "
              f"training remains {args.prompts_per_step * world} prompts x G={args.group_size} per update", flush=True)
        n_study = sum(1 for r in ds.records if "volumes" in r)
        if n_study:
            print(f"[grpo] {n_study:,} study records: every sequence of the study (preferred series), one image block "
                  f"each", flush=True)
        for s, (_, _, _, b) in by_src.items():                         # CT-RATE alone: the line as before
            src = "" if list(by_src) == ["ct-rate"] else f"{s}: "
            print(balance_line(b, src), flush=True)
            if b["power"] and not b["converged"]:
                print(f"[warn] {src}class balance not reached exactly (the cap binds): shares as printed above",
                      flush=True)
        if len(by_src) > 1:
            print("[grpo] sources keep their share of the prompts: " + ", ".join(
                f"{s} {100 * balance['source_share'][s]:.2f} % of the records, "
                f"{100 * balance['run_source_share'][s]:.2f} % of the run's {balance['run_prompts']:,} prompts"
                for s in by_src), flush=True)
        if args.use_wandb:
            wb = T.init_wandb(args, {k: v for k, v in info.items() if k != "args"})

    def save(name: str, optimizer: bool):
        if main_proc:
            blob = {"trainable": save_state(model, llm=args.llm == "full"), "step": step, "args": saved_args(args, cargs)}
            if optimizer:
                blob.update(optimizer=opt.state_dict(), scheduler=sched.state_dict())
            tmp = args.output / (name + ".tmp")
            torch.save(blob, tmp)
            os.replace(tmp, args.output / name)

    epoch, offset = divmod(step, per_epoch)
    it = iter(epoch_loader(ds, args, rank, world, epoch, offset * args.prompts_per_step, weights))
    t0, start, n_skipped, guard_done, n_capt = time.time(), step, 0, False, 0
    log_t, log_step = time.time(), step
    logf = open(args.output / "train_log.jsonl", "a") if main_proc else None
    while step < args.max_steps:
        t_data = time.time()
        try:
            batch = next(it)
        except StopIteration:
            epoch += 1
            it = iter(epoch_loader(ds, args, rank, world, epoch, 0, weights))
            batch = next(it)
        t_data = time.time() - t_data
        # sampling RNG per (seed, rank, step): a resumed run draws what the unbroken one would have
        torch.manual_seed((args.seed * 1_000_003 + rank * 7_919 + step) % (2 ** 63))
        check = step - start < args.logprob_check

        # ------------------------------------------------ 1. sample + score (no grad)
        keys = (("reward", "r_set", "r_len", "n_pred", "n_ref", "block", "tok", "trunc")
                + tuple(f"bad_{s}" for s in BAD_STATUS) + (("miss",) if args.miss_penalty > 0 else ())
                + (("kl", "kl_k3", "kl_pen") if args.kl_coef > 0 else ()))
        groups_, st, n_comp, lp_diff = [], {k: 0.0 for k in keys}, 0, []
        dump = [] if (main_proc and args.dump_every > 0 and (step + 1) % args.dump_every == 0) else None
        t_gen = time.time()
        sampled = sample_step(model, vision, coll, batch, args, stops, pad_id, device, check or args.kl_coef > 0,
                              merged, rollout_group, gdec)
        if gdec is not None and main_proc and gdec.captures != n_capt:
            n_capt = gdec.captures
            print(f"[graph-decode] step {step + 1}: {n_capt} graph(s) captured so far, cache lengths held "
                  f"{sorted(gdec.states)}", flush=True)
        for item, (prompt, comps, glp) in zip(batch, sampled):
            canon, no_find = vocab_for(item)
            ref = ref_fn(item["conversations"][1]["content"], canon, no_find)
            band = len_band(args, item)
            rewards = []
            for c in comps:
                txt = tok.decode(c, skip_special_tokens=True)
                rs, got, status = reward_fn(txt, ref, canon, no_find)
                rl = r_len(int(c.numel()), band[0], band[1], args.len_slack)
                pen = miss_penalty(status, ref, args.miss_penalty)            # 0 unless --miss-penalty
                rewards.append(args.w_set * (rs - pen) + rl)
                st["r_set"] += rs; st["r_len"] += rl; st["reward"] += args.w_set * (rs - pen) + rl
                if args.miss_penalty > 0:
                    st["miss"] += float(pen > 0)
                st["n_pred"] += len(got); st["n_ref"] += len(ref)
                st["block"] += float(status in VALID_STATUS); st["tok"] += int(c.numel())
                if status in BAD_STATUS:
                    st[f"bad_{status}"] += 1
                st["trunc"] += float(not torch.isin(c[-1:], torch.tensor(stops, device=c.device)).any())
                n_comp += 1
                if dump is not None and len(groups_) == 0:              # rank 0's first group of a dump step
                    dump.append({"text": txt, "parsed": sorted(got), "status": status, "r_set": rs, "r_len": rl,
                                 "pen": pen, "tokens": int(c.numel())})
            if args.kl_coef > 0:                                         # r - beta x KL(pi || pi_ref), per completion
                lpr = reference_logprobs(ref_model, ref_vision, item, prompt, comps, args, device, pad_id,
                                         coll.image_id)
                for i, c in enumerate(comps):
                    kl, k3 = kl_estimates(lpr[i], glp[i]) if c.numel() > 0 else (0.0, 0.0)
                    rewards[i] -= args.kl_coef * kl
                    st["kl"] += kl; st["kl_k3"] += k3; st["kl_pen"] += args.kl_coef * kl
                    if dump is not None and len(groups_) == 0:
                        dump[i]["kl"] = kl; dump[i]["kl_k3"] = k3
            groups_.append((item, prompt, comps, torch.tensor(rewards, device=device), glp))
        t_gen = time.time() - t_gen
        if dump:
            with (args.output / "samples.jsonl").open("a") as f:
                f.write(json.dumps({"step": step + 1, "volume": groups_[0][0].get("path"), "ref": sorted(
                    ref_fn(groups_[0][0]["conversations"][1]["content"], *vocab_for(groups_[0][0]))),
                    "completions": dump}, ensure_ascii=False) + "\n")

        # ------------------------------------------------ 2. collective bookkeeping (same order on every rank)
        sums = all_sum(torch.tensor([st[k] for k in keys] + [float(n_comp)], device=device, dtype=torch.float64), world)
        g_comp = max(float(sums[-1]), 1.0)
        mean = {k: float(sums[i]) / g_comp for i, k in enumerate(keys)}
        if not guard_done:
            guard_done = True
            if main_proc:
                print(f"[grpo] first-step answer-block rate = {mean['block']:.2f} (all ranks)", flush=True)
            if mean["block"] < args.min_block_rate:                     # identical on every rank -> exit together
                if world > 1:
                    dist.barrier()
                raise SystemExit(f"[fatal] only {mean['block']:.1%} of completions carry a well-formed {ANSWER_OPEN}"
                                 f"...{ANSWER_CLOSE} block: r_set is 0 for the rest, advantages ~0, no gradient")
        local = torch.cat([g[3] for g in groups_]).double()
        s1 = all_sum(torch.stack([local.sum(), (local ** 2).sum()]), world)
        sigma = float(torch.sqrt(torch.clamp(s1[1] / g_comp - (s1[0] / g_comp) ** 2, min=0.0)))
        n_tok_global = max(float(sums[keys.index("tok")]), 1.0)

        # ------------------------------------------------ 3. policy gradient
        t_pg = time.time()
        opt.zero_grad(set_to_none=True)
        n_contrib = 0
        for item, prompt, comps, r, glp in groups_:
            adv = (r - r.mean()) / (sigma + args.adv_eps)
            if float(adv.abs().max()) < 1e-8 and not check:
                continue                                                # a constant group carries no preference
            used, kept = policy_gradient(model, vision, item, prompt, comps, adv.float(), n_tok_global, args, device,
                                         pad_id, coll.image_id, keep_logprobs=check)
            n_contrib += used
            if check:
                lp_diff += [(kept[i] - glp[i].to(kept[i].device)).abs() for i in kept]
        contrib = float(all_sum(torch.tensor([float(n_contrib)], device=device), world))
        gnorm = 0.0
        if contrib > 0:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if world > 1:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
            if math.isfinite(gnorm):
                opt.step()
            else:                                                       # identical on every rank (summed first)
                n_skipped += 1
                opt.zero_grad(set_to_none=True)
                if main_proc:
                    print(f"[warn] non-finite grad norm at step {step + 1}, update skipped ({n_skipped})", flush=True)
                if n_skipped > args.max_skipped_steps:
                    raise SystemExit(f"[fatal] {n_skipped} non-finite updates")
        sched.step()
        step += 1
        t_pg = time.time() - t_pg

        if check:
            d = torch.cat(lp_diff) if lp_diff else torch.zeros(1, device=device)
            dd = all_sum(torch.stack([d.sum().double(), torch.tensor(float(d.numel()), device=device).double()]), world)
            dm = d.max().reshape(1).double()
            if world > 1:
                dist.all_reduce(dm, op=dist.ReduceOp.MAX)
            if main_proc:
                print(f"[logprob-check] step {step}: |log pi(generation) - log pi(policy-gradient pass)| mean "
                      f"{float(dd[0] / dd[1].clamp(min=1)):.4f} max {float(dm):.4f} over {int(dd[1])} tokens", flush=True)
        log_now = step % args.log_every == 0 or step == start + 1
        if log_now:
            timings = torch.tensor([t_data, t_gen, t_pg], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(timings, op=dist.ReduceOp.MAX)
        if main_proc and log_now:
            rec = {"step": step, **mean, "sigma": sigma, "contrib": contrib, "grad_norm": gnorm,
                   "lr": sched.get_last_lr()[0], "gen_s": t_gen, "pg_s": t_pg,
                   "s_per_step": (time.time() - log_t) / max(1, step - log_step), "epoch": epoch}
            rec.update(data_s_max=float(timings[0]), gen_s_max=float(timings[1]), pg_s_max=float(timings[2]))
            rec["eta_h"] = rec["s_per_step"] * (args.max_steps - step) / 3600
            log_t, log_step = time.time(), step
            print(f"[grpo] {json.dumps(rec)}", flush=True)
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            wb = T.wandb_log(wb, {f"grpo/{k}": v for k, v in rec.items() if k != "step"}, step)
        if check or step % args.save_every == 0 or step in tenths or step >= args.max_steps:
            spread = replica_spread(params, world)
            if main_proc and world > 1:
                print(f"[grpo] replica check at step {step}: fingerprint spread {spread:.3e} "
                      f"({'OK' if spread == 0.0 else 'DIVERGED -- gradients were not synchronised'})", flush=True)
            if spread != 0.0:
                raise SystemExit("[fatal] replicas diverged")
            if step % args.save_every == 0 or step >= args.max_steps:
                save("latest.pt", optimizer=True)
            if step in tenths:
                save(f"step{step}.pt", optimizer=False)
    if main_proc:
        print(f"[done] grpo {args.output} step {step} ({(time.time() - t0) / 3600:.2f} h)", flush=True)
    if wb is not None:
        try:
            wb.finish()
        except Exception as exc:                                         # noqa: BLE001
            print(f"[wandb] finish failed ({type(exc).__name__}: {exc})", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
