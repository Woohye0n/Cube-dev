"""Batch Octo3D rollouts within one optimizer step.

The pre-expanded order is prompt-major: A0..A(G-1), B0..B(G-1), ... .
The model therefore computes MRoPE and inserts image features on the SAME rows;
num_return_sequences=1 prevents a second expansion. Return unpadded prompts to
the existing single-prompt policy-gradient function.

A study prompt (MR-RATE study records: several volumes, one image block each)
carries its layouts / maps as lists and its images' embeddings concatenated in
prompt order; the replay lists hold one entry per IMAGE, row by row (the order
in which get_rope_index walks the image blocks and the features are scattered).

RolloutGroup optionally gathers the current step's encoded prompts from several
training ranks onto their leader for generation. Results return to their original
owners; the training world, sampler, effective batch, reward and update count do
not change. This is synchronous: no responses survive an optimizer update.
Batching can change floating-point rounding and sampling RNG consumption. It
preserves the sampling distribution/learning objective, not bitwise trajectories
or a guarantee of downstream scores. GPU throughput must be benchmarked.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
import torch.distributed as dist


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16)


@dataclass
class EncodedPrompt:
    prompt: torch.Tensor                 # [1, L], no padding
    embedding: torch.Tensor              # [image tokens, hidden] (a study: its images' blocks concatenated)
    layout: object                       # VolumeLayout, or a study's list of them (prompt order)
    g2w: object                          # its map, or a study's list of maps


def image_layouts(layout) -> list:
    """A prompt's image layouts in prompt order: a study record's list as is, a single volume's layout as [it]."""
    return list(layout) if isinstance(layout, (list, tuple)) else [layout]


def image_maps(layout, g2w) -> list:
    """The maps belonging to image_layouts(layout) (decided by the layout: a single map may be a nested list)."""
    return list(g2w) if isinstance(layout, (list, tuple)) else [g2w]


@torch.no_grad()
def encode_prompts(model, vision, coll, items, device):
    model.eval()
    encoded = []
    for item in items:
        b = coll([item])
        prompt = b['input_ids'].to(device)
        if int((prompt == coll.image_id).sum()) != sum(lay.num_tokens for lay in image_layouts(item['layout'])):
            raise ValueError('image placeholders do not match the volume layout')
        embedding = vision.encode(item, device, grad=False)
        encoded.append(EncodedPrompt(prompt, embedding.detach(), item['layout'], item['g2w']))
    return encoded


@torch.no_grad()
def sample_encoded(model, vision, encoded, args, stops, pad_id, device,
                   want_logprobs=False, merged=None, *, do_sample=True):
    """Generate P*G rows at once -> P (unpadded prompt, G completions, G logprobs or None)."""
    if not encoded:
        raise ValueError('cannot sample an empty prompt batch')
    group_size = args.group_size
    if group_size < 1 or args.max_new_tokens < 1 or args.temperature <= 0:
        raise ValueError('group size, max_new_tokens and temperature must be positive')
    width = max(e.prompt.shape[1] for e in encoded)
    n_rows = len(encoded) * group_size
    ids = torch.full((n_rows, width), pad_id, dtype=torch.long, device=device)
    att = torch.zeros_like(ids)
    embeddings, layouts, maps = [], [], []                  # one entry per image, row by row
    for i, e in enumerate(encoded):
        lays, g2w = image_layouts(e.layout), image_maps(e.layout, e.g2w)
        sizes = [lay.num_tokens for lay in lays]
        if e.prompt.shape[0] != 1 or e.embedding.shape[0] != sum(sizes) or len(g2w) != len(lays):
            raise ValueError('invalid encoded prompt or image feature count')
        rows = slice(i * group_size, (i + 1) * group_size)
        ids[rows, -e.prompt.shape[1]:] = e.prompt
        att[rows, -e.prompt.shape[1]:] = 1
        per = [e.embedding] if len(lays) == 1 else list(e.embedding.split(sizes))
        embeddings.extend(per * group_size)
        layouts.extend(lays * group_size)
        maps.extend(g2w * group_size)
    model.eval()
    vision.replay(embeddings, maps, layouts)
    inputs = dict(input_ids=ids, attention_mask=att,
                  mm_token_type_ids=(ids == model.config.image_token_id).int(),
                  image_grid_thw=torch.ones(len(layouts), 3, dtype=torch.long, device=device),   # a row per image
                  pixel_values=torch.zeros(len(layouts), 1, device=device))
    kw = dict(num_return_sequences=1, max_new_tokens=args.max_new_tokens, do_sample=do_sample,
              eos_token_id=stops, pad_token_id=pad_id, use_cache=True)
    if do_sample:
        kw.update(temperature=args.temperature, top_k=0, top_p=1.0, min_p=None, repetition_penalty=1.0)
    if want_logprobs:
        kw.update(return_dict_in_generate=True, output_scores=True)
    try:
        with autocast(device), (
                merged if merged is not None else contextlib.nullcontext()):
            out = model.generate(**inputs, **kw)
        seq = out.sequences if want_logprobs else out
        generated = seq[:, width:]
        stop_t = torch.tensor(stops, device=device)
        comps = []
        for row in generated:
            hit = torch.isin(row, stop_t).nonzero()
            comps.append(row[:int(hit[0]) + 1] if hit.numel() else row)
        logprobs = None
        if want_logprobs:
            # Avoid another [P*G, T, vocab] allocation on top of generate's scores.
            token_lp = torch.stack([
                score.float().log_softmax(-1).gather(1, generated[:, t:t + 1])[:, 0]
                for t, score in enumerate(out.scores)
            ], 1)
            logprobs = [token_lp[i, :c.numel()] for i, c in enumerate(comps)]
        return [(e.prompt, comps[i * group_size:(i + 1) * group_size],
                 logprobs[i * group_size:(i + 1) * group_size] if logprobs is not None else None)
                for i, e in enumerate(encoded)]
    finally:
        vision.emb = None


class RolloutGroup:
    """Coalesce this step's rollouts across ranks, while leaving all training ownership intact."""

    def __init__(self, rank, world, size):
        if size < 2 or world % size:
            raise ValueError('rollout group size must be >= 2 and divide the training world size')
        self.rank, self.size = rank, size
        self.leader = rank // size * size
        self.offset = rank % size
        self.group = None
        # All world ranks must create the same groups in the same order.
        for start in range(0, world, size):
            pg = dist.new_group(list(range(start, start + size)))
            if start == self.leader:
                self.group = pg

    @torch.no_grad()
    def sample(self, model, vision, coll, items, args, stops, pad_id, device,
               want_logprobs=False, merged=None):
        encoded = encode_prompts(model, vision, coll, items, device)
        metadata = [dict(prompt=e.prompt[0].cpu().tolist(), layout=e.layout, g2w=e.g2w,
                         shape=tuple(e.embedding.shape), dtype=e.embedding.dtype) for e in encoded]
        metadata_all = [None] * self.size
        # Only small CPU metadata is pickled; image tensors go through tensor collectives.
        dist.all_gather_object(metadata_all, metadata, group=self.group)
        flat_meta = [e for rank_meta in metadata_all for e in rank_meta]
        dtypes = {e['dtype'] for e in flat_meta}
        hidden = {e['shape'][1] for e in flat_meta}
        if len(dtypes) != 1 or len(hidden) != 1:
            raise RuntimeError('rollout ranks disagree on vision embedding dtype or hidden size')
        sizes = [sum(e['shape'][0] * e['shape'][1] for e in rank_meta) for rank_meta in metadata_all]
        flat = torch.cat([e.embedding.reshape(-1) for e in encoded])
        padded = flat.new_zeros(max(sizes))
        padded[:flat.numel()] = flat
        gathered = [torch.empty_like(padded) for _ in range(self.size)]
        dist.all_gather(gathered, padded, group=self.group)

        n_prompts = len(flat_meta)
        shape = (n_prompts, args.group_size, args.max_new_tokens)
        tokens = torch.full(shape, pad_id, dtype=torch.long, device=device)
        lengths = torch.zeros(shape[:2], dtype=torch.long, device=device)
        lp = torch.zeros(shape, dtype=torch.float32, device=device) if want_logprobs else None
        status = torch.zeros(1, dtype=torch.long, device=device)
        error = None
        if self.rank == self.leader:
            try:
                all_encoded = []
                for rank_meta, features in zip(metadata_all, gathered):
                    start = 0
                    for e in rank_meta:
                        n = e['shape'][0] * e['shape'][1]
                        all_encoded.append(EncodedPrompt(
                            torch.tensor([e['prompt']], dtype=torch.long, device=device),
                            features[start:start + n].view(e['shape']), e['layout'], e['g2w']))
                        start += n
                results = sample_encoded(model, vision, all_encoded, args, stops, pad_id, device,
                                         want_logprobs, merged)
                for i, (_, comps, glp) in enumerate(results):
                    for j, c in enumerate(comps):
                        lengths[i, j] = c.numel()
                        tokens[i, j, :c.numel()] = c
                        if want_logprobs:
                            lp[i, j, :c.numel()] = glp[j]
            except Exception as exc:
                status.fill_(1)
                error = f'{type(exc).__name__}: {exc}'
        # Propagate a leader generation error before peers wait for nonexistent results.
        dist.broadcast(status, src=self.leader, group=self.group)
        if int(status):
            errors = [error]
            dist.broadcast_object_list(errors, src=self.leader, group=self.group)
            raise RuntimeError(f'rollout leader {self.leader} failed: {errors[0]}')
        dist.broadcast(lengths, src=self.leader, group=self.group)
        dist.broadcast(tokens, src=self.leader, group=self.group)
        if want_logprobs:
            dist.broadcast(lp, src=self.leader, group=self.group)
        start = sum(len(m) for m in metadata_all[:self.offset])
        result = []
        for i, e in enumerate(encoded, start):
            comps = [tokens[i, j, :int(lengths[i, j])].clone() for j in range(args.group_size)]
            glp = ([lp[i, j, :int(lengths[i, j])].clone() for j in range(args.group_size)]
                   if want_logprobs else None)
            result.append((e.prompt, comps, glp))
        vision.emb = None
        return result
