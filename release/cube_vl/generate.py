"""Greedy Cube-VL generation: the vision embeddings once per volume (VisionCache), then model.generate (Generator)."""
from __future__ import annotations

import re

import torch

from .data import Qwen35Collator
from .model import set_volume_context

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


MODEL_KEYS = ("input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw", "mm_token_type_ids")


def vision3d_module(model):
    m = model.module if hasattr(model, "module") else model
    while not hasattr(m, "vision3d") and hasattr(m, "model"):
        m = m.model
    return m.vision3d


class VisionCache:
    """Wraps the vision module: its output for the current volume is computed once, replayed for every prompt."""

    def __init__(self, model):
        self.vis = vision3d_module(model)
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
        multi = isinstance(layout, (list, tuple))
        volumes = (vol if multi else vol.unsqueeze(0)).to(device)
        g2ws, lays = (list(g2w), list(layout)) if multi else ([g2w], [layout])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            emb = self._orig(volumes, g2ws, lays)
        if [e.shape[0] for e in emb] != [x.num_tokens for x in lays]:
            raise RuntimeError(f"vision gave {[e.shape[0] for e in emb]} tokens, layouts expect "
                               f"{[x.num_tokens for x in lays]}")
        self.embeds = emb
        set_volume_context(model, volumes, g2ws, lays)


class Generator:
    """Greedy batch-1 generation through the chat collator (train=False)."""

    def __init__(self, model, processor, device):
        self.model, self.device = model, device
        self.keys = [k for k in MODEL_KEYS if k != "labels"]
        self.coll = Qwen35Collator(processor, train=False)
        self.tok = processor.tokenizer
        self.cache = VisionCache(model)
        self.gen_kw = dict(do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                           pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None
                           else self.tok.eos_token_id)
        stop = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")]
        self.gen_kw["eos_token_id"] = stop

    @torch.no_grad()
    def __call__(self, conv, layout, vol, g2w, max_new_tokens: int, image_labels=None):
        item = {"volume": vol, "g2w": g2w, "layout": layout, "conversations": conv}
        if image_labels is not None:
            item["image_labels"] = image_labels
        b = self.coll([item])
        n_img = int((b["input_ids"] == self.coll.image_id).sum())
        want = sum(x.num_tokens for x in layout) if isinstance(layout, (list, tuple)) else layout.num_tokens
        if n_img != want:
            raise RuntimeError(f"{n_img} image tokens, layout(s) {want}")
        inp = {k: b[k].to(self.device) for k in self.keys}
        gen = self.model.generate(**inp, max_new_tokens=max_new_tokens, **self.gen_kw)
        new = gen[0, b["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        text = THINK_RE.sub("", text)
        return text.strip(), int(new.shape[0]), n_img, b["input_ids"].shape[1]


__all__ = ["THINK_RE", "MODEL_KEYS", "vision3d_module", "VisionCache", "Generator"]
