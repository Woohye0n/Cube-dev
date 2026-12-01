"""Load Cube-VL (Cube encoder + Qwen3.5-4B) from its safetensors release."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .data import vision_kw
from .generate import vision3d_module
from .model import QWEN35_REVISION, build_qwen35_3d, state_dict_file


def read_args(release_dir) -> dict:
    """The release's model and layout settings (cube_vl_args.json)."""
    return json.loads((Path(release_dir) / "cube_vl_args.json").read_text())


def load_cube_vl(release_dir, base_model: str | None = None, encoder: str | None = None, device="cpu",
                 dtype: torch.dtype = torch.bfloat16, attn: str | None = None):
    """Cube-VL from release_dir -> (model, processor, info); base_model: a Qwen3.5-4B hub id or local snapshot."""
    from safetensors.torch import load_file

    t0 = time.time()
    release = Path(release_dir)
    cargs = read_args(release)
    if cargs.get("backbone") != "qwen35":
        raise SystemExit(f"[fatal] {release}: not a Cube-VL release (backbone {cargs.get('backbone')!r})")
    model_id = base_model or cargs["model_id"]
    attn = attn or cargs.get("attn") or "sdpa"
    vis_kw = vision_kw(cargs)
    model, processor = build_qwen35_3d(model_id, encoder_ckpt=None, dtype=dtype, attn_implementation=attn,
                                       grad_checkpointing=False, **vis_kw)
    if encoder:
        vision3d_module(model).encoder.load_state_dict(state_dict_file(encoder), strict=True)

    index = json.loads((release / "model.safetensors.index.json").read_text())
    tied = dict((index.get("metadata") or {}).get("tied_weights") or {})
    want = set(model.state_dict())
    loaded, unexpected, stored = set(), [], 0
    for shard in sorted(set(index["weight_map"].values())):
        sd = load_file(str(release / shard))
        stored += len(sd)
        for key, src in tied.items():
            if src in sd:
                sd[key] = sd[src]
        _, unexp = model.load_state_dict(sd, strict=False)
        unexpected += unexp
        loaded |= set(sd) - set(unexp)
        del sd
    missing = sorted(want - loaded)
    if missing or unexpected:
        raise SystemExit(f"[fatal] {release}: {len(missing)} model tensor(s) missing from the release (e.g. "
                         f"{missing[:3]}), {len(unexpected)} release tensor(s) the model lacks (e.g. {unexpected[:3]})")
    lm = model.get_output_embeddings().weight
    emb = model.get_input_embeddings().weight
    for prm in model.parameters():
        prm.requires_grad_(False)
    model.config.use_cache = True
    model.eval()
    model.to(device)
    info = {"release": str(release), "base_model": model_id,
            "attn": attn, "dtype": str(dtype).replace("torch.", ""), "device": str(device), "vision": vis_kw,
            "encoder_file": encoder or None, "tensors_stored": stored, "tensors_loaded": len(loaded),
            "tied": tied, "lm_head_tied": lm.data_ptr() == emb.data_ptr(), "missing": len(missing),
            "unexpected": len(unexpected), "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": round(time.time() - t0, 1)}
    return model, processor, info


__all__ = ["QWEN35_REVISION", "read_args", "load_cube_vl"]
