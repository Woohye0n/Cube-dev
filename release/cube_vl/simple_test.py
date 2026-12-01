"""Cube-VL simple test: one CT / MRI NIfTI + one instruction -> the model's text (greedy)."""
from __future__ import annotations

import argparse
import re
import time

import torch

from cube_vl.data import IMAGE_PLACEHOLDER, layout_of, load_volume
from cube_vl.generate import Generator, vision3d_module
from cube_vl.load import load_cube_vl, read_args
from cube_vl.model import thumbnail_is_tile

RELEASE = "/path/to/cube_vl"
CT = "/path/to/ct.nii.gz"
PROMPT = "Describe the abdomen findings on this CT."
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", default=RELEASE, help="the safetensors release directory (cube_vl)")
    p.add_argument("--base-model", default=None,
                   help="Qwen3.5-4B hub id or local snapshot (default: cube_vl_args.json's model_id)")
    p.add_argument("--ct", default=CT, help="a CT or MRI volume (.nii / .nii.gz with its affine; CT in HU)")
    p.add_argument("--prompt", default=PROMPT, help="the instruction (the user text after the image)")
    p.add_argument("--max-new-tokens", type=int, default=256, help="maximum number of generated tokens")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=tuple(DTYPES), default="bf16", help="model dtype")
    p.add_argument("--threads", type=int, default=0, help="CPU threads (torch.set_num_threads); 0 = torch's default")
    return p.parse_args()


def main():
    a = parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    t0 = time.time()
    model, processor, info = load_cube_vl(a.release, base_model=a.base_model, device=device, dtype=DTYPES[a.dtype])
    t_load = time.time() - t0
    print(f"[load] Cube-VL from {info['release']}\n       base {info['base_model']}, "
          f"{info['dtype']} on {info['device']}, attention {info['attn']}, torch threads {torch.get_num_threads()}\n"
          f"       {info['tensors_loaded']} tensors loaded ({info['tensors_stored']} stored + lm_head.weight tied: "
          f"{info['lm_head_tied']}), {info['missing']} missing, {info['unexpected']} unexpected, "
          f"{info['parameters']:,} parameters ({t_load:.1f} s)", flush=True)

    t1 = time.time()
    max_tiles, layout_kw = layout_of(read_args(a.release))
    vol, g2w, layout = load_volume(a.ct, max_tiles, layout_kw)
    t_pre = time.time() - t1
    n_tiles = int(torch.tensor(layout.tiles).prod())
    from_tile = vision3d_module(model).thumb_from_tile and thumbnail_is_tile(layout)
    print(f"[input] {a.ct}\n        scan volume {tuple(vol.shape[1:])}, foreground {layout.box_mm[0]:.0f} x "
          f"{layout.box_mm[1]:.0f} x {layout.box_mm[2]:.0f} mm (S x R x A) -> tiles {layout.tiles[0]} x "
          f"{layout.tiles[1]} x {layout.tiles[2]} (S x R x A) of 160^3 at 2 mm, thumbnail 160^3 at "
          f"{layout.thumb_spacing:.2f} mm{' (= its tile)' if from_tile else ''}\n        visual tokens "
          f"{layout.num_tokens} = {layout.n_queries} thumbnail (Q-Former) + {len(layout.cells)} grid cells of "
          f"{16 * layout.merge} mm (of {int(torch.tensor(layout.canvas_cells).prod())} on the canvas) "
          f"({t_pre:.1f} s)", flush=True)

    G = Generator(model, processor, device)
    conv = [{"role": "user", "content": IMAGE_PLACEHOLDER + "\n" + a.prompt}]
    chat = G.coll.render(conv, layout.num_tokens, with_answer=False)
    shown = re.sub(r"(<\|image_pad\|>)+", lambda m: f"<|image_pad|> x {m.group(0).count('<|image_pad|>')}", chat)
    print(f"[prompt] {a.prompt}\n[chat] {shown!r}", flush=True)

    t2 = time.time()
    G.cache.encode(model, vol, g2w, layout, device)
    t_vis = time.time() - t2
    print(f"[vision] {n_tiles} tile(s) + {'no separate' if from_tile else '1'} thumbnail through the encoder -> "
          f"{layout.num_tokens} embeddings ({t_vis:.1f} s)", flush=True)

    t3 = time.time()
    text, n_new, n_img, n_in = G(conv, layout, vol, g2w, a.max_new_tokens)
    t_gen = time.time() - t3
    print(f"[generate] {n_new} new tokens (max {a.max_new_tokens}) after {n_in} input tokens ({n_img} image) in "
          f"{t_gen:.1f} s ({n_new / max(t_gen, 1e-9):.2f} tokens/s)", flush=True)
    print(f"[output]\n{text}", flush=True)
    print(f"[time] load {t_load:.1f} s, preprocess {t_pre:.1f} s, vision {t_vis:.1f} s, generate {t_gen:.1f} s, "
          f"total {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
