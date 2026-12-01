"""Export Cube (the I-JEPA Primus-M encoder) and Cube-VL (that encoder + Qwen3.5-4B, SFT 3 epochs) as safetensors release
folders for the private Hugging Face repos wooohyeooon/Cube and wooohyeooon/Cube-VL (user 2026-11-13 ~21:2x KST: "qwen3.5
기반으로 만든 3ep 결과 cube-vl이랑 vision model cube 가중치를 huggingface에 비공개로 각각 올려줘"). Rebuilt 2026-11-16 (user:
weights only, a one-paragraph README, no development notes or local paths in the json files; then no SHA256SUMS and no
training_info.json; then, by the same standard, no epochs, volume counts or dataset names in the READMEs, no step or epochs
in config.json, no step in the index and no training-only keys (llm, max_length) in cube_vl_args.json); after each round
the two repos were deleted and uploaded again from these folders:

    python3 scripts/hf_xfer.py rm-repo Cube Cube-VL
    python3 scripts/hf_xfer.py --repo wooohyeooon/Cube put . checkpoints/hf_release/cube/* --message "Upload Cube" --no-sums
    python3 scripts/hf_xfer.py --repo wooohyeooon/Cube-VL put . checkpoints/hf_release/cube_vl/* --max-gib 3 \
        --message "Upload Cube-VL" --no-sums
    python3 scripts/hf_xfer.py --repo wooohyeooon/Cube-RL-KL put . checkpoints/hf_release/cube_rl_kl/* --max-gib 3 \
        --message "Upload Cube-RL-KL" --no-sums

Cube-RL-KL (user 2026-11-19: the page's "Cube-RL (KL)" row, uploaded private) is the reference-KL GRPO's step15268.pt
over Cube-VL, exported as Cube-VL is (same tensors, names, shards, cube_vl_args.json and preprocess.py).
Vanilla-I-JEPA (user 2026-11-21: "vanilla i-jepa 가중치 허깅페이스에 올려놔줘") is the plain I-JEPA of 2026-11-19
(run_cube_pretrain.sh NO_DEGRADATION=1: context and target encoders both see the clean volume), its EMA target encoder
exported as Cube's:

    python3 scripts/hf_xfer.py --repo wooohyeooon/Vanilla-I-JEPA put . checkpoints/hf_release/vanilla_ijepa/* \
        --message "Upload Vanilla-I-JEPA" --no-sums

(put still compares every file's remote sha256 and size with the local one).

  cube:    checkpoints/brats_cmp_assets/ours_final_step55495_target_encoder.pt (EMA target encoder, step 55,495)
           -> checkpoints/hf_release/cube/{cube_encoder.safetensors, config.json, preprocess.py, README.md}
  vanilla-ijepa: checkpoints/brats_cmp_assets/ours_clean1ep_target_encoder.pt (EMA target encoder of
           checkpoints/jepa_primusm_ras2mm_clean1ep_261119/step11099.pt)
           -> checkpoints/hf_release/vanilla_ijepa/{vanilla_ijepa_encoder.safetensors, config.json, preprocess.py, README.md}
  cube-vl: checkpoints/vlm_q35p_qwen35_sft/step11734.pt (train.py --llm full SFT at 3 epochs)
           -> checkpoints/hf_release/cube_vl/{model-0000k-of-0000n.safetensors (<= 1.9 GiB each but the 2.37 GiB embedding),
              model.safetensors.index.json, cube_vl_args.json, preprocess.py, README.md}
  cube-rl-kl: checkpoints/vlm_q35p_qwen35_grpo_full_pen025_nf25_kl1/step15268.pt (grpo.py --kl-coef 1 over step11734.pt)
           -> checkpoints/hf_release/cube_rl_kl/ (the cube_vl layout)

Weights only: the encoder state dict and the SFT's trained tensors, exactly as stored (fp32, no cast); no optimizer state
(step55495.pt's AdamW state is not exported; the SFT file holds none). The tied lm_head (= embed_tokens, one tensor under
both keys) is written once, under embed_tokens; the index metadata names the tie. The vision module's tensors are renamed
model.octo3d.* -> model.vision3d.* (the release code's Vision3D; user 2026-11-16: "배포코드랑 가중치 둘다 바꿔"), the
rest keep their names. Every tensor is read back and compared with the source (torch.equal) before the folder is declared
done. cube_vl_args.json holds the arguments the release loader reads (/home/jovyan/data-1/woohyeon/Cube:
cube_vl/load.py, data.vision_kw / layout_of), typed as in the checkpoint, with the base model as its hub id and revision.
preprocess.py = scripts/release/hf_release_preprocess.py (the documented source of the CT / MRI pipeline of pretraining
and of the VLM: equal to cube's load_and_preprocess_volume + reformat_to_ras and to finetune/cube_vl/dataset.load_octo
on an AMOS-MM CT and an MR-RATE T1w, 2026-11-13; its loader-grid names are scan-grid names since 2026-11-16) without its
comments and docstrings (user 2026-11-16: "주석도 싹다
지우고 올려"; strip_comments checks that the code is unchanged); the release code's cube/preprocess.py is that same
comment-free file since 2026-11-16 ("그쪽도 지워"). --docs-only rewrites every
file but the weights (the Cube encoder file is still compared with its source, the Cube-VL index with the checkpoint's
keys).

    python scripts/release/export_hf_release.py cube [--docs-only]
    python scripts/release/export_hf_release.py vanilla-ijepa [--docs-only]
    python scripts/release/export_hf_release.py cube-vl [--docs-only]
    python scripts/release/export_hf_release.py cube-rl-kl [--docs-only]
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import tokenize
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "checkpoints" / "hf_release"
CUBE_SRC = REPO / "checkpoints" / "brats_cmp_assets" / "ours_final_step55495_target_encoder.pt"
VANILLA_SRC = REPO / "checkpoints" / "brats_cmp_assets" / "ours_clean1ep_target_encoder.pt"
VL_SRC = REPO / "checkpoints" / "vlm_q35p_qwen35_sft" / "step11734.pt"
RLKL_SRC = REPO / "checkpoints" / "vlm_q35p_qwen35_grpo_full_pen025_nf25_kl1" / "step15268.pt"
PREPROCESS = REPO / "scripts" / "release" / "hf_release_preprocess.py"
SHARD_BYTES = int(1.9 * 2 ** 30)
TIED = ("lm_head.weight", "model.language_model.embed_tokens.weight")
#: the training code's vision module (cube/vlm/cube_vl.py inner.octo3d) under its release name
VISION_KEYS = ("model.octo3d.", "model.vision3d.")
QWEN35_HUB = "Qwen/Qwen3.5-4B"
QWEN35_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
PRIMUS_M = dict(embed_dim=864, patch_embed_size=[8, 8, 8], eva_depth=16, eva_numheads=12, use_abs_pos_embed=False,
                use_rot_pos_emb=True, drop_path_rate=0.0, init_values=0.1, scale_attn_inner=True, num_register_tokens=0)
#: cube_vl_args.json: the checkpoint's args the release loader reads (after backbone, model_id and model_revision)
VL_ARG_KEYS = ("attn", "max_tiles", "grid_merge", "no_thumbnail", "thumb_from_tile", "keep_all_cells", "tile_rule",
               "raster")

CUBE_README = (
    "# Cube\n\n"
    "Cube is a 3D CT and MRI image encoder (a Primus-M vision transformer, 144.1M parameters) pretrained on CT and MRI "
    "volumes with a degradation-robust I-JEPA objective: the context encoder sees synthetically degraded scans (CT low "
    "dose, metal, motion and thick slices; MRI motion, B0 and B1 inhomogeneity, Gibbs ringing and thick slices) and "
    "predicts the target encoder's embeddings of the clean volume. This repository holds the EMA target encoder "
    "(`cube_encoder.safetensors`, fp32): it takes a single-channel volume in RAS+ orientation at 2 mm isotropic spacing "
    "with intensities scaled to [0, 1] (`preprocess.py`) and returns one 864-dimensional token per 8 x 8 x 8 voxel "
    "patch.\n")

VANILLA_README = (
    "# Vanilla-I-JEPA\n\n"
    "Vanilla-I-JEPA is a 3D CT and MRI image encoder with the architecture of Cube (a Primus-M vision transformer, "
    "144.1M parameters), pretrained with the plain I-JEPA objective on clean CT and MRI volumes: unlike Cube's, its "
    "context encoder sees the same clean scan as the target encoder, without degradation synthesis. This repository "
    "holds the EMA target encoder (`vanilla_ijepa_encoder.safetensors`, fp32): it takes a single-channel volume in RAS+ "
    "orientation at 2 mm isotropic spacing with intensities scaled to [0, 1] (`preprocess.py`) and returns one "
    "864-dimensional token per 8 x 8 x 8 voxel patch.\n")
#: the exported encoders: source, release folder, weight file, name in config.json, objective, README
ENC_TARGETS = {"cube": (CUBE_SRC, "cube", "cube_encoder.safetensors", "Cube",
                        "I-JEPA with degradation synthesis (EMA target encoder)", CUBE_README),
               "vanilla-ijepa": (VANILLA_SRC, "vanilla_ijepa", "vanilla_ijepa_encoder.safetensors", "Vanilla-I-JEPA",
                                 "I-JEPA without degradation synthesis (EMA target encoder)", VANILLA_README)}

VL_README = (
    "# Cube-VL\n\n"
    "Cube-VL is a 3D CT and MRI vision-language model that connects the Cube encoder to Qwen3.5-4B: each volume enters "
    "the LLM as a thumbnail of the whole scan, summarized into 64 tokens by a Q-Former, plus 2 mm tiles merged into one "
    "token per 32 mm cell, placed with 3D M-RoPE positions. All 4.43B parameters were fine-tuned for 3D radiology report "
    "generation and visual question answering. This repository holds the fp32 weights in safetensors shards, with the "
    "vision settings in `cube_vl_args.json` and the CT / MRI preprocessing in `preprocess.py`.\n")

RLKL_README = (
    "# Cube-RL-KL\n\n"
    "Cube-RL-KL is Cube-VL (the Cube 3D CT and MRI encoder connected to Qwen3.5-4B) further trained with group relative "
    "policy optimization (GRPO) for 3D radiology report generation: the reward scores the findings the model lists "
    "against the reference, and a KL penalty keeps the policy close to Cube-VL. The architecture, the vision settings "
    "(`cube_vl_args.json`) and the CT / MRI preprocessing (`preprocess.py`) are Cube-VL's; this repository holds all "
    "4.43B parameters as fp32 weights in safetensors shards.\n")
#: the exported VLMs: source checkpoint, its step, release folder, README
VL_TARGETS = {"cube-vl": (VL_SRC, 11734, "cube_vl", VL_README),
              "cube-rl-kl": (RLKL_SRC, 15268, "cube_rl_kl", RLKL_README)}


def check_same(src: dict, written: dict) -> None:
    missing = sorted(set(src) - set(written))
    extra = sorted(set(written) - set(src))
    if missing or extra:
        raise SystemExit(f"[fatal] keys differ: missing {missing[:3]}, extra {extra[:3]}")
    bad = [k for k in src if src[k].dtype != written[k].dtype or not torch.equal(src[k], written[k])]
    if bad:
        raise SystemExit(f"[fatal] {len(bad)} tensors differ after the round trip, e.g. {bad[:3]}")


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def _docstrings(tree) -> list:
    """(owner, docstring statement) of the module, every class and every function that has one."""
    return [(n, n.body[0]) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)
            and isinstance(n.body[0].value.value, str)]


def strip_comments(src: str) -> str:
    """Python source without its comments and docstrings, the rest of every line as it was (a module of only a
    docstring becomes empty); an argparse description that read the module docstring (description=__doc__ or its first
    line) gets that text as a literal. [fatal] if the code reads __doc__ otherwise, if the result's AST is not the
    source's without its docstrings, or if a comment is left."""
    doc = ast.get_docstring(ast.parse(src), clean=False) or ""
    src = src.replace('description=__doc__.split("\\n")[0]', f"description={doc.split(chr(10))[0]!r}")
    src = re.sub(r"description=__doc__(?![\w.])", lambda m: f"description={doc!r}", src)
    tree = ast.parse(src)
    if any(isinstance(n, ast.Name) and n.id == "__doc__" for n in ast.walk(tree)):
        raise SystemExit("[fatal] strip_comments: the code reads __doc__")
    drop = set()
    docs = _docstrings(tree)
    for owner, d in docs:
        if len(owner.body) == 1 and not isinstance(owner, ast.Module):
            raise SystemExit(f"[fatal] strip_comments: line {d.lineno} is a body of only a docstring")
        drop.update(range(d.lineno - 1, d.end_lineno))
    cut = {t.start[0] - 1: t.start[1] for t in tokenize.generate_tokens(io.StringIO(src).readline)
           if t.type == tokenize.COMMENT}
    out = []
    for i, line in enumerate(src.splitlines(keepends=True)):
        if i in drop:
            continue
        if i in cut:
            line = line[:cut[i]].rstrip()
            if not line:
                continue
            line += "\n"
        out.append(line)
    text = re.sub(r"\n{4,}", "\n\n\n", "".join(out)).lstrip("\n")
    for owner, _ in docs:                                              # the reference: the source without docstrings
        owner.body = owner.body[1:]
    left = [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
    if ast.dump(ast.parse(text)) != ast.dump(tree) or left:
        raise SystemExit(f"[fatal] strip_comments: the code changed or {len(left)} comment(s) are left")
    return text


def export_encoder(docs_only: bool = False, what: str = "cube") -> None:
    src, sub, weights, name, objective, readme = ENC_TARGETS[what]
    out = OUT / sub
    out.mkdir(parents=True, exist_ok=True)
    sd = torch.load(src, map_location="cpu", weights_only=True)
    sd = {k: v.contiguous() for k, v in sd.items()}
    if not docs_only:
        save_file(sd, str(out / weights), metadata={"format": "pt"})
    check_same(sd, load_file(str(out / weights)))
    n = sum(v.numel() for v in sd.values())
    write_json(out / "config.json", {
        "name": name, "architecture": "Primus-M (dynamic_network_architectures Primus)", "primus_kwargs": PRIMUS_M,
        "input_channels": 1, "input_size": [160, 160, 160], "spacing_mm": 2.0, "orientation": "RAS+",
        "array_axes": "(S, R, A)", "intensity": "per-volume percentiles p0.5 / p99.5 -> [0, 1], clipped (CT and MRI)",
        "objective": objective, "parameters": n, "dtype": "float32"})
    (out / "preprocess.py").write_text(strip_comments(PREPROCESS.read_text()))
    (out / "README.md").write_text(readme)
    print(f"{what}: {len(sd)} tensors, {n:,} parameters -> {out}")


def vl_args(args: dict) -> dict:
    """cube_vl_args.json from the checkpoint's (typed) args: the base model as hub id + revision, then VL_ARG_KEYS."""
    if Path(str(args["model_id"])).name != QWEN35_REVISION:
        raise SystemExit(f"[fatal] the checkpoint's base model {args['model_id']} is not revision {QWEN35_REVISION}")
    return {"backbone": args["backbone"], "model_id": QWEN35_HUB, "model_revision": QWEN35_REVISION,
            **{k: args[k] for k in VL_ARG_KEYS}}


def export_cube_vl(docs_only: bool = False, what: str = "cube-vl") -> None:
    src, step, sub, readme = VL_TARGETS[what]
    out = OUT / sub
    out.mkdir(parents=True, exist_ok=True)
    blob = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    sd, args = blob["trainable"], blob["args"]
    if int(blob["step"]) != step or args.get("backbone") != "qwen35" or args.get("llm") != "full":
        raise SystemExit(f"[fatal] {src}: step {blob['step']}, backbone {args.get('backbone')}, llm {args.get('llm')}")
    head, emb = (sd[k] for k in TIED)
    if head.data_ptr() != emb.data_ptr():
        raise SystemExit("[fatal] lm_head is not tied to embed_tokens in this checkpoint")
    old_vis, new_vis = VISION_KEYS
    keep = {(new_vis + k[len(old_vis):] if k.startswith(old_vis) else k): v for k, v in sd.items() if k != TIED[0]}
    if len(keep) != len(sd) - 1 or not any(k.startswith(new_vis) for k in keep):
        raise SystemExit(f"[fatal] {src}: no {old_vis}* tensors to rename, or a renamed key collides")
    if docs_only:                                                      # the weights as they are: their index re-read
        old = json.loads((out / "model.safetensors.index.json").read_text())
        weight_map, total = old["weight_map"], int(old["metadata"]["total_size"])
        if set(weight_map) != set(keep) or total != sum(v.numel() * v.element_size() for v in keep.values()):
            raise SystemExit(f"[fatal] --docs-only: the index in {out} does not match {src}")
    else:
        shards, cur, size = [], {}, 0
        for k, v in keep.items():
            b = v.numel() * v.element_size()
            if cur and size + b > SHARD_BYTES:
                shards.append(cur)
                cur, size = {}, 0
            cur[k] = v
            size += b
        shards.append(cur)
        names = [f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors" for i in range(len(shards))]
        for p in out.glob("model-*-of-*.safetensors"):                 # a previous export with another shard count
            if p.name not in names:
                p.unlink()
        weight_map, total = {}, 0
        for name, sh in zip(names, shards):
            tmp = out / (name + ".tmp")
            save_file({k: v.contiguous() for k, v in sh.items()}, str(tmp), metadata={"format": "pt"})
            os.replace(tmp, out / name)
            check_same(sh, load_file(str(out / name)))
            for k, v in sh.items():
                weight_map[k] = name
                total += v.numel() * v.element_size()
            print(f"  {name}: {len(sh)} tensors, {(out / name).stat().st_size / 2 ** 30:.2f} GiB, checked", flush=True)
    write_json(out / "model.safetensors.index.json",
               {"metadata": {"total_size": total, "tied_weights": {TIED[0]: TIED[1]}, "dtype": "float32"},
                "weight_map": dict(sorted(weight_map.items()))})
    write_json(out / "cube_vl_args.json", vl_args(args))
    (out / "training_info.json").unlink(missing_ok=True)              # dropped from the release (user 2026-11-16)
    (out / "preprocess.py").write_text(strip_comments(PREPROCESS.read_text()))
    (out / "README.md").write_text(readme)
    n = sum(v.numel() for v in keep.values())
    print(f"{what}: {len(keep)} tensors ({TIED[0]} tied), {n:,} parameters, "
          f"{len(set(weight_map.values()))} shards -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=[*ENC_TARGETS, *VL_TARGETS])
    ap.add_argument("--docs-only", action="store_true", help="rewrite every file but the weights")
    a = ap.parse_args()
    export_encoder(a.docs_only, a.what) if a.what in ENC_TARGETS else export_cube_vl(a.docs_only, a.what)


if __name__ == "__main__":
    main()
