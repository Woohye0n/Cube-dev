"""Export the EMA target encoder of a Primus-M I-JEPA checkpoint (run_cube_pretrain.sh) as the Cube encoder file the
fine-tunings load (finetune/common.py CUBE_ENCODER).

--out FILE.pt      a plain dict of the 372 float32 tensors of ck["target_encoder"] (down_projection.* + eva.*) written by
                   torch.save under FILE's own name (written in a temporary directory, then renamed into place).
                   checkpoints/brats_cmp_assets/ours_final_step55495_target_encoder.pt is this export of
                   checkpoints/jepa_primusm_ras2mm_261023/step55495.pt (sha256 4448c5f0...). Provenance: FILE.json.
Checks: the checkpoint is a Primus-M RoPE-only encoder (args), ck["target_encoder"] equals the target_encoder.* tensors of
ck["model"], --expect-step; the written file is read back and compared tensor by tensor; --verify-against FILE compares
with an existing export; --check-build loads it strictly into the fine-tuning models (finetune.segmentation with 4 and 1
input channels, finetune.classification; CPU, no forward).

    python scripts/release/export_jepa_target_encoder.py checkpoints/<run>/step<N>.pt --expect-step N \
        --out <name>_target_encoder.pt --check-build
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

N_TENSORS = 372                       # Primus-M encoder: down_projection + 16 Eva blocks + final norm
ENCODER_ARGS = {"jepa_backbone": "primus", "primus_config": "M", "primus_abs_pos": False}
RECORD_ARGS = ("jepa_backbone", "primus_config", "primus_abs_pos", "reformat_spacing_mm", "reformat_size",
               "vit_drop_path_rate", "epochs", "batch_size", "lr", "seed", "no_degradation", "task_sampling_weights",
               "jepa_ema_momentum_start", "jepa_ema_momentum_end", "data_root")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def differences(a: dict, b: dict, ordered: bool = True) -> list[str]:
    """Empty when a and b have the same keys (in the same order if `ordered`) and equal tensors (dtype, shape, values)."""
    out = []
    if (list(a) != list(b)) if ordered else (set(a) != set(b)):
        out.append(f"keys differ ({'order or set' if ordered else 'set'}): {len(a)} vs {len(b)}")
    for k, x in a.items():
        y = b.get(k)
        if y is None:
            out.append(f"missing {k}")
        elif x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
            out.append(f"tensor differs: {k}")
    return out


def load_target_encoder(src: Path, expect_step: int | None):
    ck = torch.load(src, map_location="cpu", mmap=True, weights_only=False)
    args = ck.get("args") or {}
    bad = {k: args.get(k) for k, v in ENCODER_ARGS.items() if args.get(k) != v}
    if bad:
        raise SystemExit(f"{src}: not a Primus-M RoPE-only JEPA checkpoint, args {bad}")
    step = int(ck["global_step"])
    if expect_step is not None and step != expect_step:
        raise SystemExit(f"{src}: global_step {step} != --expect-step {expect_step}")
    state = {k: v for k, v in ck["target_encoder"].items()}      # plain dict, the checkpoint's key order
    in_model = {k[len("target_encoder."):]: v for k, v in ck["model"].items() if k.startswith("target_encoder.")}
    diff = differences(state, in_model)
    if diff:
        raise SystemExit(f"{src}: ck['target_encoder'] != ck['model'] target_encoder.*: {diff[:5]}")
    if len(state) != N_TENSORS or not all(k.startswith(("down_projection.", "eva.")) for k in state):
        raise SystemExit(f"{src}: expected {N_TENSORS} down_projection.* / eva.* tensors, got {len(state)}")
    if any(v.dtype != torch.float32 for v in state.values()):
        raise SystemExit(f"{src}: non-float32 tensors in the target encoder")
    return ck, state


def save_pt(state: dict, out: Path) -> None:
    """torch.save under out's own basename (the zip archive is named after it), then an atomic rename into place."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        torch.save(state, tmpdir / out.name)
        os.replace(tmpdir / out.name, out)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def build_checks(pt: Path) -> list[str]:
    """Strict loads as the fine-tunings do them (CPU)."""
    from finetune.classification.model import CubeClassifier
    from finetune.common import load_encoder_state, state_sha256
    from finetune.segmentation.model import CubeSegmenter

    ref = torch.load(pt, map_location="cpu", weights_only=True)
    state = load_encoder_state(pt)
    proj = "down_projection.proj.weight"
    lines = []
    m = CubeSegmenter(state, 160, 4, 3)                                       # BraTS: 4 modalities, 3 regions
    sd = m.encoder.state_dict()
    if not torch.equal(sd[proj], ref[proj].repeat(1, 4, 1, 1, 1) / 4):
        raise SystemExit("segmentation (4 channels): widened patch embedding != pretrained kernel / 4")
    if differences({k: v for k, v in ref.items() if k != proj}, {k: v for k, v in sd.items() if k != proj}, False):
        raise SystemExit("segmentation (4 channels): encoder tensors differ from the export")
    lines.append(f"segmentation CubeSegmenter (4 channels) strict load OK, encoder {state_sha256(m.encoder)[:12]}")
    del m
    for permute in (True, False):
        m = CubeSegmenter(state, 160, 1, 8, permute=permute)
        if differences(ref, m.encoder.state_dict(), False):
            raise SystemExit("segmentation (1 channel): encoder tensors differ from the export")
        lines.append(f"segmentation CubeSegmenter (1 channel, permute {permute}) strict load OK, encoder == export")
        del m
    m = CubeClassifier(state, 128, 3)
    if differences(ref, m.encoder.state_dict(), False):
        raise SystemExit("classification: encoder tensors differ from the export")
    lines.append("classification CubeClassifier strict load OK, encoder == export")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", type=Path, help="JEPA checkpoint (stepN.pt)")
    ap.add_argument("--out", type=Path, required=True, help="the encoder .pt")
    ap.add_argument("--expect-step", type=int, default=None)
    ap.add_argument("--verify-against", type=Path, default=None, help="an existing export to compare with")
    ap.add_argument("--check-build", action="store_true", help="strict loads into the fine-tuning models (CPU)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing --out")
    a = ap.parse_args()
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    if a.out.exists() and not a.force:
        raise SystemExit(f"{a.out} exists (use --force to overwrite)")

    t0 = time.time()
    src = a.ckpt.resolve()
    ck, state = load_target_encoder(src, a.expect_step)
    step = int(ck["global_step"])
    print(f"[export] {src}: global_step {step}, epoch {ck.get('epoch')}, {len(state)} tensors, "
          f"{sum(v.numel() for v in state.values()):,} parameters", flush=True)
    src_sha = sha256(src)
    save_pt(state, a.out)
    back = torch.load(a.out, map_location="cpu", weights_only=True)
    diff = differences(state, back)
    if diff:
        raise SystemExit(f"{a.out}: read-back differs: {diff[:5]}")
    out_sha = sha256(a.out)
    print(f"[export] {a.out}: sha256 {out_sha}, read back == ck['target_encoder'] ({len(state)} tensors)", flush=True)
    if a.verify_against is not None:
        ref = torch.load(a.verify_against, map_location="cpu", weights_only=True)
        diff = differences(ref, back)
        if diff:
            raise SystemExit(f"--verify-against {a.verify_against}: {len(diff)} differences, e.g. {diff[:5]}")
        print(f"[export] equals {a.verify_against} tensor by tensor (keys, order, dtype, shape, values); "
              f"bytes {'identical' if sha256(a.verify_against) == out_sha else 'differ (file name / format only)'}",
              flush=True)
    args = ck.get("args") or {}
    atomic_json(a.out.with_suffix(".json"), {
        "source": str(src), "source_sha256": src_sha, "global_step": step, "epoch": ck.get("epoch"),
        "val_loss": ck.get("val_loss"), "tower": "target_encoder (EMA)",
        "encoder": "Primus-M / RoPE only (down_projection + eva)", "tensors": len(state), "sha256": out_sha,
        "pretraining_args": {k: args.get(k) for k in RECORD_ARGS},
        "exported": time.strftime("%FT%TZ", time.gmtime()), "exporter": "scripts/release/export_jepa_target_encoder.py"})
    if a.check_build:
        for line in build_checks(a.out):
            print(f"[check] {line}", flush=True)
    print(f"[export] done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
