"""Copy of an I-JEPA pretraining checkpoint without its optimizer state (user 2026-11-21: the weight files of Cube, Cube-VL,
Cube-RL and the vanilla I-JEPA without optimizers, in one archive): every other entry kept as it is (model = context encoder +
predictor, target_encoder, context_encoder, scheduler, epoch, global_step, best_val, args, val_loss); the copy is read back and
every tensor compared with the source (torch.equal), every other entry by ==.
    python strip_optimizer.py <src.pt> <dst.pt>"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
out = {k: v for k, v in ck.items() if k != "optimizer"}
torch.save(out, dst)
back = torch.load(dst, map_location="cpu", weights_only=False, mmap=True)


def same(a, b) -> bool:
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


if list(back) != [k for k in ck if k != "optimizer"] or not all(same(out[k], back[k]) for k in out):
    raise SystemExit(f"[fatal] {dst} differs from {src} without its optimizer")
n = sum(t.numel() for k in ("model", "target_encoder") for t in out[k].values())
print(f"{dst}: keys {list(back)}; model + target_encoder {n:,} parameters; equal to the source", flush=True)
