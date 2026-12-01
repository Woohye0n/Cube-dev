from __future__ import annotations

from collections.abc import Sequence

import torch

__all__ = ["apply_rope3d", "resolve_rope_dim_each"]


def resolve_rope_dim_each(head_dim: int) -> int:
    return (int(head_dim) // 6) * 2


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).reshape_as(x)


def _build_rope_cos_sin(
    size: int,
    rope_dim: int,
    base: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / float(rope_dim))
    )
    positions = torch.arange(size, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    freqs = torch.repeat_interleave(freqs, repeats=2, dim=-1)
    return freqs.cos().to(dtype=dtype), freqs.sin().to(dtype=dtype)


def _apply_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


def apply_rope3d(
    x: torch.Tensor,
    window_size: Sequence[int],
    rope_dim_each: int,
    rope_base: float,
) -> torch.Tensor:
    if len(window_size) != 3 or rope_dim_each <= 0:
        return x

    wd, wh, ww = (int(window_size[0]), int(window_size[1]), int(window_size[2]))
    b, num_heads, tokens, head_dim = x.shape
    expected_tokens = wd * wh * ww
    if tokens != expected_tokens:
        raise ValueError(
            f"3D RoPE expected tokens={expected_tokens} from window_size={tuple(window_size)}, got tokens={tokens}."
        )

    rope_dims = 3 * rope_dim_each
    if rope_dims > head_dim:
        raise ValueError(f"3D RoPE needs {rope_dims} head dims, but head_dim={head_dim}.")

    x = x.view(b, num_heads, wd, wh, ww, head_dim)
    x_d = x[..., :rope_dim_each]
    x_h = x[..., rope_dim_each : 2 * rope_dim_each]
    x_w = x[..., 2 * rope_dim_each : 3 * rope_dim_each]
    x_tail = x[..., 3 * rope_dim_each :]

    cos_d, sin_d = _build_rope_cos_sin(wd, rope_dim_each, rope_base, x.device, x.dtype)
    cos_h, sin_h = _build_rope_cos_sin(wh, rope_dim_each, rope_base, x.device, x.dtype)
    cos_w, sin_w = _build_rope_cos_sin(ww, rope_dim_each, rope_base, x.device, x.dtype)

    x_d = _apply_rope_1d(
        x_d,
        cos_d.view(1, 1, wd, 1, 1, rope_dim_each),
        sin_d.view(1, 1, wd, 1, 1, rope_dim_each),
    )
    x_h = _apply_rope_1d(
        x_h,
        cos_h.view(1, 1, 1, wh, 1, rope_dim_each),
        sin_h.view(1, 1, 1, wh, 1, rope_dim_each),
    )
    x_w = _apply_rope_1d(
        x_w,
        cos_w.view(1, 1, 1, 1, ww, rope_dim_each),
        sin_w.view(1, 1, 1, 1, ww, rope_dim_each),
    )
    x = torch.cat((x_d, x_h, x_w, x_tail), dim=-1)
    return x.view(b, num_heads, tokens, head_dim)
