"""CLI helpers shared across entry scripts."""

from __future__ import annotations

import argparse
from typing import Any


def parse_bool_arg(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def resolve_conditioning_flags(
    config: argparse.Namespace | dict[str, Any],
) -> tuple[bool, bool]:
    """Resolve (use_observed_conditioning, use_mask_conditioning) from args or dict,
    handling the legacy ``--use-observed-mask-conditioning`` alias."""
    if isinstance(config, argparse.Namespace):
        observed_value = getattr(config, "use_observed_conditioning", None)
        mask_value = getattr(config, "use_mask_conditioning", None)
        legacy_value = getattr(config, "use_observed_mask_conditioning", None)
    else:
        observed_value = config.get("use_observed_conditioning")
        mask_value = config.get("use_mask_conditioning")
        legacy_value = config.get("use_observed_mask_conditioning")

    if observed_value is None and mask_value is None:
        combined = True if legacy_value is None else parse_bool_arg(legacy_value)
        return combined, combined

    observed = True if observed_value is None else parse_bool_arg(observed_value)
    mask = True if mask_value is None else parse_bool_arg(mask_value)
    return observed, mask
