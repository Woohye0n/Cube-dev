"""GRPO rewards of finetune/cube_vl/grpo.py: the set F1 of a report's <answer> block against the reference block
(r_set, reference_set) and the bounded length penalty (r_len)."""
from __future__ import annotations

from finetune.vlm.score_findings_list import parse_block


def reference_set(gold: str, canon: dict[str, str], no_finding: str) -> set[str]:
    """The reference finding set, read from the target's own answer block.

    Taken from the manifest rather than re-joined against the label CSV on purpose: the block was
    built FROM that CSV (build_manifests.ctrate_report_list), so parsing it cannot disagree with the
    supervision the SFT stage saw, while a second join could.
    """
    s, status = parse_block(gold, canon, no_finding)
    return s if status in ("ok", "empty") else set()


def r_set(completion: str, ref: set[str], canon: dict[str, str], no_finding: str) -> float:
    """Set F1 against the reference, zero unless the block is well formed.

        r_set = 2|z_hat & z| / (|z_hat| + |z|)

    |z_hat| is in the denominator, so under- and over-prediction are both penalised; a reward that only
    counted hits would not push back on a policy that names too few findings.
    """
    got, status = parse_block(completion, canon, no_finding)
    if status in ("missing", "malformed"):
        return 0.0                      # paper S3.8: a missing/ill-formed block is invalid
    if not got and not ref:
        return 1.0                      # both say "no finding", which is a correct answer
    denom = len(got) + len(ref)
    return (2 * len(got & ref) / denom) if denom else 0.0


def r_len(n_tokens: int, lo: int, hi: int, slack: int) -> float:
    """Bounded length penalty: 0 inside the band, ramping to -1 outside it."""
    if n_tokens < lo:
        return max(-1.0, (n_tokens - lo) / max(slack, 1))
    if n_tokens > hi:
        return max(-1.0, (hi - n_tokens) / max(slack, 1))
    return 0.0
