"""Manifest dataset for 3D-VLM training: the base of finetune/cube_vl/dataset.OctoVolumeDataset.

Volumes go through ``cube.data.volume_preprocessing.load_and_preprocess_volume`` — the same
entry point JEPA pretraining uses — so intensity normalisation and resizing match what the encoder
was trained on. That matters more than usual here: the manifests mix three storage conventions
(CT-RATE npy uint16 at 256^3, 3D-RAD test npy float32 at 32x256x256, AMOS/PETWB raw NIfTI), and
anything that reached the encoder on a different scale would look like a domain shift it never saw.

IGNORE_INDEX (-100) marks the label positions without loss: the collator sets the prompt (including the image
placeholders) to it, so the model is never trained to predict image tokens or its own instructions.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from cube.data.volume_preprocessing import load_and_preprocess_volume

IGNORE_INDEX = -100
IMAGE_PLACEHOLDER = "<image>"


def stratified_indices(source_ranges: Sequence[tuple[int, int]], n_want: int,
                       seed: int = 0) -> list[int]:
    """n_want indices drawn evenly from each [start, end) range, fixed by seed, interleaved.

    Built for validation. train.py's evaluate() stops after --val-batches batches, and an
    unshuffled loader over manifests concatenated in SRC order therefore scored the first
    val_batches*batch_size records every time — all of them from the first manifest. Equal draws
    per source make the val loss represent every source; the fixed seed makes every evaluation see
    the same subset, so the curve compares like with like; round-robin order keeps any prefix
    balanced if a caller truncates it.
    """
    ranges = [(a, b) for a, b in source_ranges if b > a]
    if not ranges:
        return []
    rng = random.Random(seed)
    k = max(1, -(-n_want // len(ranges)))
    per = [rng.sample(range(a, b), min(k, b - a)) for a, b in ranges]
    order = [ix for group in zip(*per) for ix in group]
    shortest = min(len(g) for g in per)
    order += [ix for g in per for ix in g[shortest:]]
    return order[:n_want]


class VLMVolumeDataset(Dataset):
    """JSONL manifests -> {volume, conversations}. Unreadable volumes are skipped, not fatal."""

    def __init__(
        self,
        manifests: Sequence[str | Path],
        *,
        input_size: int = 256,
        max_retries: int = 8,
        weights: Sequence[float] | None = None,
        seed: int = 0,
        meta_dropout: float = 0.0,
    ) -> None:
        self.records: list[dict[str, Any]] = []
        # [start, end) of each manifest's records after weighting, in manifest order, so a caller
        # can draw a subset that represents every source (stratified_indices below).
        self.source_ranges: list[tuple[int, int]] = []
        rng = random.Random(seed)
        for i, m in enumerate(manifests):
            rows = [json.loads(l) for l in Path(m).read_text().splitlines() if l.strip()]
            # Weights resize each source in place rather than driving a weighted sampler: the
            # concatenated list stays a plain map-style dataset, so DistributedSampler still gives
            # every rank an identical epoch length. >1 repeats, <1 subsamples without replacement —
            # both directions are needed because the sources differ by ~2000x in size and the big
            # ones would otherwise drown the rest whatever the small ones are repeated to.
            w = 1.0 if weights is None else float(weights[i])
            whole, frac = divmod(w, 1.0)
            take = rows * int(whole)
            if frac > 1e-9:
                take += rng.sample(rows, int(round(len(rows) * frac)))
            start = len(self.records)
            self.records.extend(take)
            self.source_ranges.append((start, len(self.records)))
        self.input_size = (input_size,) * 3
        self.max_retries = int(max_retries)
        # A stride coprime with len(records) visits every index before repeating, so the walk in
        # __getitem__ leaves the current volume's block of records immediately.
        self._stride = self._coprime_stride(len(self.records))
        self._bad: set[str] = set()
        self._rng = random.Random(seed)
        # Fraction of report samples shown WITHOUT their metadata block. The manifest carries both
        # forms (build_manifests.rec writes `user_nometa`), so this is a swap, not string surgery
        # on a rendered prompt — there is no parsing that can drift out of sync with the builder.
        self.meta_dropout = float(meta_dropout)
        self._salt = (int(seed) * 0xA24BAED4963EE407 + 0x1234567) & ((1 << 64) - 1)
        # The epoch has to reach the DataLoader WORKERS, and they are forked once because
        # persistent_workers=True — so a plain attribute set on the main process would never be
        # seen and every epoch would silently reuse epoch 0's split. A shared-memory tensor is
        # inherited by the fork and stays visible, which is the whole reason it is a tensor and
        # not an int.
        self._epoch = torch.zeros(1, dtype=torch.long).share_memory_()
        self._n_meta = self._n_nometa = 0

    def _conversations(self, r: dict[str, Any], pos: int) -> list[dict]:
        """The record's turns, with the metadata block dropped for a `meta_dropout` fraction.

        The draw is a hash of (record POSITION, epoch), not a call on a shared RNG. Two reasons for
        the hash: DataLoader workers each hold a copy of this object, so a shared stream would hand
        the same sequence of draws to every worker; and a positional hash is reproducible across
        runs and across a resume, which a stream consumed in nondeterministic worker order is not.

        The epoch is in the hash because without it a record keeps its variant for the whole run.
        For sources weighted >=2 that is harmless — the copies at other positions land on the other
        side — but MR-RATE runs at 0.35, so each of its 220k volumes appears once and half of them
        would never be seen with their metadata at all. Over five epochs that wastes exactly what
        the extra epochs are for.
        """
        conv = r["conversations"]
        bare = r.get("user_nometa")
        if not bare or self.meta_dropout <= 0.0:
            self._n_meta += 1
            return conv
        # splitmix-style avalanche: consecutive positions must not correlate, and `pos` here is a
        # strided walk, so a plain modulus would alias against the stride.
        h = (pos * 0x9E3779B97F4A7C15 + self._salt
             + int(self._epoch.item()) * 0xD1B54A32D192ED03) & ((1 << 64) - 1)
        h ^= h >> 30
        h = (h * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        h ^= h >> 27
        if (h % 10_000) / 10_000.0 < self.meta_dropout:
            self._n_nometa += 1
            return [{"role": "user", "content": bare}, conv[1]]
        self._n_meta += 1
        return conv

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle the metadata split for `epoch`. Deterministic: same epoch -> same split."""
        self._epoch.fill_(int(epoch))

    @staticmethod
    def _coprime_stride(n: int, target: int = 9973) -> int:
        from math import gcd

        if n <= 1:
            return 1
        for s in range(min(target, n - 1), 0, -1):
            if gcd(s, n) == 1:
                return s
        return 1

    def __len__(self) -> int:
        return len(self.records)

    def _load(self, path: str) -> torch.Tensor:
        vol, _ = load_and_preprocess_volume(path, input_size=self.input_size)
        # the shared loader returns a leading batch axis for some paths and not others;
        # collapse to a bare [1, D, H, W] so collation always yields [B, 1, D, H, W]
        vol = vol.float().squeeze()
        if vol.ndim != 3:
            raise ValueError(f"expected a 3D volume from {path}, got {tuple(vol.shape)}")
        return vol.unsqueeze(0)                 # [1, D, H, W] in [0,1]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return the sample at ``idx``, walking forward past unreadable volumes.

        Two things make the naive "try idx, idx+1, ... idx+max_retries" walk fail here:
        consecutive records overwhelmingly share a volume (AMOS averages 12.8 QA pairs per volume
        and runs up to 17 in a row), so a stride of 1 retries the SAME broken file until the budget
        is gone — one truncated gzip killed an 8-GPU run with `bad=1`. And a record already known
        to be bad must not consume a retry at all, or the budget drains on bookkeeping.

        So: skips are free, real load attempts are budgeted, and the walk strides by a value
        coprime with the dataset length so successive attempts land on different volumes.
        """
        n = len(self.records)
        stride = self._stride
        tried = 0
        for k in range(n):                       # bounded by the dataset, not by the budget
            r = self.records[(idx + k * stride) % n]
            if r["volume"] in self._bad:
                continue                         # free: costs no retry
            try:
                pos = (idx + k * stride) % n
                return {"volume": self._load(r["volume"]),
                        "conversations": self._conversations(r, pos),
                        "source": r.get("source", ""), "task": r.get("task", "")}
            except Exception as exc:            # truncated npy, unreadable gzip, odd header, ...
                self._bad.add(r["volume"])
                if len(self._bad) <= 20:
                    print(f"[vlm-data] skip {r['volume']} ({type(exc).__name__}: {exc})", flush=True)
                tried += 1
                if tried >= self.max_retries:
                    break
        raise RuntimeError(
            f"no readable volume after {tried} load attempts from idx={idx} "
            f"(known-bad volumes so far: {len(self._bad)})")


__all__ = ["VLMVolumeDataset", "IGNORE_INDEX", "IMAGE_PLACEHOLDER", "stratified_indices"]
