"""Step-structured batch sampler for finetune/cube_vl/train.py: cost-balanced ranks and length-paired micro-batches.

The epoch order is the one of the ResumableSampler + DataLoader(batch_size=b) pair it replaces: torch.randperm(len(ds))
seeded seed + epoch, truncated to a multiple of world (DistributedSampler, drop_last), cut into optimizer steps of
G = world x b x accum consecutive positions. Those are exactly the samples one step of the old pair consumed (rank r took
positions r, r + world, ...), so a --resume at a step boundary continues with the same remaining samples, with or
without the options below. Only inside a step:
  balance: the G samples go to the ranks by estimated cost, longest-processing-time first onto the least-loaded rank,
      b x accum per rank, instead of by position modulo world -- no rank waits on the one that drew the heavy volumes
      (whole-body PETWB, long DTV2 / Merlin scans: up to ~10x a chest CT under the ceil layout);
  pair: each rank's samples sorted by estimated tokens, longest first, then cut into micro-batches of b: the samples of
      a micro-batch have similar lengths, so less of it is right padding.
Both off = the old micro-batches exactly. The assignment is a pure function of (seed, epoch, costs): every rank computes
the same one. Costs come from sample_costs() (scripts/data/precompute_layout_costs.py's per-volume layouts + text lengths).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

#: relative cost per sample (align: LLM forward + recompute + input-gradient backward ~3x its forward; the frozen encoder
#: forward only). FLOP counts of Qwen3.5-4B / Primus-M: a 160^3 tile ~ 690 LLM tokens.
F_TOK, F_ATT, F_TILE = 2 * 4.206e9, 2 * 4096 * 8, 5.8e12
STAGE_FACTORS = {"align": (3.0, 1.0), "sft": (3.0, 3.0)}               # (LLM, encoder) passes per stage
MR_TOKENS = 447                     # image tokens of an MR series (1 tile, measured median; MR volumes are not tabled)
CHARS_PER_TOKEN, TEMPLATE_TOKENS = 3.6, 22


def _text_tokens(r: dict) -> int:
    c = r.get("conversations") or []
    n = sum(len(x.get("content", "")) for x in c[:2])
    return int(n / CHARS_PER_TOKEN) + TEMPLATE_TOKENS


def load_cost_table(table: str | Path) -> dict:
    """scripts/data/precompute_layout_costs.py's table -> {volume path: (tokens, tiles, thumb_is_tile)}."""
    vol = {}
    for line in open(table):
        try:                                     # a line being appended by a running precompute: skipped
            d = json.loads(line)
        except ValueError:
            continue
        if "error" not in d:
            vol[d["path"]] = (d["tokens"], d["tiles"], d["thumb_is_tile"])
    return vol


def sample_costs(records: list[dict], table: str | Path | dict, stage: str, thumb_from_tile: bool,
                 ckpt_max_tokens: int = 0, batch: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(cost, tokens) per dataset index: image tokens and canvas tiles from the per-volume table (a path, or
    load_cost_table's dict: train.py --rotate-fractions prices every epoch's records); a volume missing
    there gets its source's median (the record's "source": the table may hold only a sample of a source), and a source
    with no tabled volume (MR series) MR_TOKENS and one tile;
    the text from the record's characters; cost in units of F_TOK. ckpt_max_tokens (train.py --llm-ckpt-max-tokens): a
    sample whose micro-batch (batch x its tokens, as pair-by-length makes them) stays under it runs the LLM twice, not
    three times (no recompute)."""
    vol = table if isinstance(table, dict) else load_cost_table(table)
    seen: dict[str, list] = {}
    for r in records:
        if "volumes" not in r and r["volume"] in vol:
            seen.setdefault(r.get("source", ""), []).append(vol[r["volume"]])
    median = {s: (int(np.median([x[0] for x in v])), int(np.median([x[1] for x in v])),
                  bool(np.mean([x[2] for x in v]) >= 0.5)) for s, v in seen.items()}
    k_llm, k_enc = STAGE_FACTORS[stage]
    cost = np.empty(len(records), dtype=np.float64)
    toks = np.empty(len(records), dtype=np.int64)
    for i, r in enumerate(records):
        paths = [v["path"] for v in r["volumes"]] if "volumes" in r else [r["volume"]]
        fallback = median.get(r.get("source", ""), (MR_TOKENS, 1, True))
        t_img, enc = 0, 0
        for p in paths:
            t, tiles, tt = vol.get(p, fallback)
            t_img += t
            enc += tiles + (0 if (thumb_from_tile and tt) else 1)
        t = t_img + _text_tokens(r)
        toks[i] = t
        k = k_llm - 1.0 if (ckpt_max_tokens > 0 and batch * t <= ckpt_max_tokens) else k_llm
        cost[i] = (k * (F_TOK * t + F_ATT * t * t) + k_enc * F_TILE * enc) / F_TOK
    return cost, toks


class StepBatchSampler:
    """batch_sampler for DataLoader: this rank's micro-batches (lists of dataset indices) of one epoch. set_epoch() and
    `skip` (samples of this rank to skip, a multiple of b at step boundaries) as train.py uses ResumableSampler. The skip stays until
    train.py clears it at the end of the resumed epoch: a DataLoader with workers calls iter() on its batch sampler twice when it
    builds its first iterator (_BaseDataLoaderIter.__init__, then _reset(first_iter=True)), so a skip used up by the first call was
    lost and the resumed epoch replayed from its first batch.
    first_drawn = the first batch the DataLoader drew from the iterator it uses; after a resume train.py compares it with
    epoch_batches() at the position its step count gives (not with `skip`, which that first iter() call may have used up)."""

    def __init__(self, n: int, *, world: int, rank: int, batch: int, accum: int, seed: int,
                 costs: np.ndarray | None = None, tokens: np.ndarray | None = None, balance: bool = False,
                 pair: bool = False):
        if (balance and costs is None) or (pair and tokens is None):
            raise ValueError("balance needs costs, pair needs tokens")
        self.n, self.world, self.rank, self.b, self.accum, self.seed = n, world, rank, batch, accum, seed
        self.total = (n // world) * world
        self.per_rank = self.total // world
        self.costs, self.tokens = costs, tokens
        self.balance, self.pair = bool(balance), bool(pair)
        self.epoch, self.skip = 0, 0
        self.first_drawn = None
        self.override = None                          # a list of micro-batches to draw instead (train.py --insert-steps)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(self.per_rank / self.b)

    def _perm(self) -> list[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        return torch.randperm(self.n, generator=g)[:self.total].tolist()

    def _lpt(self, chunk: list[int]) -> list[list[int]]:
        cap = len(chunk) // self.world
        order = sorted(chunk, key=lambda i: -self.costs[i])            # stable: ties keep the chunk order
        load, bins = [0.0] * self.world, [[] for _ in range(self.world)]
        for i in order:
            r = min((r for r in range(self.world) if len(bins[r]) < cap), key=lambda r: (load[r], r))
            bins[r].append(i)
            load[r] += float(self.costs[i])
        return bins

    def step_assignment(self, chunk: list[int]) -> list[list[int]]:
        """Every rank's samples of one step (G positions): balanced or by position modulo world."""
        full = len(chunk) == self.world * self.b * self.accum
        bins = self._lpt(chunk) if (self.balance and full) else [chunk[r::self.world] for r in range(self.world)]
        if self.pair and full:
            bins = [sorted(b_, key=lambda i: -int(self.tokens[i])) for b_ in bins]
        return bins

    def epoch_batches(self) -> list[list[int]]:
        """This rank's micro-batches of the current epoch from its first, whatever the skip."""
        perm = self._perm()
        G = self.world * self.b * self.accum
        out = []
        for s0 in range(0, self.total, G):
            mine = self.step_assignment(perm[s0:s0 + G])[self.rank]
            out.extend(mine[k:k + self.b] for k in range(0, len(mine), self.b))
        return out

    def __iter__(self):
        if self.override is not None:
            return self._draw(list(self.override))
        if self.skip % self.b:
            raise ValueError(f"skip {self.skip} is not a multiple of the batch size {self.b}")
        return self._draw(self.epoch_batches()[self.skip // self.b:])

    def _draw(self, batches):
        for k, batch in enumerate(batches):
            if k == 0:
                self.first_drawn = batch
            yield batch
