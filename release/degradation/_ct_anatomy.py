"""Per-volume CT anatomy records (points in patient mm, L, P, S) and the frame used to place metal implants."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

_OPPOSITE = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}


@dataclass(frozen=True)
class PatientFrame:
    """Maps array indices <-> patient millimetres (L, P, S) for one volume."""

    codes: str
    spacing: tuple[float, float, float]

    @classmethod
    def of(cls, record: dict) -> "PatientFrame":
        return cls(str(record["orient"]), tuple(float(v) for v in record["spacing"]))

    def axis_sign(self, letter: str) -> tuple[int, float]:
        for a, c in enumerate(self.codes):
            if c == letter:
                return a, 1.0
            if c == _OPPOSITE[letter]:
                return a, -1.0
        raise ValueError(f"orientation {self.codes!r} has no {letter}/{_OPPOSITE[letter]} axis")

    def patient(self, idx) -> np.ndarray:
        """[..., 3] array (d, h, w) -> [..., 3] patient mm (L, P, S)."""
        idx = np.asarray(idx, dtype=np.float64)
        out = np.empty_like(idx)
        for n, letter in enumerate("LPS"):
            a, s = self.axis_sign(letter)
            out[..., n] = s * idx[..., a] * self.spacing[a]
        return out

    def index(self, q) -> np.ndarray:
        """[..., 3] patient mm (L, P, S) -> [..., 3] array (d, h, w)."""
        q = np.asarray(q, dtype=np.float64)
        out = np.empty_like(q)
        for n, letter in enumerate("LPS"):
            a, s = self.axis_sign(letter)
            out[..., a] = s * q[..., n] / self.spacing[a]
        return out

    def voxel_mm3(self) -> float:
        return float(np.prod(self.spacing))


class AnatomyIndex:
    """Volume key -> anatomy record, read lazily from JSONL files by byte offset."""

    def __init__(self, files: Iterable[str | Path]) -> None:
        self.files = [Path(f) for f in files if str(f).strip() and Path(f).is_file()]
        self._where: dict[str, tuple[int, int, int]] = {}
        for fi, f in enumerate(self.files):
            with f.open("rb") as h:
                off = 0
                for line in h:
                    n = len(line)
                    if n > 2:
                        try:
                            key = json.loads(line)["key"]
                        except Exception:
                            key = None
                        if key:
                            self._where[str(key)] = (fi, off, n)
                    off += n

    def __len__(self) -> int:
        return len(self._where)

    def __contains__(self, key) -> bool:
        return str(key) in self._where

    def raw(self, key) -> str:
        """The record of ``key`` as its JSON line ('' when absent)."""
        loc = self._where.get(str(key))
        if loc is None:
            return ""
        fi, off, n = loc
        with self.files[fi].open("rb") as h:
            h.seek(off)
            return h.read(n).decode().strip()

    def get(self, key) -> dict | None:
        s = self.raw(key)
        return json.loads(s) if s else None

    def keys(self):
        return self._where.keys()


def parse_record(rec) -> dict | None:
    if rec is None or isinstance(rec, dict):
        return rec
    s = str(rec).strip()
    return json.loads(s) if s else None
