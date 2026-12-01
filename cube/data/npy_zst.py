"""Lossless zstd container for the preprocessed .npy volumes.

The corpus volumes are 256^3 uint16 stored UNCOMPRESSED — 33.6 MB each, and the uint16 words are
raw bfloat16 bit patterns (see uint16_numpy_to_bfloat16_tensor), not integers. That is why only
~1,800 distinct values occur per volume: bf16 has few representable values in the normalised
range, and the high byte (sign+exponent) is nearly constant across the volume.

Byte-splitting exploits exactly that. Storing all the high bytes together and all the low bytes
together turns the high half into a near-constant run before the entropy coder sees it. Measured
on real volumes at 256^3:

    raw uint16        1.00
    zstd-3            0.56
    byteshuffle+zstd  0.48   <- this
    LUT + bitpack     0.59   (worse: index remapping destroys the spatial correlation)

The same trick INVERTS on float32 (MR-RATE .nii.gz data): byteshuffle there measured 1.81x, i.e.
larger than not shuffling, because the exponent and mantissa bytes are not separable that way.
Do not reuse this container for float32 without re-measuring.

Format: 4-byte little-endian header length | UTF-8 JSON header {dtype, shape} | zstd frame of the
byte-split data. The header is outside the frame so a reader can size the output buffer before
decompressing.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC_SUFFIX = ".zst"
_LEVEL = 3          # 0.48 ratio at 0.11 s/volume; level 9 buys 0.02 for 4x the compress time


def _split_bytes(a: np.ndarray) -> bytes:
    """Interleaved item bytes -> plane-major (all byte 0s, then all byte 1s, ...)."""
    v = a.reshape(-1).view(np.uint8).reshape(-1, a.dtype.itemsize)
    return np.ascontiguousarray(v.T).tobytes()


def _join_bytes(buf: bytes, dtype: np.dtype, count: int) -> np.ndarray:
    planes = np.frombuffer(buf, np.uint8).reshape(dtype.itemsize, count)
    return np.ascontiguousarray(planes.T).reshape(-1).view(dtype)


def save_npy_zst(array: np.ndarray, path: str | Path, level: int = _LEVEL) -> int:
    """Write ``array`` losslessly. Returns bytes written. Atomic: temp file then rename."""
    import zstandard as zstd

    array = np.ascontiguousarray(array)
    head = json.dumps({"dtype": array.dtype.str, "shape": list(array.shape)}).encode()
    blob = zstd.ZstdCompressor(level=level).compress(_split_bytes(array))
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<I", len(head)))
        f.write(head)
        f.write(blob)
    tmp.replace(path)
    return path.stat().st_size


def load_npy_zst(path: str | Path) -> np.ndarray:
    import zstandard as zstd

    with Path(path).open("rb") as f:
        (n,) = struct.unpack("<I", f.read(4))
        head = json.loads(f.read(n).decode())
        blob = f.read()
    dtype = np.dtype(head["dtype"])
    shape = tuple(head["shape"])
    count = int(np.prod(shape)) if shape else 0
    raw = zstd.ZstdDecompressor().decompress(blob, max_output_size=count * dtype.itemsize)
    return _join_bytes(raw, dtype, count).reshape(shape)
