"""Lossless zstd re-container for .nii.gz volumes.

MR-RATE ships 638k+ gzipped NIfTI files (15.15 TB). They are ALREADY compressed, so wrapping the
.nii.gz in zstd would gain nothing — the win comes from replacing gzip's DEFLATE with zstd on the
same decompressed bytes. Measured on 8 random MR-RATE volumes:

    .nii.gz (gzip)          1.000     0.404 s/volume to decompress
    .nii.zst (zstd-9)       0.856     0.126 s/volume     <- 3.2x faster

So this is a modest 14% space win but a large read win, which matters because MR-RATE is half the
JEPA corpus and every volume is read once per epoch.

DO NOT byte-split here. The npy container (cube/data/npy_zst.py) splits uint16 into byte planes
and gains 0.56 -> 0.48; the same transform on this float32 data measured 1.81, i.e. LARGER than not
transforming, because float32 exponent and mantissa bytes are not separable that way.

Format: raw zstd frame of the decompressed .nii bytes. No custom header — nibabel parses the NIfTI
header itself, and keeping the payload a plain frame means `zstd -d file.nii.zst` reconstructs a
byte-identical .nii outside Python.
"""

from __future__ import annotations

import gzip
from pathlib import Path

_LEVEL = 9          # 0.856 vs 0.96 at level 3; compression is one-off, reads are forever


def save_nii_zst(src_nii_gz: str | Path, dst: str | Path, level: int = _LEVEL) -> int:
    """Re-container a .nii.gz as .nii.zst. Atomic. Returns bytes written."""
    import zstandard as zstd

    raw = gzip.open(str(src_nii_gz), "rb").read()
    blob = zstd.ZstdCompressor(level=level).compress(raw)
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(dst)
    return dst.stat().st_size


def read_nii_zst_bytes(path: str | Path) -> bytes:
    import zstandard as zstd

    return zstd.ZstdDecompressor().stream_reader(Path(path).open("rb")).read()


def load_nii_zst(path: str | Path):
    """-> nibabel image, parsed from the decompressed bytes in memory."""
    import nibabel as nib

    return nib.Nifti1Image.from_bytes(read_nii_zst_bytes(path))
