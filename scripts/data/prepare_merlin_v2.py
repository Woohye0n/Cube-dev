"""Merlin geometry table from the re-downloaded NIfTI (/tmp/Merlin) for the existing 256^3 corpus (user 2026-10-26:
"전처리를 미리 해놔").

The corpus npy (datasets/npy256/ct/Merlin/<id>.npy[.zst]) dropped the NIfTI header, so the 2 mm RAS pipeline
(geometry_reformat.loader_grid_to_world, cube/vlm/cube_vl.py) could not place Merlin volumes. Re-converting the fresh
NIfTI with the corpus encoder (load_and_preprocess_volume -> bf16 bits) gives BIT-IDENTICAL arrays (8 / 8 checked
2026-10-26; --verify N re-checks a random sample), so the npy stay as they are and only the header is recorded:

  datasets/geometry/merlin_geom.jsonl, one line per volume: key (the corpus npy path string, as the manifests write it),
  affine_src (NIfTI affine, RAS mm), shape_src (x, y, z), axcodes, zooms.

    python -m scripts.prepare_merlin_v2 --workers 32 --verify 200
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = Path("/tmp/Merlin/merlin_data")
NPY_DIR = REPO / "datasets/npy256/ct/Merlin"
GEOM = REPO / "datasets/geometry/merlin_geom.jsonl"


def header(src: str) -> dict:
    import nibabel as nib
    import numpy as np
    img = nib.load(src)
    vid = Path(src).name.replace(".nii.gz", "")
    key = NPY_DIR / f"{vid}.npy"
    return {"id": vid, "key": str(key), "npy_exists": key.exists() or key.with_name(key.name + ".zst").exists(),
            "affine_src": np.asarray(img.affine, dtype=np.float64).round(6).tolist(),
            "shape_src": [int(v) for v in img.shape[:3]], "axcodes": "".join(nib.aff2axcodes(img.affine)),
            "zooms": [float(v) for v in img.header.get_zooms()[:3]]}


def verify(src: str) -> tuple[str, bool]:
    import numpy as np
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(REPO))
    from cube.data.npy_zst import load_npy_zst
    from cube.data.volume_preprocessing import (bfloat16_tensor_to_uint16_numpy, load_and_preprocess_volume,
                                                   resolve_npy_path)
    vid = Path(src).name.replace(".nii.gz", "")
    old = resolve_npy_path(NPY_DIR / f"{vid}.npy")
    o = load_npy_zst(old) if str(old).endswith(".zst") else np.load(old)
    vol, _ = load_and_preprocess_volume(src, input_size=(256, 256, 256))
    n = bfloat16_tensor_to_uint16_numpy(vol.squeeze(0))
    return vid, bool(np.array_equal(o.reshape(-1), n.reshape(-1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--verify", type=int, default=0, help="re-convert N random volumes and compare with the corpus npy")
    a = ap.parse_args()
    srcs = sorted(str(p) for p in SRC.glob("*.nii.gz"))
    print(f"[merlin-geom] {len(srcs)} NIfTI", flush=True)
    recs, errs, t0 = [], [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(header, s): s for s in srcs}
        for f in as_completed(futs):
            try:
                recs.append(f.result())
            except Exception as e:                                    # noqa: BLE001
                errs.append({"src": futs[f], "error": f"{type(e).__name__}: {e}"})
        print(f"[merlin-geom] headers {len(recs)}, errors {len(errs)}, {(time.time() - t0) / 60:.1f} min", flush=True)
        if a.verify:
            sample = random.Random(0).sample(srcs, min(a.verify, len(srcs)))
            res = [f.result() for f in as_completed([ex.submit(verify, s) for s in sample])]
            bad = [v for v, ok in res if not ok]
            print(f"[merlin-geom] verify: {len(res) - len(bad)} / {len(res)} bit-identical to the corpus npy; differ {bad[:10]}",
                  flush=True)
    recs.sort(key=lambda r: r["id"])
    GEOM.parent.mkdir(parents=True, exist_ok=True)
    tmp = GEOM.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    os.replace(tmp, GEOM)
    if errs:
        (GEOM.parent / "merlin_geom_errors.json").write_text(json.dumps(errs, indent=1))
    print(f"[merlin-geom] DONE {GEOM}: {len(recs)} records ({sum(r['npy_exists'] for r in recs)} with a corpus npy), "
          f"{len(errs)} errors; axcodes {collections.Counter(r['axcodes'] for r in recs).most_common(4)}", flush=True)


if __name__ == "__main__":
    main()
