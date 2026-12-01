"""AbdomenAtlas3 geometry table for the 256^3 corpus npy (the VLM eval on DeepTumorVQA 2.0, 2026-10-27).

The corpus npy (datasets/npy256/ct/AbdomenAtlas3/<BDMAP id>/ct.npy[.zst]) dropped the NIfTI header, and the image
NIfTI are not on disk (AbdomenAtlas3.0Mini/image_only is empty). The organ masks are: every case of the mask
tarballs (datasets/AbdomenAtlas3.0Mini/mask_only/*.tar.gz) carries per-organ NIfTI on the CT's own voxel grid, so
their headers give the image affine and shape. The masks of one case do NOT always agree: aorta.nii.gz carries a
stripped header (origin 0, LPS-default directions) in 1,309 cases and a few other organs in ~80, so the affine is the
MAJORITY over all of a case's mask headers (vote share recorded; never tied, lowest 53 %). That majority equals the
anatomy records' affine_src on all 8,779 records (--check). The anatomy records
(datasets/anatomy/abdomenatlas3.jsonl, scripts/data/build_ct_anatomy.py) were built from the same mask headers, but only
for volumes on which a metal device can be placed (8,779 of 9,262; 942 of DeepTumorVQA's 991), so this table covers
every case and --check compares it with those records.

  datasets/geometry/abdomenatlas3_geom.jsonl, one line per case: id, key (corpus npy path string as the manifests and
  anatomy records write it), affine_src (majority NIfTI affine, RAS mm), shape_src (x, y, z), axcodes, zooms,
  n_masks, vote (share of masks with that affine), minority (masks that disagreed) and, for the --orient-cases ids,
  liver_right_of_spleen (liver centroid at a larger RAS x than the spleen's through affine_src = the anatomy
  records' orientation_ok test; those two masks are inflated in full).

The tarballs are streamed (nothing extracted); per mask only its header is inflated.

    python -m scripts.prepare_abdomenatlas3_geom --workers 8 --check
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TARS = REPO / "datasets/AbdomenAtlas3.0Mini/mask_only"
OUT = REPO / "datasets/geometry/abdomenatlas3_geom.jsonl"
ANAT = REPO / "datasets/anatomy/abdomenatlas3.jsonl"


def _header(raw: bytes):
    import nibabel as nib
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as g:
        return nib.Nifti1Header.from_fileobj(io.BytesIO(g.read(1 << 20)))   # header + extensions


def _scan(job) -> list[dict]:
    import nibabel as nib
    import numpy as np
    tar_path, orient_cases = job
    cases: dict = {}
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".nii.gz"):
                continue
            case, name = m.name.split("/")[0], m.name.split("/")[-1][: -len(".nii.gz")]
            raw = tf.extractfile(m).read()
            hdr = _header(raw)
            c = cases.setdefault(case, {"hdr": [], "masks": {}})
            c["hdr"].append((name, np.asarray(hdr.get_best_affine(), dtype=np.float64),
                             tuple(int(v) for v in hdr.get_data_shape()[:3]), hdr))
            if case in orient_cases and name in ("liver", "spleen"):
                c["masks"][name] = raw
    out = []
    for case, c in cases.items():
        keys = [tuple(np.round(a, 2).ravel()) + s for _, a, s, _ in c["hdr"]]
        cnt = Counter(keys)
        (top, n_top), *rest = cnt.most_common()
        if rest and rest[0][1] == n_top:
            raise RuntimeError(f"{case}: tied mask affines")
        name0, aff, shape, hdr = next(h for h, k in zip(c["hdr"], keys) if k == top)
        r = {"id": case, "key": f"datasets/npy256/ct/AbdomenAtlas3/{case}/ct.npy",
             "affine_src": np.round(aff, 6).tolist(), "shape_src": list(shape),
             "axcodes": "".join(nib.aff2axcodes(aff)), "zooms": [float(z) for z in hdr.get_zooms()[:3]],
             "n_masks": len(keys), "vote": round(n_top / len(keys), 4),
             "minority": sorted(h[0] for h, k in zip(c["hdr"], keys) if k != top)}
        if case in orient_cases:
            x = {}
            for organ in ("liver", "spleen"):
                if organ in c["masks"]:
                    img = nib.Nifti1Image.from_bytes(gzip.decompress(c["masks"][organ]))
                    idx = np.argwhere(np.asanyarray(img.dataobj) > 0)[::40].astype(np.float64)
                    if len(idx) > 12:
                        x[organ] = float((np.c_[idx, np.ones(len(idx))] @ aff.T)[:, 0].mean())
            r["liver_right_of_spleen"] = (x["liver"] > x["spleen"]) if len(x) == 2 else None
        out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true", help="compare with the anatomy records' affine_src / shape_src")
    ap.add_argument("--orient-cases", default="datasets_vlm/DeepTumorVQA2/test_qa.jsonl",
                    help="jsonl with image_id (or a text file of ids): run the liver / spleen side test on these")
    args = ap.parse_args()
    tars = sorted(str(p) for p in TARS.glob("*.tar.gz"))
    t0 = time.time()
    oc = set()
    if args.orient_cases:
        for line in open(REPO / args.orient_cases):
            line = line.strip()
            if line:
                oc.add(json.loads(line)["image_id"] if line.startswith("{") else line)
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for part in ex.map(_scan, [(t, oc) for t in tars]):
            rows.extend(part)
    rows.sort(key=lambda r: r["id"])
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("[fatal] a case appears in two tarballs")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.out + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(args.out)
    print(f"[geom] {len(rows):,} cases from {len(tars)} tarballs in {time.time() - t0:.0f} s -> {args.out}")
    print(f"[geom] lowest vote {min(r['vote'] for r in rows):.3f}; cases with a disagreeing mask "
          f"{sum(1 for r in rows if r['minority']):,}")
    if oc:
        side = Counter(str(r.get("liver_right_of_spleen")) for r in rows if r["id"] in oc)
        print(f"[orient] {len(oc):,} requested, liver right of spleen: {dict(side)}; not in the tarballs: "
              f"{sorted(oc - {r['id'] for r in rows})[:10]}")
    if args.check:
        import numpy as np
        geo = {r["key"]: r for r in rows}
        n = bad = 0
        for line in open(ANAT):
            a = json.loads(line)
            g = geo.get(a["key"])
            if g is None:
                print(f"  [check] no geometry for record {a['key']}")
                bad += 1
                continue
            n += 1
            if list(a["shape_src"]) != g["shape_src"] or not np.allclose(a["affine_src"], g["affine_src"], atol=1e-3):
                bad += 1
                if bad <= 5:
                    print(f"  [check] differs: {a['key']} record {a['shape_src']} {a['affine_src']} "
                          f"vs header {g['shape_src']} {g['affine_src']}")
        print(f"[check] anatomy records {n:,} compared, {bad} differ")
        if bad:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
