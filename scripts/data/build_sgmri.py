"""SGMRI-VQA (arXiv 2604.15808; HF SpatialGroundingVQA/SGMRI-VQA; github.com/lamawmouk/SGMRI-VQA) volume-level test -> volumes and a
manifest finetune/cube_vl/eval.py and the experiments/vlm3d adapters read (user ~19:4x KST 11/08: "SpatialGroundingVQA/SGMRI-VQA 이
벤치마크 mri 호환하는 모델들에 돌려봐").

    V=/home/jovyan/data-1/.venvs/fastmri/bin/python                   # h5py + nibabel (not in woo)
    $V scripts/data/build_sgmri.py extract      # needed h5 out of the downloaded fastMRI archives (scripts/download_fastmri.py)
    $V scripts/data/build_sgmri.py volumes      # h5 -> NIfTI
    python3 scripts/data/build_sgmri.py manifest

Data: the QA JSON (Apache-2.0) in datasets/SGMRI-VQA/qa (brain 1,064 volume QA on 213 volumes, knee 775 on 155); the images are
fastMRI's (NYU data-sharing agreement, the user's own links): SGMRI test = fastMRI val (the authors renamed val to test), i.e.
brain_multicoil_val_batch_0-2 and knee_multicoil_val, multicoil_val/<volume_id>.h5. The authors deleted their image tars from HF
on 2026-05-06; their scripts/preprocessing/*/01_extract_slices_with_annotations.sh make each slice of reconstruction_rss, rows
flipped (vol[:, ::-1, :]), (max(x, 0) / slice max) * 255 -> uint8 PNG. The volumes here are exactly those slices stacked
(uint8 NIfTI, frame k = slice k + 1). The h5 carry no patient orientation: the affine is APPROXIMATE, the display convention of
those images -- brain axial: columns patient right -> left, rows anterior -> posterior, slices assumed inferior -> superior;
knee coronal: columns right -> left, rows superior -> inferior, slices assumed anterior -> posterior; pixel spacing = reconSpace
field of view / matrix, slice spacing = the encoded field of view's z (7.5 mm on 48 of the first 64 brain series, whose reconSpace z = the 5 mm thickness: thickness + gap, 16 x 7.5 = 120 mm spans a head, 16 x 5 mm would not).
Prompt = the question as given (choices included), no instruction: the paper's results all use the "minimal" prompt mode (no
ICL, no JSON schema, no task instructions; sgmriqa/metrics/utils.py), and its prompt builder is not in the public repository.
Tasks: detection / counting / classification -> eval.py "yesno_terse" (short budget), localization / captioning -> "report".
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "datasets/SGMRI-VQA"                 # -> /tmp/cube_data/SGMRI-VQA
RAW = Path("/tmp/fastMRI_raw")                     # the archives (scripts/download_fastmri.py)
H5 = Path("/tmp/fastMRI/sgmri_h5")                 # the extracted volumes the test needs
QA = {"brain": ROOT / "qa/brain_test_volume_qa.json", "knee": ROOT / "qa/knee_test_volume_qa.json"}
ARCHIVES = {"brain": ["brain_multicoil_val_batch_0.tar.xz", "brain_multicoil_val_batch_1.tar.xz",
                      "brain_multicoil_val_batch_2.tar.xz"], "knee": ["knee_multicoil_val.tar.xz"]}
OUT = REPO / "finetune/vlm/data_meta/sgmri_test.jsonl"               # dataset name sgmri_test (run_cube_vl_benchmarks.sh)
SHORT = {"detection", "counting", "classification"}


def items(part: str) -> list[dict]:
    return json.load(open(QA[part]))


def _copy_member(job) -> str:
    """One tar member out of the .tar.xz by seeking (python-xz decompresses only the blocks it spans) -> dst (tmp + rename)."""
    import xz
    src, name, offset, size, dst = job
    out = Path(dst) / name
    if out.is_file() and out.stat().st_size == size:
        return f"have {name}"
    tmp = out.with_name(out.name + ".part")
    with xz.open(src, "rb") as fx, open(tmp, "wb") as f:
        fx.seek(offset)
        left = size
        while left:
            b = fx.read(min(left, 1 << 24))
            if not b:
                raise IOError(f"{name}: archive ended {left} B early")
            f.write(b)
            left -= len(b)
    os.replace(tmp, out)
    return f"out {name}"


def extract(workers: int = 8) -> None:
    """The test volumes out of each downloaded archive: the tar headers are read through python-xz (7,437 independent xz blocks per
    brain archive: a header costs one block, not the 174 GiB stream that xz 5.2 must decompress in one thread), then the members' byte
    ranges are copied by `workers` processes."""
    import tarfile
    from concurrent.futures import ProcessPoolExecutor

    import xz
    for part, archives in ARCHIVES.items():
        ids = {x["volume_id"] for x in items(part)}
        dst = H5 / part
        dst.mkdir(parents=True, exist_ok=True)
        for a in archives:
            src, mark = RAW / a, dst / f".done_{a}"
            if mark.exists():
                continue
            if not src.is_file():
                print(f"[wait] {a} not downloaded yet", flush=True)
                continue
            jobs = []
            with xz.open(src, "rb") as fx, tarfile.open(fileobj=fx, mode="r:") as tf:
                for m in tf:
                    stem = Path(m.name).name.removesuffix(".h5")
                    if m.isfile() and m.name.endswith(".h5") and stem in ids:
                        jobs.append((str(src), Path(m.name).name, m.offset_data, m.size, str(dst)))
            with ProcessPoolExecutor(workers) as ex:
                done = list(ex.map(_copy_member, jobs))
            mark.write_text(f"{len(jobs)} members: {sum(d.startswith('out') for d in done)} copied, {sum(d.startswith('have') for d in done)} present\n")
            print(f"{a}: {len(jobs)} {part} test volumes", flush=True)
        left = sorted(i for i in ids if not (dst / f"{i}.h5").is_file())
        print(f"{part}: {len(ids) - len(left)} / {len(ids)} volumes present{'; missing e.g. ' + str(left[:3]) if left else ''}", flush=True)


def header_geometry(f) -> dict:
    """reconSpace / encodedSpace field of view and matrix of the ISMRMRD header (its default namespace dropped)."""
    import re
    import xml.etree.ElementTree as ET
    raw = f["ismrmrd_header"][()]
    xml = raw.decode() if isinstance(raw, bytes) else str(raw)
    root = ET.fromstring(re.sub(r'\sxmlns="[^"]+"', "", xml, count=1))

    def vec(path: str) -> list[float]:
        node = root.find(path)
        return [float(node.find(k).text) for k in ("x", "y", "z")]

    return {"recon_fov": vec("encoding/reconSpace/fieldOfView_mm"), "recon_matrix": vec("encoding/reconSpace/matrixSize"),
            "encoded_fov": vec("encoding/encodedSpace/fieldOfView_mm")}


def volumes() -> None:
    import h5py
    import nibabel as nib
    import numpy as np
    index = {}
    for part in ARCHIVES:
        dst = ROOT / "volumes" / part
        dst.mkdir(parents=True, exist_ok=True)
        for x in sorted({x["volume_id"] for x in items(part)}):
            src = H5 / part / f"{x}.h5"
            if not src.is_file():
                continue
            with h5py.File(src, "r") as f:
                vol = f["reconstruction_rss"][:]
                geo = header_geometry(f)
            vol = vol[:, ::-1, :]                                       # the authors' flip
            out = np.zeros(vol.shape, dtype=np.uint8)
            for k in range(vol.shape[0]):                               # their normalize_to_uint8, per slice
                m = float(vol[k].max())
                out[k] = ((np.maximum(vol[k], 0) / m) * 255.0).astype(np.uint8) if m > 0 else 0
            s, h, w = out.shape
            sx = geo["recon_fov"][0] / geo["recon_matrix"][0]
            sy = geo["recon_fov"][1] / geo["recon_matrix"][1]
            st = geo["encoded_fov"][2]
            data = np.ascontiguousarray(out.transpose(2, 1, 0))       # (col i, row j, slice k)
            aff = np.zeros((4, 4))
            if part == "brain":                                         # x = -i, y = -j, z = +k
                aff[0, 0], aff[1, 1], aff[2, 2] = -sx, -sy, st
                aff[:3, 3] = [sx * (w - 1) / 2, sy * (h - 1) / 2, -st * (s - 1) / 2]
            else:                                                       # coronal: x = -i, z = -j, y = -k
                aff[0, 0], aff[2, 1], aff[1, 2] = -sx, -sy, -st
                aff[:3, 3] = [sx * (w - 1) / 2, st * (s - 1) / 2, sy * (h - 1) / 2]
            aff[3, 3] = 1.0
            img = nib.Nifti1Image(data, aff)
            img.header.set_xyzt_units("mm")
            path = dst / f"{x}.nii.gz"
            tmp = path.with_name(path.name + ".tmp.nii.gz")
            nib.save(img, tmp)
            os.replace(tmp, path)
            index[x] = {"part": part, "path": str(path), "slices": s, "rows": h, "cols": w,
                        "pixel_mm": [round(sx, 4), round(sy, 4)], "slice_mm": st, **geo}
        print(f"{part}: {sum(v['part'] == part for v in index.values())} volumes -> {dst}", flush=True)
    (ROOT / "volumes/index.json").write_text(json.dumps(index, indent=1))


def manifest() -> None:
    index = json.load(open(ROOT / "volumes/index.json"))
    rows, miss, kinds = [], Counter(), Counter()
    for part in ARCHIVES:
        for i, x in enumerate(items(part)):
            v = index.get(x["volume_id"])
            if v is None:
                miss[part] += 1
                continue
            sid = f"{part}_video_qa_{i:05d}"                            # "_qa_" / "_video_": the official scorer's tags
            rows.append({"source": "sgmri", "task": "yesno_terse" if x["task"] in SHORT else "report",
                         "volume": v["path"], "sgmri_id": sid, "dataset": part, "volume_id": x["volume_id"],
                         "modality": x.get("modality"), "num_slices": x["num_slices"], "sg_task": x["task"],
                         "qa_type": x["type"], "conversations": [{"role": "user", "content": x["question"].strip()},
                                                                 {"role": "assistant", "content": str(x["answer"])}]})
            kinds[(part, x["task"])] += 1
    tmp = OUT.with_name(OUT.name + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT)
    print(f"{OUT}: {len(rows)} rows; missing volumes {dict(miss)}; {dict(sorted(kinds.items()))}")


if __name__ == "__main__":
    {"extract": extract, "volumes": volumes, "manifest": manifest}[sys.argv[1]]()
