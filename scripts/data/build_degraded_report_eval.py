"""Degraded report-generation test sets (user 2026-11-19: "ct-rate, mr-rate, amos-mm report generation에 degradation이
들어갔을 경우를 평가 ... 1) 우리 라이브러리로 task 별 synthesis가 들어간 test set, 2) 외부 라이브러리로도 검증용 test set ...
test set에서 랜덤으로 200개 샘플씩만").

200 random rows (seed 0) of each report val manifest (ctrate_report_list_val, mrrate_study_report_list_val with every
series of the study, amosmm_report_val); every volume of those rows degraded once per task, with a fixed seed per
(dataset, volume, library, task):

  cube  Cube's degradation library (/home/jovyan/data-1/woohyeon/Cube/degradation, the pretraining synthesis), default
        parameters (CubeParams):
          CT   slice_thickness, ct_low_dose, ct_metal, ct_motion on the scan grid = the VLM loader's 256^3 grid of the
               whole scan (the grid the CT projection tasks and the anatomy records are defined on); the slice
               thicknesses of 2 / 3 / 4 model voxels (4 / 6 / 8 mm) become the nearest whole loader voxels along D
          MRI  slice_thickness, mri_motion, mri_b0, mri_b1, mri_gibbs on the 2 mm RAS (S, R, A) grid of the whole field of
               view (the model grid without its 160^3 crop; Gibbs' native matrix from the header, B0 / B1's sequence
               family from the file name)
  ext   independent implementations, library defaults where a library has the task:
          MRI  TorchIO RandomAnisotropy (thick slices), RandomMotion, RandomBiasField; MONAI RandGibbsNoise
          CT   TorchIO RandomAnisotropy along z; low dose = scikit-image Radon / FBP with Poisson noise in the
               projections (the reconstructed noise added to the volume)
        B0, CT metal and CT motion have no external implementation and are not in this set.

Every output goes through the unchanged eval loader: CT-RATE as its own .npy.zst format (bf16 bits, 256^3, a path
containing "CT-RATE" so the geometry comes from the release metadata; clipped to [0, 1] like that corpus), AMOS-MM as
a 256^3 NIfTI whose affine gives the loader the same grid -> world map, MR-RATE as a 2 mm NIfTI (both clipped at 0 only:
the loader normalises them by their own percentiles, as any scan). Clean controls through
the same writer: AMOS-MM (256^3) and MR-RATE (2 mm); CT-RATE's clean control is the original file.
ct_metal needs an anatomy record: CT-RATE from the release's TotalSegmentator ts_total maps, AMOS-MM from
TotalSegmentator --fast run here (venv /home/jovyan/data-1/.venvs/totalseg); a volume on which no device can be placed
is left out of the metal set.

    PY=/home/jovyan/data-1/.venvs/degext/bin/python      # woo + TorchIO 0.20.4
    $PY scripts/data/build_degraded_report_eval.py sample
    $PY scripts/data/build_degraded_report_eval.py segment --workers 24     # AMOS-MM TotalSegmentator maps
    $PY scripts/data/build_degraded_report_eval.py records
    $PY scripts/data/build_degraded_report_eval.py degrade --workers 32 [--only ctrate:cube] [--limit N]
    $PY scripts/data/build_degraded_report_eval.py manifests
    $PY scripts/data/build_degraded_report_eval.py preview
    $PY scripts/data/build_degraded_report_eval.py hu --workers 16       # HU NIfTI copies of the CT sets (comparators)

Outputs: datasets_vlm/degraded_report_eval/{samples, anatomy, vol, stats.jsonl, preview} and the manifests
finetune/vlm/data_meta/<manifest>_d200_<library>_<task>.jsonl (+ _d200_clean).

DTV2 and NeuroQA (user 2026-11-19 ~13:3x KST: "dtv랑 neuroqa에도 동일한 강건성테스트 진행해놔"): the same tasks, libraries and
parameters on 200 random questions (seed 0) of DeepTumorVQA 2.0's benchmark split (datasets_vlm/DeepTumorVQA2/test_qa.jsonl,
the 10,000-question pool every DTV2 model was scored on) and of neuroqa_test (1,813 questions). DTV2 degrades the AbdomenAtlas3
256^3 .npy our model reads (the dashboard input), written back as .npy.zst under a path containing "/npy256/ct/AbdomenAtlas3/<case>/"
so the loader's AbdomenAtlas3 geometry applies (its clean control is the original file); its anatomy records are the corpus'
datasets/anatomy/abdomenatlas3.jsonl. The DTV2 "manifests" dtv2_test_d200_<set>.jsonl are test_qa rows + "volume" (eval.py --qa).
NeuroQA goes the MR-RATE way (2 mm RAS NIfTI of every series, clean control through the same writer).

    $PY scripts/data/build_degraded_report_eval.py sample --datasets dtv2 neuroqa
    $PY scripts/data/build_degraded_report_eval.py records --datasets dtv2
    $PY scripts/data/build_degraded_report_eval.py degrade --workers 64 --only dtv2 neuroqa --tag vqa
    $PY scripts/data/build_degraded_report_eval.py manifests --datasets dtv2 neuroqa
    $PY scripts/data/build_degraded_report_eval.py hu --datasets dtv2 --workers 16

MedARC (user ~16:2x KST 11/19: "medarc랑 neurovfm도 이 표에 추가해줘") reads one atlas-space T1w per study (MR-RATE-atlas, 193 x 229 x 193
at 1 mm; NeuroQA: the same grid from scripts/build_neuroqa_medarc_atlas.py of the comparator tree), not our series. Its sets
(datasets mrrate_medarc / neuroqa_medarc, the studies of the MR-RATE / NeuroQA samples) apply the same MRI tasks with the same library
parameters on the same 2 mm RAS grid (here: of the atlas image), with the seed of that study's T1w series in the d200 set and Gibbs'
native matrix from that series' header, and the result is resampled back onto the atlas grid (trilinear); the clean control takes the
same round trip.

    $PY scripts/data/build_degraded_report_eval.py atlas
    $PY scripts/data/build_degraded_report_eval.py degrade --workers 48 --only mrrate_medarc neuroqa_medarc --tag medarc

MR-RATE since 2026-11-19 ~19:3x KST (user: "mr-rate에 대해 degradation실험한거는 캐시된 이미지, 결과 기록, 대시보드에서 지우고,
medarc에서 학습에 안쓴 150건으로 같은 과정 다시 해봐"): the 200 random studies' sets were deleted; `sample --datasets mrrate --x150
--force` takes MedARC's 150 held-out val studies (X150_IDS, 546 series) instead, then atlas / degrade / manifests as above. The
manifests keep their mrrate_study_report_list_val_d200_<set> names (150 rows each), so every later step runs unchanged.

DTV2 and NeuroQA since 2026-11-20 ~14:1x KST (user: "dtv랑 neuroqa는 degradation test를 subset 말고 전체에 대해서 다시 해봐"): `sample
--datasets dtv2 neuroqa --all --force` takes every usable row (DTV2's 10,000 questions on 991 CTs, NeuroQA's 1,813 on 243 studies), then
atlas / records / degrade / manifests / hu / hu_nvfm as above. The manifests keep their _d200_ names (logs/qwen35/eval_degraded_vqa/
archive_subset.sh moved the 200-question outputs aside); the volumes of the 200 are reused (fixed seed per volume).

NeuroVFM-LLM's upstream preprocess_image picks the slice axis as the one with a unique size and fails on the HU copies' 256^3 grid
("index 0 is out of bounds", as on 11/07 for its cube-sized scans), so `hu_nvfm` writes its copies of the CT HU sets with the slice
axis resampled to ~4 mm (its own through-plane target: it resamples every scan to 1 x 1 x 4 mm), in-plane untouched, manifests
<manifest>_d200_<set>_hunv:

    $PY scripts/data/build_degraded_report_eval.py hu_nvfm --workers 24
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CUBE_LIB = Path("/home/jovyan/data-1/woohyeon/Cube")
for _p in (str(REPO), str(CUBE_LIB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT = REPO / "datasets_vlm" / "degraded_report_eval"
META = REPO / "finetune" / "vlm" / "data_meta"
N_ROWS, SEED = 200, 0
X150_IDS = META / "mrrate_study_report_list_val_x150_ids.json"   # MedARC's 150 held-out MR-RATE val studies (sample --x150)
MANIFESTS = {"ctrate": "ctrate_report_list_val", "mrrate": "mrrate_study_report_list_val", "amosmm": "amosmm_report_val",
             "dtv2": "dtv2_test", "neuroqa": "neuroqa_test"}
MODALITY = {"ctrate": "ct", "mrrate": "mr", "amosmm": "ct", "dtv2": "ct", "neuroqa": "mr"}
VOL_DIR = {"ctrate": "CT-RATE", "mrrate": "MR-RATE", "amosmm": "AMOS-MM",     # "CT-RATE" in the path = its geometry route
           "dtv2": "DTV2", "neuroqa": "NeuroQA"}
NPY_ROUTE = ("ctrate", "dtv2")                   # written as their corpus' .npy.zst: bf16 [0, 1], geometry from the path
MULTI = ("mrrate", "neuroqa")                    # study rows: every series of r["volumes"]
DTV_QA = REPO / "datasets_vlm" / "DeepTumorVQA2" / "test_qa.jsonl"
DTV_NPY = REPO / "datasets" / "npy256" / "ct" / "AbdomenAtlas3"
DTV_CT = Path("/tmp/dtv2/benchmark/ct")          # the benchmark's own NIfTI (HU), <image_id>/ct.nii.gz
AA3_RECORDS = REPO / "datasets" / "anatomy" / "abdomenatlas3.jsonl"
ATLAS_SETS = {"mrrate_medarc": "mrrate", "neuroqa_medarc": "neuroqa"}   # MedARC's input: one atlas-space T1w per study
MR_ATLAS = Path("/tmp/cube_data/MR-RATE-atlas/mri")
NQ_ATLAS_INDEX = Path("/tmp/cube_data/NeuroQA-medarc-atlas/index.json")
MODALITY.update({"mrrate_medarc": "mr", "neuroqa_medarc": "mr"})
VOL_DIR.update({"mrrate_medarc": "MedARC-MR-RATE", "neuroqa_medarc": "MedARC-NeuroQA"})
BAD_VOLUMES = ("amos_5964.nii.gz",)                                          # known unreadable (CLAUDE.md)
TASKS = {
    "cube": {"ct": ("slice_thickness", "ct_low_dose", "ct_metal", "ct_motion"),
             "mr": ("slice_thickness", "mri_motion", "mri_b0", "mri_b1", "mri_gibbs")},
    "ext": {"ct": ("tio_anisotropy", "skimage_low_dose"),
            "mr": ("tio_anisotropy", "tio_motion", "tio_bias_field", "monai_gibbs")},
}
CLEAN = ("amosmm", "mrrate", "neuroqa", "mrrate_medarc", "neuroqa_medarc")   # clean controls written through the same writer
GRID = (256, 256, 256)
MR_SPACING = 2.0
CT_THICK_MM = (4.0, 6.0, 8.0)                    # Cube's 2 / 3 / 4 voxels at 2 mm
CTRATE_TS = Path("/home/jovyan/data-1/woohyeon/CT-RATE/dataset/ts_seg/ts_total/valid_fixed")
TS_PY = Path("/home/jovyan/data-1/.venvs/totalseg/bin/python")
# TotalSegmentator's CPU path calls torch.set_num_threads(multiprocessing.cpu_count()) = 288 threads per process here
# (11/19: 12 processes took the whole 96-core quota): one thread per process, then its command line
TS_ONE_THREAD = ("import multiprocessing, sys, torch; _set = torch.set_num_threads; "
                 "torch.set_num_threads = lambda n: _set(1); torch.set_num_threads(1); torch.set_num_interop_threads(1); "
                 "multiprocessing.cpu_count = lambda: 1; "
                 "from totalsegmentator.bin.TotalSegmentator import main; sys.argv = ['TotalSegmentator'] + sys.argv[1:]; "
                 "sys.exit(main())")
# TotalSegmentator v2 "total" labels -> the AbdomenAtlas3 mask names atlas_record reads (femurs, pelvic / RUQ sites)
TS_TO_ATLAS = {"femur_left": (75,), "femur_right": (76,), "bladder": (21,), "prostate": (22,), "colon": (20,),
               "intestine": (18,), "duodenum": (19,), "aorta": (52,), "postcava": (63,), "liver": (5,),
               "gall_bladder": (4,), "lung_left": (10, 11), "lung_right": (12, 13, 14), "kidney_left": (3,),
               "kidney_right": (2,), "spleen": (1,), "stomach": (6,), "pancreas": (7,)}
# skimage low dose: the [0, 1] volumes are percentile-normalised scans, read as -1024 .. 1000 HU
LD_HU = (-1024.0, 1000.0)
LD_MU_WATER = 0.0192                              # 1 / mm, ~70 keV
LD_I0 = 8.7e5                                     # photons per detector bin at full dose: with the modulation below, the
                                                  # soft-tissue noise of Cube's ct_low_dose on average over 3 CT-RATE and 3
                                                  # AMOS-MM slices at 25 / 5 % dose (per slice ext / cube 0.79-1.25)
LD_DOSE = (0.05, 0.25)
LD_ANGLES = 360
# tube current modulation (angular + z), the square-root rule: current ~ exp(p / 2) of each view's 90th-percentile line
# integral, relative to the volume's median view, within [1/4, 4] (11/19: without it the abdomen / pelvis and the air
# around the body were far noisier than Cube's ct_low_dose, which modulates too)
LD_AEC_EXP, LD_AEC_Q, LD_AEC_RANGE = 0.5, 90.0, (0.25, 4.0)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S KST", time.gmtime(time.time() + 9 * 3600))


def seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)


def row_volumes(ds: str, r: dict) -> list[str]:
    return [v["path"] for v in r["volumes"]] if ds in MULTI else [r["volume"]]


def source_rows(ds: str) -> list[dict]:
    """The pool a dataset's sample is drawn from. DTV2: the benchmark rows eval.py scores (a question and an A-D gold) whose
    AbdomenAtlas3 .npy, loader geometry and benchmark NIfTI are all here, each with "volume" = the .npy eval.py reads."""
    if ds != "dtv2":
        return read_jsonl(META / f"{MANIFESTS[ds]}.jsonl")
    from finetune.cube_vl.dataset import _aa3_geometry
    from cube.data.volume_preprocessing import resolve_npy_path
    geo, rows = _aa3_geometry(), []
    for r in read_jsonl(DTV_QA):
        vol = resolve_npy_path(DTV_NPY / r["image_id"] / "ct.npy")
        ok = ((r.get("mc_question") or "").strip() and (r.get("correct_option") or "").strip().upper() in "ABCD"
              and len((r.get("correct_option") or "").strip()) == 1 and vol.is_file() and r["image_id"] in geo
              and (DTV_CT / r["image_id"] / "ct.nii.gz").is_file())
        rows.append({**r, "volume": str(vol)} if ok else None)
    return rows


# ------------------------------------------------------------------------------------------------ sample
def cmd_sample(args) -> int:
    for ds in args.datasets:
        out = OUT / "samples" / f"{ds}.jsonl"
        if out.exists() and not args.force:
            print(f"[sample] {ds}: {out} exists (--force to redraw)")
            continue
        rows = source_rows(ds)
        ok = [i for i, r in enumerate(rows) if r is not None and not any(v.endswith(BAD_VOLUMES) for v in row_volumes(ds, r))]
        if ds == "mrrate" and args.x150:
            keep = {d["id"] for d in json.loads(X150_IDS.read_text())}
            pick = [i for i in ok if rows[i]["study_uid"].split(":")[-1].replace("study_", "") in keep]
            if len(pick) != len(keep):
                raise SystemExit(f"[fatal] {len(pick)} of the {len(keep)} held-out studies in {MANIFESTS[ds]}")
        elif args.all:                                                   # every usable row (dtv2 / neuroqa full sets)
            pick = ok
        else:
            pick = sorted(np.random.default_rng(SEED).choice(ok, N_ROWS, replace=False).tolist())
        write_jsonl(out, [{"row": i, **rows[i]} for i in pick])
        vols = {v for i in pick for v in row_volumes(ds, rows[i])}
        print(f"[sample] {ds}: {len(pick)} of {len(rows)} rows, {len(vols)} volumes -> {out}")
    return 0


def sampled_volumes(ds: str) -> list[str]:
    seen, out = set(), []
    for r in read_jsonl(OUT / "samples" / f"{ds}.jsonl"):
        for v in row_volumes(ds, r):
            if v not in seen:
                seen.add(v)
                out.append(v)
    return out


def cmd_atlas(args) -> int:
    """MedARC's sets: the studies of the MR-RATE / NeuroQA samples, each as its atlas-space T1w with the T1w series of the d200
    sample (seed and native resolution) -> samples/{mrrate_medarc,neuroqa_medarc}.jsonl."""
    out = []
    for r in read_jsonl(OUT / "samples" / "mrrate.jsonl"):
        sid = r["study_uid"].split(":")[-1].replace("study_", "")
        t1 = sorted(MR_ATLAS.glob(f"batch*/{sid}/atlas_img/{sid}_atlas_t1w-*.nii.gz"))
        ser = [v["path"] for v in r["volumes"] if v["seq"] == "t1w"]
        if not t1 or not ser:
            raise SystemExit(f"[fatal] {sid}: atlas T1w {len(t1)}, T1w series {len(ser)}")
        out.append({"study_uid": r["study_uid"], "sid": sid, "volume": str(t1[0]), "seed_ds": "mrrate", "seed_volume": ser[0]})
    write_jsonl(OUT / "samples" / "mrrate_medarc.jsonl", out)
    idx, nq, seen = json.loads(NQ_ATLAS_INDEX.read_text()), [], set()
    for r in read_jsonl(OUT / "samples" / "neuroqa.jsonl"):
        if r["study_uid"] in seen:
            continue
        seen.add(r["study_uid"])
        a = idx[r["study_uid"]]
        if a["t1w"] not in [v["path"] for v in r["volumes"]] or not Path(a["file"]).is_file():
            raise SystemExit(f"[fatal] {r['study_uid']}: atlas T1w {a['file']} / series {a['t1w']} not in the sampled row")
        nq.append({"study_uid": r["study_uid"], "volume": a["file"], "seed_ds": "neuroqa", "seed_volume": a["t1w"]})
    write_jsonl(OUT / "samples" / "neuroqa_medarc.jsonl", nq)
    print(f"[atlas] mrrate_medarc {len(out)} studies, neuroqa_medarc {len(nq)} studies")
    return 0


# ------------------------------------------------------------------------------------------------ anatomy records
def _ts_one(job) -> tuple[str, str]:
    src, dst = job
    if Path(dst).exists():
        return src, "exists"
    tmp = dst[: -len(".nii.gz")] + ".tmp.nii.gz"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOTALSEG_HOME_DIR":
           "/home/jovyan/data-1/.cache/totalsegmentator"}
    cmd = [str(TS_PY), "-c", TS_ONE_THREAD, "-i", src, "-o", tmp, "--ml", "--fast", "--device", "cpu", "--nr_thr_resamp", "1",
           "--nr_thr_saving", "1", "--quiet"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0 or not Path(tmp).exists():
        return src, f"rc {p.returncode}: {(p.stderr or p.stdout)[-300:]}"
    os.replace(tmp, dst)
    return src, "ok"


def cmd_segment(args) -> int:
    """TotalSegmentator --fast label maps of the sampled AMOS-MM volumes (CPU, one thread per process)."""
    d = OUT / "anatomy" / "amosmm_ts"
    d.mkdir(parents=True, exist_ok=True)
    jobs = [(v, str(d / Path(v).name)) for v in sampled_volumes("amosmm")]
    t0, n = time.time(), 0
    with Pool(args.workers) as pool:
        for src, status in pool.imap_unordered(_ts_one, jobs):
            n += 1
            print(f"[segment] {now()} {n}/{len(jobs)} {Path(src).name}: {status} ({time.time() - t0:.0f} s)", flush=True)
    return 0


def _record_one(job):
    import nibabel as nib
    import torch
    torch.set_num_threads(1)
    from cube.data.ct_anatomy import atlas_record, ctrate_record
    from cube.data.metal_implants_v4 import eligible_devices
    from cube.data.volume_preprocessing import load_and_preprocess_volume
    ds, vol = job
    try:
        if ds == "ctrate":
            stem = Path(vol).name.replace(".npy.zst", "")
            pid, sid = stem.split("_")[1], "_".join(stem.split("_")[:3])
            img = nib.load(str(CTRATE_TS / f"valid_{pid}" / sid / f"{stem}.nii.gz"))
            rec = ctrate_record(np.asanyarray(img.dataobj), img.affine)
        else:
            img = nib.load(str(OUT / "anatomy" / "amosmm_ts" / Path(vol).name))
            lab = np.asanyarray(img.dataobj).astype(np.int16)
            rec = ctrate_record(lab, img.affine)                       # vertebrae, aortic root, vein paths
            vol256 = load_and_preprocess_volume(vol, input_size=GRID)[0][0, 0].numpy()
            masks = {k: np.isin(lab, ids) for k, ids in TS_TO_ATLAS.items()}
            atl = atlas_record(masks, img.affine, vol256)              # femurs, pelvic / RUQ sites, refs
            for k, v in atl.items():
                if k not in ("source",) and k not in rec:
                    rec[k] = v
            if "orientation_ok" in atl:
                rec["orientation_ok"] = bool(atl["orientation_ok"]) and rec.get("orientation_ok", True)
            rec["source"] = "amosmm_totalseg_fast"
        rec = {"key": vol, **rec}
        rec["devices"] = eligible_devices(rec)
        return vol, rec, None
    except Exception as exc:                                           # noqa: BLE001
        return vol, None, f"{type(exc).__name__}: {exc}"[:300]


def dtv2_records() -> int:
    """The corpus' AbdomenAtlas3 records (the pretraining metal placement, on the same .npy grid), keyed by the sampled
    .npy path, with eligible_devices as for the other datasets."""
    from cube.data.metal_implants_v4 import eligible_devices
    by_case = {Path(r["key"]).parent.name: r for r in read_jsonl(AA3_RECORDS)}
    recs, miss = [], []
    for vol in sampled_volumes("dtv2"):
        r = by_case.get(Path(vol).parent.name)
        if r is None:
            miss.append(vol)
            continue
        r = {**r, "key": vol}
        r["devices"] = eligible_devices(r)
        recs.append(r)
    recs.sort(key=lambda r: r["key"])
    write_jsonl(OUT / "anatomy" / "dtv2.jsonl", recs)
    print(f"[records] dtv2: {len(recs)} records, {sum(1 for r in recs if r['devices'])} with a placeable device, "
          f"{len(miss)} volumes without a corpus record")
    return 0


def cmd_records(args) -> int:
    for ds in args.datasets:
        if ds == "dtv2":
            dtv2_records()
            continue
        jobs = [(ds, v) for v in sampled_volumes(ds)]
        recs, bad = [], []
        with Pool(args.workers) as pool:
            for vol, rec, err in pool.imap_unordered(_record_one, jobs):
                if err:
                    bad.append((vol, err))
                else:
                    recs.append(rec)
        recs.sort(key=lambda r: r["key"])
        write_jsonl(OUT / "anatomy" / f"{ds}.jsonl", recs)
        n_dev = sum(1 for r in recs if r["devices"])
        print(f"[records] {ds}: {len(recs)} records, {n_dev} with a placeable device, {len(bad)} failed")
        for vol, err in bad[:10]:
            print(f"  failed {vol}: {err}")
    return 0


# ------------------------------------------------------------------------------------------------ grids and writers
def npy_affine_any(a: np.ndarray, shape_src, shape_new) -> np.ndarray:
    """Affine of an F.interpolate(align_corners=False) resample of a source laid out (x, y, z) to shape_new."""
    a = np.asarray(a, dtype=np.float64)
    scale = np.array([n / m for n, m in zip(shape_src, shape_new)], dtype=np.float64)
    out = a.copy()
    out[:3, :3] = a[:3, :3] * scale
    out[:3, 3] = a[:3, :3] @ (0.5 * scale - 0.5) + a[:3, 3]
    return out


def ct_grid(path: str):
    """(the loader's 256^3 grid [D, H, W] float32 in [0, 1], affine of that grid laid out (x, y, z))."""
    from finetune.cube_vl.dataset import _ctrate_affine, loader_g2w
    from cube.data.geometry_reformat import loader_grid_to_world
    from cube.data.volume_preprocessing import load_and_preprocess_volume
    vol, meta = load_and_preprocess_volume(path, input_size=GRID)
    if "/npy256/ct/AbdomenAtlas3/" in path:                              # DTV2: the loader's AbdomenAtlas3 table
        from finetune.cube_vl.dataset import _aa3_geometry
        a_src, shape_src = _aa3_geometry()[Path(path).parent.name]
    elif path.endswith(".npy.zst") or path.endswith(".npy"):
        a_src, shape_src = _ctrate_affine(Path(path).name.replace(".zst", "").replace(".npy", ""))
    else:
        a_src, shape_src = meta["affine"], meta["orig_shape_xyz"]
    aff = npy_affine_any(a_src, shape_src, GRID)
    g2w = loader_g2w(path, meta if "affine" in meta else None)
    if not np.allclose(loader_grid_to_world(aff, GRID, GRID), g2w, atol=1e-4):
        raise ValueError(f"{path}: the rewritten grid would not map to the loader's world frame")
    return vol[0, 0].float().numpy(), aff


def mr_grid(path: str, native_from: str | None = None):
    """(the 2 mm RAS grid [S, R, A] float32 in [0, 1] of the whole field of view, its affine laid out (R, A, S),
    Gibbs' native matrix along (S, R, A), sequence family). native_from: the file whose header gives the native voxel size (an
    atlas image: its study's T1w series), applied to this field of view."""
    import nibabel as nib
    import torch
    import torch.nn.functional as F
    import degradation as dg
    from cube.data.nii_zst import load_nii_zst
    from cube.data.volume_preprocessing import normalize_volume_01
    img = load_nii_zst(path) if path.endswith(".nii.zst") else nib.load(path)
    can = nib.as_closest_canonical(img)
    data = np.asanyarray(can.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    x = normalize_volume_01(np.moveaxis(data, 2, 0))[0]                 # (S, R, A)
    zooms = [float(z) for z in can.header.get_zooms()[:3]]               # (R, A, S)
    new = [max(1, int(round(n * z / MR_SPACING))) for n, z in zip(x.shape, (zooms[2], zooms[0], zooms[1]))]
    vol = F.interpolate(torch.from_numpy(np.ascontiguousarray(x))[None, None], size=tuple(new), mode="trilinear",
                        align_corners=False)[0, 0].numpy()
    shape_src_xyz = data.shape[:3]
    aff = npy_affine_any(can.affine, shape_src_xyz, (new[1], new[2], new[0]))
    hdr = img if native_from is None else (load_nii_zst(native_from) if native_from.endswith(".nii.zst") else nib.load(native_from))
    a_inv = np.linalg.inv(np.asarray(hdr.affine, dtype=np.float64)[:3, :3])
    native = [int(max(8, min(n, round(n * MR_SPACING * float(np.linalg.norm(a_inv @ np.asarray(e)))))))
              for n, e in zip(new, ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))]
    return vol.astype(np.float32), aff, native, dg.infer_sequence_type(path)


def out_path(ds: str, lib: str, task: str, vol: str) -> Path:
    name = Path(vol).name
    if ds == "ctrate":
        rel = name                                                        # valid_X_Y_Z.npy.zst
    elif ds == "mrrate":
        rel = f"{Path(vol).parent.parent.name}/{name.replace('.nii.zst', '.nii.gz')}"
    elif ds == "dtv2":                                                    # the loader's AbdomenAtlas3 rule: <case>/ct.npy.zst
        rel = f"npy256/ct/AbdomenAtlas3/{Path(vol).parent.name}/ct.npy.zst"
    elif ds == "neuroqa":                                                 # names repeat across subjects (HCP-YA, WMH)
        rel = str(Path(vol).relative_to(REPO / "datasets"))
    elif ds in ATLAS_SETS:                                                # <study>_atlas_t1w*.nii.gz, one per study
        rel = name
    else:
        rel = name
    return OUT / "vol" / VOL_DIR[ds] / lib / task / rel


def write_volume(ds: str, path: Path, arr: np.ndarray, aff: np.ndarray) -> None:
    """arr: [D, H, W] on the dataset's grid, written atomically in the format the loader reads: CT-RATE's .npy route has
    no normalisation, so [0, 1] as its corpus; the NIfTI routes are percentile-normalised by the loader like any scan,
    so only values below 0 (below air / negative magnitude) are clipped."""
    import nibabel as nib
    import torch
    from cube.data.npy_zst import save_npy_zst
    from cube.data.volume_preprocessing import bfloat16_tensor_to_uint16_numpy
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr, 0.0, 1.0 if ds in NPY_ROUTE else None).astype(np.float32)
    if ds in NPY_ROUTE:
        tmp = path.with_name(path.name + ".tmp")
        bits = bfloat16_tensor_to_uint16_numpy(torch.from_numpy(arr).to(torch.bfloat16))[None]
        save_npy_zst(bits, tmp)
        os.replace(tmp, path)
        return
    tmp = path.with_name(path.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(nib.Nifti1Image(np.ascontiguousarray(np.moveaxis(arr, 0, 2)), aff), str(tmp))
    os.replace(tmp, path)


def write_atlas(path: Path, arr: np.ndarray, aff: np.ndarray, atlas: str) -> None:
    """An atlas set's output: the 2 mm grid [S, R, A] (affine laid out (R, A, S)) resampled back onto the atlas image's own grid
    (trilinear through world coordinates), written float32 with the atlas header (MedARC scales each image by its p1-p99 itself)."""
    import nibabel as nib
    from scipy.ndimage import map_coordinates
    ref = nib.load(atlas)
    ijk = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float64) for n in ref.shape[:3]], indexing="ij"), 0).reshape(3, -1)
    ras = (np.linalg.inv(np.asarray(aff, dtype=np.float64)) @ ref.affine @ np.vstack([ijk, np.ones(ijk.shape[1])]))[:3]
    src = np.ascontiguousarray(np.moveaxis(np.clip(arr, 0.0, None).astype(np.float32), 0, 2))   # [S, R, A] -> (R, A, S)
    out = map_coordinates(src, ras, order=1, mode="constant", cval=0.0).reshape(ref.shape[:3]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name.replace(".nii.gz", ".tmp.nii.gz"))
    img = nib.Nifti1Image(out, ref.affine, ref.header)
    img.header.set_data_dtype(np.float32)
    nib.save(img, str(tmp))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ degradations
def cube_task(ds: str, task: str, vol: np.ndarray, ctx: dict, seed: int) -> tuple[np.ndarray, dict]:
    import dataclasses
    import torch
    import degradation as dg
    x = torch.from_numpy(vol)
    if MODALITY[ds] == "ct":
        if task == "slice_thickness":
            dz = ctx["dz"]
            levels = tuple(sorted({max(2, int(round(mm / dz))) for mm in CT_THICK_MM}))
            params = dataclasses.replace(dg.CUBE, slice_thickness_levels=levels,
                                         slice_thickness_weights=(1.0,) * len(levels))
            y = dg.synthesize(x, task, modality="ct", seed=seed, params=params)
            return y.numpy(), {"levels_vox": levels, "dz_mm": round(dz, 3)}
        rec = ctx.get("record") if task == "ct_metal" else None
        y = dg.synthesize(x, task, modality="ct", anatomy=rec, seed=seed)
        return y.numpy(), {}
    y = dg.synthesize(x, task, modality="mr", sequence_type=ctx["sequence"],
                      native_shape=ctx["native"] if task == "mri_gibbs" else None, seed=seed)
    return y.numpy(), {"sequence": ctx["sequence"]}


def ext_task(ds: str, task: str, vol: np.ndarray, aff: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    import torch
    torch.manual_seed(seed)
    if task == "skimage_low_dose":
        return skimage_low_dose(vol, aff, seed)
    if task == "monai_gibbs":
        from monai.transforms import RandGibbsNoise
        t = RandGibbsNoise(prob=1.0, alpha=(0.0, 1.0))
        t.set_random_state(seed=seed % (2 ** 32))
        y = t(torch.from_numpy(vol)[None])
        y = y.as_tensor() if hasattr(y, "as_tensor") else y
        return np.asarray(y[0], dtype=np.float32), {"alpha": float(getattr(t, "sampled_alpha", -1.0))}
    import torchio as tio
    subj = tio.Subject(img=tio.ScalarImage(tensor=torch.from_numpy(np.ascontiguousarray(np.moveaxis(vol, 0, 2)))[None],
                                           affine=aff))
    if task == "tio_anisotropy":
        t = tio.RandomAnisotropy(axes=(2,) if MODALITY[ds] == "ct" else (0, 1, 2))
    elif task == "tio_motion":
        t = tio.RandomMotion()
    elif task == "tio_bias_field":
        t = tio.RandomBiasField()
    else:
        raise KeyError(task)
    y = t(subj)
    hist = [str(h) for h in y.history]
    return np.moveaxis(y["img"].data[0].numpy(), 2, 0).astype(np.float32), {"applied": hist[-1][:300] if hist else ""}


def skimage_low_dose(vol: np.ndarray, aff: np.ndarray, seed: int, dose: float | None = None) -> tuple[np.ndarray, dict]:
    """Per axial slice (D): pseudo-HU -> attenuation -> parallel-beam Radon (scikit-image) -> Poisson counts at a dose
    fraction of LD_I0, modulated per view (LD_AEC_*) -> -log; the FBP of (noisy - clean) line integrals is the noise
    image, added to the slice."""
    from skimage.transform import iradon, radon
    rng = np.random.default_rng(seed)
    dose = float(rng.uniform(*LD_DOSE)) if dose is None else float(dose)
    vx = np.sqrt((np.asarray(aff)[:3, :3] ** 2).sum(0))                    # mm per voxel along x, y, z
    px = float(np.mean(vx[:2]))                                            # in-plane (H = x, W = y)
    lo, hi = LD_HU
    theta = np.linspace(0.0, 180.0, LD_ANGLES, endpoint=False)
    sinos = []
    for d in range(vol.shape[0]):
        hu = vol[d].astype(np.float64) * (hi - lo) + lo
        mu = np.clip(LD_MU_WATER * (1.0 + hu / 1000.0), 0.0, None)
        sinos.append(radon(mu * px, theta=theta, circle=False))
    q = np.stack([np.percentile(p, LD_AEC_Q, axis=0) for p in sinos])     # [D, views]
    gain = np.clip(np.exp(LD_AEC_EXP * (q - np.median(q))), *LD_AEC_RANGE)
    out = np.empty_like(vol)
    for d, p in enumerate(sinos):
        i0 = LD_I0 * dose * gain[d][None, :]
        counts = rng.poisson(i0 * np.exp(-p)).astype(np.float64)
        p_noisy = -np.log(np.maximum(counts, 1.0) / i0)
        noise_mu = iradon(p_noisy - p, theta=theta, filter_name="ramp", circle=False,
                          output_size=max(vol.shape[1:])) / px
        noise_mu = noise_mu[: vol.shape[1], : vol.shape[2]]
        out[d] = vol[d] + (1000.0 * noise_mu / LD_MU_WATER) / (hi - lo)
    return out.astype(np.float32), {"dose_fraction": round(dose, 4), "i0": LD_I0,
                                    "aec_gain_p5_p95": [round(float(np.percentile(gain, 5)), 3),
                                                        round(float(np.percentile(gain, 95)), 3)]}


# ------------------------------------------------------------------------------------------------ degrade
_RECORDS: dict = {}
_SEEDS: dict = {}                                    # atlas image -> (dataset, T1w series) whose d200 seed it takes


def _init_worker() -> None:
    import torch
    torch.set_num_threads(1)
    for ds in ATLAS_SETS:
        p = OUT / "samples" / f"{ds}.jsonl"
        if p.exists():
            for r in read_jsonl(p):
                _SEEDS[r["volume"]] = (r["seed_ds"], r["seed_volume"])
    for ds in ("ctrate", "amosmm", "dtv2"):
        p = OUT / "anatomy" / f"{ds}.jsonl"
        if p.exists():
            for r in read_jsonl(p):
                _RECORDS[r["key"]] = r


def _degrade_volume(job) -> list[dict]:
    """All pending (library, task) outputs of one volume: its grid is built once."""
    ds, vol, todo = job
    stats = []
    try:
        t0 = time.time()
        if MODALITY[ds] == "ct":
            grid, aff = ct_grid(vol)
            dz = float(np.linalg.norm(aff[:3, 2]))                          # mm per D voxel (source z)
            ctx = {"dz": dz, "record": _RECORDS.get(vol)}
        else:
            grid, aff, native, seq = mr_grid(vol, native_from=_SEEDS[vol][1] if ds in ATLAS_SETS else None)
            ctx = {"native": native, "sequence": seq}
        t_grid = time.time() - t0
    except Exception as exc:                                                # noqa: BLE001
        return [{"ds": ds, "volume": vol, "lib": lib, "task": task, "error": f"grid: {type(exc).__name__}: {exc}"[:400]}
                for lib, task in todo]
    for lib, task in todo:
        dst = out_path(ds, lib, task, vol)
        t1 = time.time()
        rec = {"ds": ds, "volume": vol, "lib": lib, "task": task, "out": str(dst), "shape": list(grid.shape),
               "grid_s": round(t_grid, 1)}
        try:
            seed = seed_of(*(_SEEDS[vol] if ds in ATLAS_SETS else (ds, vol)), lib, task)
            if task == "clean":
                y, info = grid, {}
            elif task == "ct_metal" and ctx.get("record") is None and ds == "dtv2":
                rec.update(skipped="no corpus anatomy record")              # 7 of the 179 sampled DTV2 scans
                stats.append(rec)
                continue
            elif task == "ct_metal" and ctx.get("record") is None:
                raise ValueError("no anatomy record (run records first)")
            elif task == "ct_metal" and not ctx["record"].get("devices"):
                rec.update(skipped="no placeable device")
                stats.append(rec)
                continue
            elif lib == "cube":
                y, info = cube_task(ds, task, grid, ctx, seed)
            else:
                y, info = ext_task(ds, task, grid, aff, seed)
            y = np.asarray(y, dtype=np.float32).reshape(grid.shape)
            if not np.isfinite(y).all():
                raise ValueError("non-finite output")
            rec.update(seed=seed, info=info, mad=round(float(np.abs(np.clip(y, 0, 1) - grid).mean()), 5),
                       out_min=round(float(y.min()), 4), out_max=round(float(y.max()), 4),
                       clipped=round(float(((y < 0) | (y > 1)).mean()), 5))
            if ds in ATLAS_SETS:
                write_atlas(dst, y, aff, vol)
            else:
                write_volume(ds, dst, y, aff)
            rec["s"] = round(time.time() - t1, 1)
        except Exception as exc:                                            # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"[:400]
            rec["trace"] = traceback.format_exc()[-800:]
        stats.append(rec)
    return stats


def plan(only: set | None) -> list[tuple]:
    jobs = []
    for ds in list(MANIFESTS) + [d for d in ATLAS_SETS if (OUT / "samples" / f"{d}.jsonl").exists()]:
        mod = MODALITY[ds]
        pairs = [(lib, t) for lib in ("cube", "ext") for t in TASKS[lib][mod]]
        if ds in CLEAN:
            pairs = [("clean", "clean")] + pairs
        if only:
            pairs = [(lib, t) for lib, t in pairs if f"{ds}:{lib}" in only or f"{ds}:{lib}:{t}" in only or ds in only]
        for vol in sampled_volumes(ds):
            todo = [(lib, t) for lib, t in pairs if not out_path(ds, lib, t, vol).exists()]
            if todo:
                jobs.append((ds, vol, todo))
    return jobs


def cmd_degrade(args) -> int:
    only = set(args.only) if args.only else None
    jobs = plan(only)
    done = set()
    stats_path = OUT / f"stats_{args.tag}.jsonl" if args.tag else OUT / "stats.jsonl"
    for sp in OUT.glob("stats*.jsonl"):                                   # skipped metal: no output file to test
        done |= {(r["ds"], r["volume"], r["lib"], r["task"]) for r in read_jsonl(sp) if r.get("skipped")}
    jobs = [(ds, vol, [p for p in todo if (ds, vol, *p) not in done]) for ds, vol, todo in jobs]
    jobs = [j for j in jobs if j[2]]
    if args.limit:
        jobs = jobs[: args.limit]
    # the slow volumes first: CT before MRI, so the pool ends evenly
    jobs.sort(key=lambda j: (MODALITY[j[0]] != "ct", -len(j[2])))
    n_out = sum(len(j[2]) for j in jobs)
    print(f"[degrade] {now()} {len(jobs)} volumes, {n_out} outputs, {args.workers} workers", flush=True)
    t0, k, n_err = time.time(), 0, 0
    with Pool(args.workers, initializer=_init_worker) as pool, open(stats_path, "a") as f:
        for stats in pool.imap_unordered(_degrade_volume, jobs):
            for s in stats:
                f.write(json.dumps(s) + "\n")
                k += 1
                n_err += "error" in s
            f.flush()
            if k % 50 < len(stats) or k == n_out:
                el = time.time() - t0
                print(f"[degrade] {now()} {k}/{n_out} outputs, {n_err} errors, {el / 60:.1f} min, "
                      f"eta {(n_out - k) * el / max(k, 1) / 60:.1f} min", flush=True)
    return 1 if n_err else 0


# ------------------------------------------------------------------------------------------------ manifests
def cmd_manifests(args) -> int:
    for ds in args.datasets:
        man = MANIFESTS[ds]
        rows = read_jsonl(OUT / "samples" / f"{ds}.jsonl")
        mod = MODALITY[ds]
        sets = [("clean", "clean")] + [(lib, t) for lib in ("cube", "ext") for t in TASKS[lib][mod]]
        for lib, task in sets:
            out_rows, missing = [], 0
            for r in rows:
                r = {k: v for k, v in r.items() if k not in ("row", "volume_choices")}
                if lib == "clean" and ds not in CLEAN:
                    out_rows.append(r)                                     # CT-RATE: the original file
                    continue
                if ds in MULTI:
                    vols = []
                    for v in r["volumes"]:
                        p = out_path(ds, lib, task, v["path"])
                        vols.append({**v, "path": str(p), "name": p.name})
                    if not all(Path(v["path"]).exists() for v in vols):
                        missing += 1
                        continue
                    r = {**r, "volumes": vols, "volume": vols[0]["path"]}
                else:
                    p = out_path(ds, lib, task, r["volume"])
                    if not p.exists():
                        missing += 1
                        continue
                    r = {**r, "volume": str(p)}
                out_rows.append(r)
            name = f"{man}_d200_clean" if lib == "clean" else f"{man}_d200_{lib}_{task}"
            write_jsonl(META / f"{name}.jsonl", out_rows)
            print(f"[manifests] {name}: {len(out_rows)} rows" + (f" ({missing} without an output)" if missing else ""))
    return 0


# ------------------------------------------------------------------------------------------------ preview
def cmd_preview(args) -> int:
    """Mid-slices (three views) of the clean grid and of every set for 2 volumes per dataset -> preview/<ds>_<k>.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cube.data.nii_zst import load_nii_zst  # noqa: F401
    (OUT / "preview").mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        mod = MODALITY[ds]
        sets = [(lib, t) for lib in ("cube", "ext") for t in TASKS[lib][mod]]
        vols = sampled_volumes(ds)
        for k, vol in enumerate(vols[:: max(1, len(vols) // 2)][:2]):
            clean = ct_grid(vol)[0] if mod == "ct" else mr_grid(vol)[0]
            arrs = [("clean", clean)]
            for lib, t in sets:
                p = out_path(ds, lib, t, vol)
                if p.exists():
                    arrs.append((f"{lib}:{t}", load_written(ds, p)))
            fig, axes = plt.subplots(3, len(arrs), figsize=(2.6 * len(arrs), 8))
            for j, (name, a) in enumerate(arrs):
                c = [s // 2 for s in a.shape]
                for i, img in enumerate((a[c[0]], a[:, c[1], :], a[:, :, c[2]])):
                    axes[i, j].imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower")
                    axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
                axes[0, j].set_title(name, fontsize=8)
            fig.suptitle(f"{ds}: {Path(vol).name}", fontsize=9)
            fig.tight_layout()
            png = OUT / "preview" / f"{ds}_{k}.png"
            fig.savefig(png, dpi=80)
            plt.close(fig)
            print(f"[preview] {png}")
    return 0


def load_written(ds: str, p: Path) -> np.ndarray:
    import nibabel as nib
    from cube.data.npy_zst import load_npy_zst
    from cube.data.volume_preprocessing import uint16_numpy_to_bfloat16_tensor
    if ds in NPY_ROUTE:
        return uint16_numpy_to_bfloat16_tensor(load_npy_zst(p)).float().numpy()[0]
    return np.moveaxis(np.asanyarray(nib.load(str(p)).dataobj), 2, 0).astype(np.float32)


# ------------------------------------------------------------------------------------------------ HU copies
def native_ct(ds: str, vol: str) -> str:
    """The original scan behind a sampled CT row: CT-RATE's .npy.zst sits next to its release NIfTI."""
    if ds == "ctrate":
        p = Path(vol).resolve()
        return str(p.with_name(p.name.replace(".npy.zst", ".nii.gz")))
    return vol


TS_TOTAL = Path("/tmp/cube_data/CT-RATE/dataset/ts_seg/ts_total")    # the release's TotalSegmentator maps


def hu_path(ds: str, lib: str, task: str, vol: str) -> Path:
    """CT-RATE keeps the release layout valid_fixed/<case>/<series>/ (RadSight's TotalSegmentator-box adapter finds the
    mask by that relative path); DTV2 the benchmark's <image_id>/ct.nii.gz."""
    if ds == "ctrate":
        rel = vol.split("/valid_fixed/", 1)[1].replace(".npy.zst", ".nii.gz")
        return OUT / "hu" / VOL_DIR[ds] / lib / task / "valid_fixed" / rel
    if ds == "dtv2":
        return OUT / "hu" / VOL_DIR[ds] / lib / task / Path(vol).parent.name / "ct.nii.gz"
    return OUT / "hu" / VOL_DIR[ds] / lib / task / Path(vol).name


def dtv2_crop(vol: str, grid: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int], dict]:
    """Where an AbdomenAtlas3 .npy sits in its DTV2 benchmark scan. The .npy is AbdomenAtlas3.0Mini's ct.nii.gz on the loader
    grid, a crop of the benchmark scan (x / y on 177 of 179 sampled scans, z on 8) that kept the full scan's header affine
    (identical on all 179), so its voxel (i, j, k) is the benchmark's (i + x0, j + y0, k + z0). (x0, y0): template matching
    of the z-means (benchmark HU clipped to [-1000, 1000]); z0: the z profile inside that window. -> (the crop's true
    affine, (x0, y0, z0), match scores)."""
    import nibabel as nib
    import torch
    import torch.nn.functional as F
    from skimage.feature import match_template
    from finetune.cube_vl.dataset import _aa3_geometry
    a_src, (sx, sy, sz) = _aa3_geometry()[Path(vol).parent.name]
    img = nib.load(str(DTV_CT / Path(vol).parent.name / "ct.nii.gz"))
    if not np.allclose(a_src, img.affine, atol=1e-3):
        raise ValueError(f"{vol}: the geometry table's affine is not the benchmark header's")
    bench = np.clip(np.asanyarray(img.dataobj).astype(np.float32), -1000.0, 1000.0)
    bx, by, bz = bench.shape
    if sx > bx or sy > by or sz > bz:
        raise ValueError(f"{vol}: crop {sx, sy, sz} larger than the scan {bench.shape}")

    def resize(x, size):
        return F.interpolate(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None], size=size,
                             mode="bilinear" if x.ndim == 2 else "linear", align_corners=False)[0, 0].numpy()
    crop_xy = resize(grid.mean(0), (sx, sy))                              # grid [D, H, W] = (z, x, y)
    s_xy = 1.0
    if (sx, sy) == (bx, by):
        x0 = y0 = 0
    else:
        m = match_template(bench.mean(2), crop_xy)
        x0, y0 = (int(v) for v in np.unravel_index(int(np.argmax(m)), m.shape))
        s_xy = float(m.max())
    z0, s_z = 0, 1.0
    if sz != bz:
        prof = bench[x0:x0 + sx, y0:y0 + sy].mean((0, 1))
        cz = resize(grid.mean((1, 2)), (sz,))
        sc = [float(np.corrcoef(prof[k:k + sz], cz)[0, 1]) for k in range(bz - sz + 1)]
        z0, s_z = int(np.argmax(sc)), float(np.max(sc))
    t = np.eye(4)
    t[:3, 3] = (x0, y0, z0)
    return np.asarray(img.affine, dtype=np.float64) @ t, (x0, y0, z0), {"match_xy": round(s_xy, 4), "match_z": round(s_z, 4)}


def dtv2_hu_range(vol: str, grid: np.ndarray, step: int = 4) -> tuple[float, float, np.ndarray, dict]:
    """lo, hi of an AbdomenAtlas3 .npy's normalisation (its source NIfTI is gone) and the true affine of its grid: the
    benchmark NIfTI of the same scan is sampled at the grid's voxel centres (every step-th voxel, trilinear) through the
    crop's true affine (dtv2_crop), and HU = lo + v (hi - lo) is fitted by least squares on the voxels the normalisation did
    not clip (0.02 < v < 0.98). The fit's r and residual SD go into hu_stats."""
    import nibabel as nib
    from scipy.ndimage import map_coordinates
    from finetune.cube_vl.dataset import _aa3_geometry
    a_true, off, match = dtv2_crop(vol, grid)
    _, shape_src = _aa3_geometry()[Path(vol).parent.name]
    aff = npy_affine_any(a_true, shape_src, GRID)
    img = nib.load(str(DTV_CT / Path(vol).parent.name / "ct.nii.gz"))
    src = np.asanyarray(img.dataobj).astype(np.float32)
    d, h, w = np.meshgrid(*[np.arange(0, n, step) for n in grid.shape], indexing="ij")
    xyz1 = np.stack([h.ravel(), w.ravel(), d.ravel(), np.ones(h.size)]).astype(np.float64)   # the HU copy is laid out (H, W, D)
    ijk = (np.linalg.inv(img.affine) @ aff @ xyz1)[:3]
    hu = map_coordinates(src, ijk, order=1, mode="constant", cval=np.nan)
    v = grid[::step, ::step, ::step].ravel().astype(np.float64)
    ok = np.isfinite(hu) & (v > 0.02) & (v < 0.98)
    if ok.sum() < 1000:
        raise ValueError(f"{vol}: {int(ok.sum())} voxels to fit the HU range on")
    a, b = np.linalg.lstsq(np.stack([v[ok], np.ones(int(ok.sum()))], 1), hu[ok], rcond=None)[0]
    res = hu[ok] - (a * v[ok] + b)
    fit = {"crop_offset": list(off), **match, "fit_r": round(float(np.corrcoef(v[ok], hu[ok])[0, 1]), 5),
           "fit_n": int(ok.sum()), "fit_resid_sd": round(float(res.std()), 2),
           "fit_resid_mad": round(float(np.median(np.abs(res))), 2), "in_fov": round(float(np.isfinite(hu).mean()), 4)}
    return float(b), float(a + b), aff, fit


def _hu_one(job) -> list[dict]:
    """One sampled CT volume: the loader's normalisation range of its original scan (normalize_volume_01's lo, hi),
    then every set's 256^3 grid array mapped back by the inverse, v * (hi - lo + 1e-6) + lo, and written as an int16
    NIfTI on the same grid and affine. HU below lo or above hi were clipped at normalisation and stay clipped."""
    ds, vol, sets = job
    import nibabel as nib
    from cube.data.volume_preprocessing import load_and_preprocess_volume
    try:
        fit = {}
        if ds == "dtv2":                                                    # no source NIfTI: fitted on the benchmark's,
            clean, _ = ct_grid(vol)                                         # the copies on the crop's true affine
            lo, hi, aff, fit = dtv2_hu_range(vol, clean)
        else:
            _, meta = load_and_preprocess_volume(native_ct(ds, vol), input_size=GRID)
            lo, hi = float(meta["norm_lo"]), float(meta["norm_hi"])
        if ds == "ctrate":
            clean, aff = ct_grid(vol)
        elif ds != "dtv2":
            clean, aff = None, nib.load(str(out_path(ds, "clean", "clean", vol))).affine
        out = []
        if ds == "ctrate":                                                  # its TotalSegmentator map on the same grid
            src = TS_TOTAL / "valid_fixed" / vol.split("/valid_fixed/", 1)[1].replace(".npy.zst", ".nii.gz")
            if src.exists():
                lab = resample_labels(nib.load(str(src)), aff, GRID)
                dst = ts_grid_path(vol)
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name.replace(".nii.gz", ".tmp.nii.gz"))
                nib.save(nib.Nifti1Image(lab, aff), str(tmp))
                os.replace(tmp, dst)
                out.append({"ds": ds, "vol": vol, "lib": "ts_total", "out": str(dst), "labelled": int((lab > 0).sum())})
            else:
                out.append({"ds": ds, "vol": vol, "lib": "ts_total", "skip": f"no mask {src}"})
        for lib, task in sets:
            src = (Path(vol) if ds in NPY_ROUTE else out_path(ds, lib, task, vol)) if lib == "clean" \
                else out_path(ds, lib, task, vol)
            if not src.exists():
                out.append({"ds": ds, "vol": vol, "lib": lib, "task": task, "skip": "no grid volume"})
                continue
            arr = clean if (lib == "clean" and clean is not None) else load_written(ds, src)
            hu = np.clip(np.rint(arr.astype(np.float64) * (hi - lo + 1e-6) + lo), -32768, 32767).astype(np.int16)
            dst = hu_path(ds, lib, task, vol)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name.replace(".nii.gz", ".tmp.nii.gz"))
            img = nib.Nifti1Image(np.ascontiguousarray(np.moveaxis(hu, 0, 2)), aff)
            img.header.set_data_dtype(np.int16)
            nib.save(img, str(tmp))
            os.replace(tmp, dst)
            out.append({"ds": ds, "vol": vol, "lib": lib, "task": task, "lo": lo, "hi": hi, "out": str(dst),
                        "hu_mean": round(float(hu.mean()), 3), **fit})
        return out
    except Exception:
        return [{"ds": ds, "vol": vol, "error": traceback.format_exc(limit=4)}]


NVFM_DZ = 4.0                                    # NeuroVFM-LLM's through-plane spacing (it resamples to 1 x 1 x 4 mm)


def _hu_nvfm_one(job) -> dict:
    src, dst = job
    import nibabel as nib
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    try:
        img = nib.load(src)
        a = np.asanyarray(img.dataobj).astype(np.float32)                 # (H, W, D) = (x, y, slices)
        aff = np.asarray(img.affine, dtype=np.float64)
        dz = float(np.linalg.norm(aff[:3, 2]))
        nz = max(8, int(round(a.shape[2] * dz / NVFM_DZ)))
        if nz in a.shape[:2]:                                             # keep the slice size unique (its slice-axis rule)
            nz -= 1
        y = F.interpolate(torch.from_numpy(a)[None, None], size=(a.shape[0], a.shape[1], nz), mode="trilinear",
                          align_corners=False)[0, 0].numpy()
        out = npy_affine_any(aff, a.shape, (a.shape[0], a.shape[1], nz))
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.replace(".nii.gz", ".tmp.nii.gz")
        o = nib.Nifti1Image(np.clip(np.rint(y), -32768, 32767).astype(np.int16), out)
        o.header.set_data_dtype(np.int16)
        nib.save(o, tmp)
        os.replace(tmp, dst)
        return {"src": src, "out": dst, "nz": nz, "dz_mm": round(dz, 3), "new_dz_mm": round(dz * a.shape[2] / nz, 3)}
    except Exception as exc:                                              # noqa: BLE001
        return {"src": src, "error": f"{type(exc).__name__}: {exc}"[:300]}


def cmd_hu_nvfm(args) -> int:
    """NeuroVFM-LLM copies of the CT HU sets (module docstring) and their manifests <manifest>_d200_<set>_hunv (same rows)."""
    mans = {}
    for ds in ("ctrate", "dtv2"):
        for lib, task in [("clean", "clean")] + [(lib, t) for lib in ("cube", "ext") for t in TASKS[lib]["ct"]]:
            name = f"{MANIFESTS[ds]}_d200_clean" if lib == "clean" else f"{MANIFESTS[ds]}_d200_{lib}_{task}"
            mans[name] = read_jsonl(META / f"{name}_hu.jsonl")
    nv = lambda v: v.replace("/degraded_report_eval/hu/", "/degraded_report_eval/hu_nvfm/")   # noqa: E731
    jobs = sorted({(r["volume"], nv(r["volume"])) for rows in mans.values() for r in rows})
    print(f"[hu_nvfm] {len(jobs)} HU copies, {args.workers} workers", flush=True)
    err = 0
    with Pool(max(1, args.workers)) as pool, open(OUT / "hu_nvfm_stats.jsonl", "a") as fh:
        for r in pool.imap_unordered(_hu_nvfm_one, jobs):
            fh.write(json.dumps(r) + "\n")
            err += "error" in r
    for name, rows in mans.items():
        out = [{**r, "volume": nv(r["volume"])} for r in rows if Path(nv(r["volume"])).exists()]
        write_jsonl(META / f"{name}_hunv.jsonl", out)
        print(f"[hu_nvfm] {name}_hunv: {len(out)} rows")
    return 1 if err else 0


def cmd_hu(args) -> int:
    """HU NIfTI copies of the CT sets for comparator models that window Hounsfield units themselves, and their
    manifests <manifest>_d200_<set>_hu (same rows and order as the loader manifests)."""
    jobs = []
    for ds in args.datasets:
        mod = MODALITY[ds]
        sets = [("clean", "clean")] + [(lib, t) for lib in ("cube", "ext") for t in TASKS[lib][mod]]
        for vol in dict.fromkeys(r["volume"] for r in read_jsonl(OUT / "samples" / f"{ds}.jsonl")):
            jobs.append((ds, vol, sets))
    if args.limit:
        jobs = jobs[:args.limit]
    if args.manifests_only:
        jobs = []
    print(f"[hu] {len(jobs)} volumes, {args.workers} workers", flush=True)
    n = err = 0
    t0 = time.time()
    with Pool(max(1, min(args.workers, len(jobs))), initializer=_init_worker) as pool, \
            open(OUT / "hu_stats.jsonl", "a") as fh:
        for res in pool.imap_unordered(_hu_one, jobs):
            for r in res:
                fh.write(json.dumps(r) + "\n")
                err += "error" in r
            fh.flush()
            n += 1
            if n % 25 == 0 or n == len(jobs):
                print(f"[hu] {n}/{len(jobs)} volumes, {err} errors, {time.time() - t0:.0f} s", flush=True)
    for ds in args.datasets:
        rows = read_jsonl(OUT / "samples" / f"{ds}.jsonl")
        mod = MODALITY[ds]
        for lib, task in [("clean", "clean")] + [(lib, t) for lib in ("cube", "ext") for t in TASKS[lib][mod]]:
            out_rows = []
            for r in rows:
                p = hu_path(ds, lib, task, r["volume"])
                if p.exists():
                    out_rows.append({**{k: v for k, v in r.items() if k not in ("row", "volume_choices")},
                                     "volume": str(p)})
            name = f"{MANIFESTS[ds]}_d200_clean_hu" if lib == "clean" else f"{MANIFESTS[ds]}_d200_{lib}_{task}_hu"
            write_jsonl(META / f"{name}.jsonl", out_rows)
            print(f"[hu] {name}: {len(out_rows)} rows")
    return 1 if err else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("sample"); p.add_argument("--force", action="store_true")
    p.add_argument("--x150", action="store_true", help="mrrate: MedARC's 150 held-out val studies instead of 200 random rows")
    p.add_argument("--all", action="store_true", help="every usable row instead of 200 random ones (DTV2 / NeuroQA full sets)")
    p.add_argument("--datasets", nargs="+", default=list(MANIFESTS), choices=list(MANIFESTS))
    p = sp.add_parser("segment"); p.add_argument("--workers", type=int, default=24)
    sp.add_parser("atlas")
    p = sp.add_parser("records"); p.add_argument("--workers", type=int, default=16)
    p.add_argument("--datasets", nargs="+", default=["ctrate", "amosmm"], choices=["ctrate", "amosmm", "dtv2"])
    p = sp.add_parser("degrade"); p.add_argument("--workers", type=int, default=32)
    p.add_argument("--only", nargs="*", default=None, help="ds, ds:lib or ds:lib:task")
    p.add_argument("--limit", type=int, default=0, help="first N volumes (smoke test)")
    p.add_argument("--tag", default="", help="stats_<tag>.jsonl (concurrent runs)")
    p = sp.add_parser("manifests")
    p.add_argument("--datasets", nargs="+", default=list(MANIFESTS), choices=list(MANIFESTS))
    p = sp.add_parser("preview")
    p.add_argument("--datasets", nargs="+", default=list(MANIFESTS), choices=list(MANIFESTS))
    p = sp.add_parser("hu_nvfm"); p.add_argument("--workers", type=int, default=24)
    p = sp.add_parser("hu"); p.add_argument("--workers", type=int, default=16)
    p.add_argument("--datasets", nargs="+", default=["ctrate", "amosmm"], choices=["ctrate", "amosmm", "dtv2"])
    p.add_argument("--manifests-only", action="store_true", help="rewrite the _hu manifests from the files on disk")
    p.add_argument("--limit", type=int, default=0, help="first N volumes (smoke test)")
    a = ap.parse_args()
    return {"sample": cmd_sample, "atlas": cmd_atlas, "segment": cmd_segment, "records": cmd_records, "degrade": cmd_degrade,
            "manifests": cmd_manifests, "preview": cmd_preview, "hu": cmd_hu, "hu_nvfm": cmd_hu_nvfm}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
