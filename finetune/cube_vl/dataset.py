"""Dataset + collator for Cube-VL (cube/vlm/cube_vl.py).

Volumes load exactly as in pretraining (cube.data.volume_preprocessing.load_and_preprocess_volume -> the
whole stored volume normalised to [0, 1] on a 256^3 loader grid); each sample also carries its loader-grid ->
world (RAS mm) map and the vision layout (octo3d.plan_layout: rounding tiles, thumbnail spacing, kept grid cells),
so the collator knows how many image placeholders to write and the model where the tokens sit.

Geometry by source (the 256^3 .npy corpora dropped their NIfTI headers):
  * NIfTI (MR-RATE, AMOS-MM, PETWB): the header affine through the loader's resize;
  * CT-RATE (train_fixed / valid_fixed .npy[.zst]): affine = diag(-xy, -xy, +z), origin (-IPPx, -IPPy, IPPz) and
    matrix (Columns, Rows, NumberofSlices) from the release metadata CSVs -- identical to the anatomy records on
    3,000 / 3,000 train volumes (max difference 0);
  * INSPECT (npy256/ct/INSPECT): APPROXIMATE (cube/data/inspect_geometry.py): LAS, the z-depth-matched series'
    PixelSpacing on a 512 matrix, z = its SliceThickness x depth clamped to [200, 450] mm;
  * Merlin (npy256/ct/Merlin): the NIfTI header of the re-downloaded release (datasets/geometry/merlin_geom.jsonl,
    scripts/data/prepare_merlin_v2.py; the corpus npy are bit-identical to a fresh conversion of those NIfTI);
  * AbdomenAtlas3 (npy256/ct/AbdomenAtlas3/<case>, DTV2): the majority mask-header affine
    (datasets/geometry/abdomenatlas3_geom.jsonl, scripts/data/prepare_abdomenatlas3_geom.py), the table eval.py reads;
  * anything else -> GeometryUnavailable, the sample is skipped like an unreadable volume (VLMVolumeDataset's walk).
The .npy routes need only the path, so _load_octo resolves them BEFORE the volume load (a geometry-less volume costs no
load, and its skip is free of the retry budget); a source (manifest) whose geometry fails for more than half of its
first 32 load attempts in a worker stops the run (OctoVolumeDataset.GEO_PROBE / GEO_SHARE), and a missing Merlin table
raises GeometryTableMissing at the first Merlin volume -- instead of the source vanishing silently from the sampling
mix.
"""
from __future__ import annotations

import ast
import bisect
import csv
import json
import os
import random
from collections import namedtuple
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from finetune.vlm.dataset import IGNORE_INDEX, IMAGE_PLACEHOLDER, VLMVolumeDataset
from cube.data.geometry_reformat import loader_grid_to_world
from cube.data.volume_preprocessing import load_and_preprocess_volume
from cube.vlm import cube_vl as octo3d

REPO = Path(__file__).resolve().parents[2]
CTRATE_META = Path("/home/jovyan/data-1/woohyeon/CT-RATE/dataset/metadata")
GRID = (256, 256, 256)


class GeometryUnavailable(ValueError):
    pass


class GeometryTableMissing(RuntimeError):
    """A geometry table a whole source depends on is absent: an error, never a per-volume skip."""


@lru_cache(maxsize=1)
def _ctrate_meta() -> dict:
    out = {}
    for name in ("train_metadata.csv", "validation_metadata.csv"):
        for r in csv.DictReader(open(CTRATE_META / name)):
            out[r["VolumeName"].replace(".nii.gz", "")] = r
    return out


def _ctrate_affine(stem: str):
    r = _ctrate_meta().get(stem)
    if r is None:
        raise GeometryUnavailable(f"no CT-RATE metadata for {stem}")
    xy = ast.literal_eval(r["XYSpacing"])
    ipp = ast.literal_eval(r["ImagePositionPatient"])
    a = np.diag([-float(xy[0]), -float(xy[1]), float(r["ZSpacing"]), 1.0])
    a[:3, 3] = [-float(ipp[0]), -float(ipp[1]), float(ipp[2])]
    return a, (int(r["Columns"]), int(r["Rows"]), int(r["NumberofSlices"]))


@lru_cache(maxsize=1)
def _inspect_geometry() -> dict:
    from cube.data.inspect_geometry import META, ZDEPTH, geometry
    rows: dict = {}
    for r in csv.DictReader(open(META / "series_metadata_20250611.tsv"), delimiter="\t"):
        rows.setdefault(r["image_id"], []).append(r)
    z = json.loads(ZDEPTH.read_text())
    return {k: geometry(v, z.get(k)) for k, v in rows.items()}


def _inspect_g2w(image_id: str) -> np.ndarray:
    from cube.data.inspect_geometry import PS_DEFAULT, ZEXT_DEFAULT
    ps, zext, _ = _inspect_geometry().get(image_id, (PS_DEFAULT, ZEXT_DEFAULT, "default"))
    sx = 512 * ps / GRID[1]                      # loader h = NIfTI i (towards Left under LAS), w = j (Anterior)
    sz = zext / GRID[0]                          # loader d = k (Superior)
    m = np.zeros((4, 4))
    m[0, 1], m[1, 2], m[2, 0] = -sx, sx, sz
    m[:3, 3] = [sx * (GRID[1] - 1) / 2, -sx * (GRID[2] - 1) / 2, -sz * (GRID[0] - 1) / 2]
    m[3, 3] = 1.0
    return m


def geometry_table(path) -> dict:
    """A datasets/geometry/*_geom.jsonl table -> {id: (affine_src float64 [4, 4], shape_src)} (Merlin here, eval.py's
    AbdomenAtlas3)."""
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["id"]] = (np.asarray(r["affine_src"], dtype=np.float64), tuple(r["shape_src"]))
    return out


@lru_cache(maxsize=1)
def _merlin_geometry() -> dict:
    p = REPO / "datasets/geometry/merlin_geom.jsonl"
    if not p.is_file():                         # read as {} before: every Merlin volume skipped, MERLIN=1 a no-op (C18)
        raise GeometryTableMissing(f"{p} is missing: the Merlin .npy have no geometry without it (python -m "
                                   f"scripts.prepare_merlin_v2 writes it; MERLIN=0 leaves Merlin out)")
    return geometry_table(p)


@lru_cache(maxsize=1)
def _aa3_geometry() -> dict:
    p = REPO / "datasets/geometry/abdomenatlas3_geom.jsonl"         # the table eval.py's eval_g2w reads for DTV2
    if not p.is_file():
        raise GeometryTableMissing(f"{p} is missing: the AbdomenAtlas3 .npy have no geometry without it "
                                   f"(scripts/data/prepare_abdomenatlas3_geom.py writes it)")
    return geometry_table(p)


NIFTI = (".nii", ".nii.gz", ".nii.zst")


def loader_g2w(path: str, meta: dict | None) -> np.ndarray:
    """meta = load_and_preprocess_volume's, read only for NIfTI (the header); every other route is keyed by the path,
    so _load_octo calls it with meta None before the volume load."""
    p = str(path)
    if p.endswith(NIFTI):
        return loader_grid_to_world(meta["affine"], meta["orig_shape_xyz"], GRID)
    name = Path(p).name.replace(".zst", "").replace(".npy", "")
    if "CT-RATE" in p:
        aff, shape = _ctrate_affine(name)
        return loader_grid_to_world(aff, shape, GRID)
    if "/INSPECT/" in p:
        return _inspect_g2w(name)
    if "/npy256/ct/Merlin/" in p:
        g = _merlin_geometry().get(name)
        if g is None:
            raise GeometryUnavailable(f"no Merlin geometry for {name}")
        return loader_grid_to_world(g[0], g[1], GRID)
    if "/npy256/ct/AbdomenAtlas3/" in p:                                 # DTV2 training (<case>/ct.npy[.zst])
        case = Path(p).parent.name
        g = _aa3_geometry().get(case)
        if g is None:
            raise GeometryUnavailable(f"no AbdomenAtlas3 geometry for {case}")
        return loader_grid_to_world(g[0], g[1], GRID)
    raise GeometryUnavailable(f"no geometry for {p}")


def plan_layout_kw(grid_merge: int = octo3d.MERGE, thumbnail: bool = True, keep_all_cells: bool = False,
                   tile_rule: str = "round", raster: str = "sra") -> dict:
    """octo3d.plan_layout's options (merge / thumbnail / keep_all_cells / tile_rule / raster) from OctoVolumeDataset's
    names (train.py's --grid-merge, not --no-thumbnail, --keep-all-cells, --tile-rule, --raster): the dataset's
    layout_kw, and eval.py's from a checkpoint. tile_rule / raster appear only when not the old defaults."""
    kw = dict(merge=int(grid_merge), thumbnail=bool(thumbnail), keep_all_cells=bool(keep_all_cells))
    if (tile_rule, raster) != ("round", "sra"):
        kw.update(tile_rule=str(tile_rule), raster=str(raster))
    return kw


def load_octo(path: str, max_tiles: int, layout_kw: dict, g2w: np.ndarray | None = None, g2w_of=None):
    """One volume as the model sees it, in training (OctoVolumeDataset) and in eval.py: load_and_preprocess_volume on
    the 256^3 loader grid, its loader-grid -> world map, octo3d.plan_layout(max_tiles, **layout_kw) -> (volume
    [1, D, H, W] bf16, g2w, layout). The map: g2w when the caller resolved it before the load, else g2w_of(path, the
    loader's meta) after it (default loader_g2w; eval.py's adds AbdomenAtlas3)."""
    vol, meta = load_and_preprocess_volume(path, input_size=GRID)
    vol = vol.float().squeeze()
    if vol.ndim != 3:
        raise ValueError(f"expected a 3D volume from {path}, got {tuple(vol.shape)}")
    if g2w is None:
        g2w = (g2w_of or loader_g2w)(path, meta)
    layout = octo3d.plan_layout(vol, g2w, max_tiles=max_tiles, **layout_kw)
    return vol.to(torch.bfloat16).unsqueeze(0), g2w, layout


#: study-level MR-RATE records (scripts/data/build_mrrate_study_manifest.py): the instruction after the images
STUDY_INSTRUCTION = ("Write the radiology report for this brain MRI study, then list the abnormalities you found between "
                     "<answer> and </answer>.")
SEQ_LABEL = {"t1w": "T1-weighted", "t2w": "T2-weighted", "flair": "FLAIR", "swi": "SWI"}
PLANE_LABEL = {"axi": "axial", "sag": "sagittal", "cor": "coronal", "obl": "oblique"}


def study_prompt(vols: list[dict], patient: str, clinical: str, with_meta: bool) -> str:
    """User text of a study record for the volumes shown. The one definition: training (_study_item) and eval.py (a
    study with a dropped sequence) build it here, and scripts/data/build_mrrate_study_manifest.py imports it and stores its
    output in the manifests (conversations[0], user_nometa), which eval.py reads as is -- rebuild the manifests after an
    edit."""
    lines = [STUDY_INSTRUCTION]
    if with_meta:
        if patient:
            lines.append(f"Patient: {patient}")
        for v in vols:
            if v.get("acq"):
                lines.append(f"Acquisition ({SEQ_LABEL[v['seq']]}): {v['acq']}")
        if clinical:
            lines.append(f"Clinical information: {clinical}")
    return "\n".join(lines)


def study_image_label(v: dict) -> str:
    plane = PLANE_LABEL.get(v.get("plane", ""), "")
    return f"{SEQ_LABEL[v['seq']]} ({plane})" if plane else SEQ_LABEL[v["seq"]]


#: tokens before a sample's last image token that are not image tokens, in OctoCollator's chat (the Qwen chat
#: template, measured): a single-volume prompt "<|im_start|>user\n<|vision_start|>" = 4; a study prompt
#: "<|im_start|>user\n" (3) + per image its label "T1-weighted (sagittal):" (<= 9 tokens, every SEQ_LABEL x PLANE_LABEL
#: label) + <|vision_start|> + <|vision_end|> (none after the last) = 2 + 11 n at most (real records: 13 / 24 / 33 / 41)
SINGLE_RESERVE = 4
#: tokens kept free after the last image token for the text there (<|vision_end|>, the user text, the assistant header,
#: the answer = the labels): the collator cuts a sample at max_length, so fitting the images alone left samples without
#: a label (NaN loss) at the very lengths check_token_budget named. That tail, metadata kept, measured on
#: every train / val manifest: p99 Merlin 1229 / 1254 (the longest), MR-RATE studies 917 (p99.9 1196),
#: CT-RATE 885 / 916, the others <= 857; its part before the labels <= 407. A longer answer loses its end in the
#: collator as before. The live layout (max_tiles 4, 32 mm cells, thumbnail) ends a study's images by token 4302 (header
#: survey of all 703,138 study series: 1 tile each), 1842 tokens before --max-length 6144: no study is cut there
TEXT_RESERVE = 1280


def study_reserve(n_images: int) -> int:
    return 2 + 11 * n_images


def manifest_lines(path) -> list[str]:
    """A manifest's record lines exactly as VLMVolumeDataset splits them (str.splitlines, blank lines dropped): row j of
    a source is line j here, the index replay_exposure and the fraction rotation use."""
    return [ln for ln in Path(path).read_text().splitlines() if ln.strip()]


def replay_exposure(manifests, weights, seed: int) -> dict[str, np.ndarray]:
    """How many copies of each row a VLMVolumeDataset(manifests, weights=weights, seed=seed) holds, per manifest
    (realpath -> int32 [rows]): int(w) whole copies, +1 on the rows of its random.Random(seed).sample of the fractional
    part. random.sample picks positions from (len, k) alone, so sampling range(n) replays the run's draw exactly
    (train.py --rotate-fractions: the --init-from run's manifests / weights / seed)."""
    rng = random.Random(seed)
    out: dict[str, np.ndarray] = {}
    for i, m in enumerate(manifests):
        n = len(manifest_lines(m))
        whole, frac = divmod(1.0 if weights is None else float(weights[i]), 1.0)
        c = np.full(n, int(whole), dtype=np.int32)
        if frac > 1e-9:
            c[rng.sample(range(n), int(round(n * frac)))] += 1
        key = os.path.realpath(m)
        out[key] = out[key] + c if key in out else c
    return out


#: one source's rotating fractional part (OctoVolumeDataset._rotate_fractions): its slots are dataset positions
#: [start, start + k); n rows as raw JSON lines (blob + offsets); cycle = row order; prior = bincount of the prior
#: exposure counts (for the start-up lines)
_Rotation = namedtuple("_Rotation", "start k n blob off cycle name prior")


class OctoVolumeDataset(VLMVolumeDataset):
    """VLMVolumeDataset + loader-grid -> world map + vision layout per sample (unreadable or geometry-less volumes
    are skipped by the parent's walk). Records with a `volumes` list (study-level MR-RATE) give several volumes per
    sample: the first (T1w) always, every other one dropped with probability seq_dropout (a hash of position, epoch
    and sequence, like the metadata dropout), the prompt rebuilt for the volumes kept. series_random: each type's
    series drawn uniformly from the record's `volume_choices` (all its planes / repeats) instead of the preferred one.

    A series that fails to load gives way to its type's preferred series, then (series_random) to the type's other
    series; a failed series is remembered (never decoded again in this worker, logged once: the first 20 per worker,
    as the record skips), an optional type without a loadable series is dropped and the record is skipped only when
    no T1w series loads.
    max_length > 0 (train.py's --max-length; 0 = no budget): a study sample whose image block + TEXT_RESERVE tokens of
    text after it would not fit -- the collator's ValueError, which would end the whole DDP run, or its cut at
    max_length taking the answer -- loses volumes from the end, the T1w never, until it fits (budget_drops counts
    them); a T1w that cannot fit alone skips the record. check_token_budget() refuses at startup a fixed-size layout
    that cannot fit.

    rotate (train.py --rotate-fractions): a source whose weight has a fractional part shows another
    part of its rows each epoch (VLMVolumeDataset draws that part once, so every epoch repeated it), along a cycle
    through all its rows with the rows `prior` (replay_exposure of the --init-from run) showed least first and those it
    showed most last; .records holds epoch 0, _rec(pos) the current epoch's record, epoch_records(e) any epoch's.
    """

    #: a source (manifest) whose geometry fails (GeometryUnavailable: a free skip) for more than GEO_SHARE of its first
    #: GEO_PROBE load attempts in a worker stops the run -- a missing / partial geometry table, not a few odd volumes
    #: (0 of every training manifest's volumes fail with the tables present)
    GEO_PROBE, GEO_SHARE = 32, 0.5

    def __init__(self, manifests, *, max_tiles: int = 4, grid_merge: int = octo3d.MERGE, thumbnail: bool = True,
                 keep_all_cells: bool = False, tile_rule: str = "round", raster: str = "sra",
                 seq_dropout: float = 0.0, series_random: bool = False, max_length: int = 0, rotate: bool = False,
                 prior: dict | None = None, **kwargs):
        manifests = list(manifests)
        super().__init__(manifests, **kwargs)
        self.max_tiles = int(max_tiles)
        self.layout_kw = plan_layout_kw(grid_merge, thumbnail, keep_all_cells, tile_rule, raster)
        self.seq_dropout = float(seq_dropout)
        self.series_random = bool(series_random)
        self.max_length = int(max_length)
        # max_tiles 1 + keep_all_cells: one tile with every cell -> the same image token count for every volume
        fixed = self.max_tiles == 1 and self.layout_kw["keep_all_cells"]
        self.fixed_tokens = (octo3d.plan_layout(torch.zeros(4, 4, 4), np.eye(4), 1, **self.layout_kw).num_tokens
                             if fixed else 0)
        # volumes / study samples cut to fit max_length, summed over the DataLoader workers (shared memory, as _epoch)
        self.budget_drops = torch.zeros(2, dtype=torch.long).share_memory_()
        self._bad_series: set[str] = set()                               # study series that failed to load
        self._src_start = [a for a, _ in self.source_ranges]
        self._src_name = [Path(m).name for m in manifests]
        self._src_tries = [0] * len(manifests)                           # load attempts per source (this worker)
        self._src_geo = [0] * len(manifests)                             # their GeometryUnavailable skips
        self._rot: list[_Rotation] = []
        if rotate:
            self._rotate_fractions(manifests, kwargs.get("weights"), int(kwargs.get("seed", 0)), prior or {})

    def _rotate_fractions(self, manifests, weights, seed: int, prior: dict) -> None:
        """A source of weight w with a fractional part: its k = round(n frac(w)) fractional slots (the tail of its
        range) walk a cycle through all n rows, epoch e showing cycle positions [e k, (e + 1) k) mod n. The cycle sorts
        the rows by prior[manifest] (copies the earlier run held: replay_exposure), fewest first, ties shuffled by (seed,
        source): the rows the align showed come after every row it did not, and when all are shown the cycle starts over.
        Rows stay raw JSON lines (one bytes blob + offsets per source: no per-row objects for the workers' copy-on-write)."""
        for i, m in enumerate(manifests):
            whole, frac = divmod(1.0 if weights is None else float(weights[i]), 1.0)
            if frac <= 1e-9:
                continue
            lines = manifest_lines(m)
            n, k = len(lines), int(round(len(lines) * frac))
            start, end = self.source_ranges[i]
            if end - start != int(whole) * n + k:
                raise RuntimeError(f"{m}: {end - start} records, expected {int(whole)} x {n} + {k}")
            seen = prior.get(os.path.realpath(m))
            if seen is None:
                seen = np.zeros(n, dtype=np.int32)
            elif len(seen) != n:
                raise SystemExit(f"[fatal] --rotate-fractions: {m} has {n} rows, the --init-from run's had {len(seen)} "
                                 f"(the manifest changed since, so its exposure counts do not match its rows)")
            shuffle = np.random.default_rng([int(seed), i, 0x5EED]).random(n)
            cycle = np.lexsort((shuffle, seen)).astype(np.int64)          # fewest copies first, then the shuffle
            enc = [ln.encode() for ln in lines]
            del lines
            off = np.zeros(n + 1, dtype=np.int64)
            np.cumsum([len(b) + 1 for b in enc], out=off[1:])
            blob = b"\n".join(enc) + b"\n"
            del enc
            self._rot.append(_Rotation(end - k, k, n, blob, off, cycle, Path(m).name, np.bincount(seen)))
            r = len(self._rot) - 1
            for s in range(k):                                           # epoch 0's rows, for the callers of .records
                self.records[end - k + s] = self._row(r, s, 0)

    @property
    def rotating(self) -> bool:
        return bool(self._rot)

    def _row(self, r: int, slot: int, epoch: int) -> dict:
        t = self._rot[r]
        j = int(t.cycle[(epoch * t.k + slot) % t.n])
        return json.loads(t.blob[t.off[j]:t.off[j + 1] - 1])

    def _rec(self, pos: int) -> dict:
        """The record at dataset position pos in the current epoch (the shared _epoch: the workers see set_epoch)."""
        for r, t in enumerate(self._rot):
            if t.start <= pos < t.start + t.k:
                return self._row(r, pos - t.start, int(self._epoch.item()))
        return self.records[pos]

    def epoch_records(self, epoch: int) -> list[dict]:
        """Every position's record in `epoch` (.records itself without rotation or at epoch 0): the sampler's costs."""
        if not self._rot or epoch == 0:
            return self.records
        out = list(self.records)
        for r, t in enumerate(self._rot):
            for s in range(t.k):
                out[t.start + s] = self._row(r, s, epoch)
        return out

    def rotation_lines(self) -> list[str]:
        """One start-up line per rotating source: its cycle and where the rows the earlier run showed most begin."""
        out = []
        for t in self._rot:
            least = int(np.nonzero(t.prior)[0][0]) if t.prior.any() else 0
            first = int(t.prior[least])                                  # cycle position of the first row shown more
            groups = ", ".join(f"{c:,} rows x{e}" for e, c in enumerate(t.prior) if c)
            tail = (f"the rows it showed more from cycle position {first:,} = epoch {first // t.k}"
                    if first < t.n else "every row equally")
            out.append(f"{t.name}: {t.n:,} rows, {t.k:,} per epoch ({t.k / t.n:.1%}), a cycle of {t.n / t.k:.2f} epochs; "
                       f"earlier run: {groups}; {tail}")
        return out

    def _u01(self, pos: int, extra: int) -> float:
        """Uniform [0, 1) from (position, epoch, extra) with the metadata dropout's hash (extra 0 = that hash)."""
        h = (pos * 0x9E3779B97F4A7C15 + self._salt + int(self._epoch.item()) * 0xD1B54A32D192ED03
             + extra * 0x94D049BB133111EB) & ((1 << 64) - 1)
        h ^= h >> 30
        h = (h * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
        h ^= h >> 27
        return (h % 10_000) / 10_000.0

    def _study_item(self, r: dict, pos: int) -> dict:
        choices = r.get("volume_choices") if self.series_random else None
        vols = r["volumes"]
        if choices:                                                      # any series of each type (plane / repeat)
            vols = [c[min(int(self._u01(pos, 1000 + k) * len(c)), len(c) - 1)] for k, c in enumerate(choices)]
        keep = [0] + [k for k in range(1, len(vols))                    # indices; the T1w always
                      if self.seq_dropout <= 0.0 or self._u01(pos, k) >= self.seq_dropout]
        loaded, cut, budget = [], 0, self.max_length > 0
        for i, k in enumerate(keep):
            if budget and self.fixed_tokens and not self._fits(len(loaded) + 1, (len(loaded) + 1) * self.fixed_tokens):
                cut = len(keep) - i                                      # a fixed layout: known without the load
                break
            got = self._load_type(r, k, vols[k], choices[k] if choices else ())
            if got is None:                                              # an optional type with no loadable series
                continue
            if budget and not self._fits(len(loaded) + 1, sum(x[3].num_tokens for x in loaded) + got[3].num_tokens):
                cut = len(keep) - i                                      # this one and every later one
                break
            loaded.append(got)
        if not loaded:
            raise ValueError(f"study {r.get('study_uid')}: its T1w alone + {TEXT_RESERVE} tokens of text do not fit "
                             f"--max-length {self.max_length}")
        if cut:
            self.budget_drops += torch.tensor([cut, 1])
            n_cut = int(self.budget_drops[1])
            if n_cut & (n_cut - 1) == 0:                                 # 1, 2, 4, 8, ... cut samples: a few lines
                print(f"[octo-data] study {r.get('study_uid')}: {cut} of {len(keep)} volumes dropped to fit --max-length "
                      f"{self.max_length} with {TEXT_RESERVE} tokens of text (so far {n_cut} samples, "
                      f"{int(self.budget_drops[0])} volumes)", flush=True)
        shown = [x[0] for x in loaded]
        with_meta = not (self.meta_dropout > 0.0 and self._u01(pos, 0) < self.meta_dropout)
        conv = [{"role": "user", "content": study_prompt(shown, r.get("patient", ""), r.get("clinical", ""), with_meta)},
                r["conversations"][1]]
        return {"volume": torch.stack([x[1] for x in loaded]), "g2w": [x[2] for x in loaded],
                "layout": [x[3] for x in loaded], "image_labels": [study_image_label(v) for v in shown],
                "conversations": conv, "source": r.get("source", ""), "task": r.get("task", ""), "path": r["volume"]}

    def _fits(self, n_images: int, n_tokens: int) -> bool:
        """n_images study images of n_tokens image tokens in all, then TEXT_RESERVE tokens of text, end by max_length
        (images alone = the collator's own check, which left the answer to its cut)."""
        return study_reserve(n_images) + n_tokens + TEXT_RESERVE <= self.max_length

    def _load_type(self, r: dict, k: int, drawn: dict, choices) -> tuple | None:
        """(series, volume, g2w, layout) of the study's type k: the drawn series, else the type's preferred one, else
        (series_random) its other series in manifest order. None when none loads (k > 0: the type is dropped); for the
        T1w (k = 0) the last error is raised, so __getitem__ skips the record. A failing series joins _bad_series --
        never decoded again in this worker, logged once (C4: a failing drawn T1w blacklisted the PREFERRED path, a
        failing optional series was decoded and logged again on every draw)."""
        seen, err = set(), None
        for v in (drawn, r["volumes"][k], *choices):
            if v["path"] in seen or v["path"] in self._bad_series:
                continue
            seen.add(v["path"])
            try:
                return (v, *self._load_octo(v["path"]))
            except GeometryTableMissing:
                raise
            except Exception as exc:                                     # noqa: BLE001
                self._bad_series.add(v["path"])
                if len(self._bad_series) <= 20:
                    print(f"[octo-data] study {r.get('study_uid')}: {v['seq']} series {v['path']} not loadable "
                          f"({type(exc).__name__}: {exc}), not tried again", flush=True)
                err = exc
        if k == 0:
            raise err if err is not None else ValueError(f"study {r.get('study_uid')}: no T1w series left to load")
        return None

    def _load_octo(self, path: str):
        # the .npy geometry needs only the path: resolved before the (costly) load, so a geometry-less volume costs none
        return load_octo(path, self.max_tiles, self.layout_kw,
                         g2w=None if str(path).endswith(NIFTI) else loader_g2w(path, None))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        n, stride, tried = len(self.records), self._stride, 0
        for k in range(n):
            pos = (idx + k * stride) % n
            r = self._rec(pos)
            if r["volume"] in self._bad:
                continue
            s = bisect.bisect_right(self._src_start, pos) - 1
            self._src_tries[s] += 1
            try:
                if "volumes" in r:
                    return self._study_item(r, pos)
                vol, g2w, layout = self._load_octo(r["volume"])
                if self.max_length > 0 and SINGLE_RESERVE + layout.num_tokens + TEXT_RESERVE > self.max_length:
                    # a ceil layout can outgrow the budget (whole-body CT): skipped and counted, not cut in the
                    # collator (its ValueError would end the run)
                    self.budget_drops += torch.tensor([1, 1])
                    raise ValueError(f"{layout.num_tokens} image tokens + {SINGLE_RESERVE + TEXT_RESERVE} of text > "
                                     f"--max-length {self.max_length}")
                return {"volume": vol, "g2w": g2w, "layout": layout, "conversations": self._conversations(r, pos),
                        "source": r.get("source", ""), "task": r.get("task", ""), "path": r["volume"]}
            except GeometryTableMissing:
                raise                                                    # a whole source without geometry: stop
            except Exception as exc:                                     # noqa: BLE001
                self._bad.add(r["volume"])
                if len(self._bad) <= 20:
                    print(f"[octo-data] skip {r['volume']} ({type(exc).__name__}: {exc})", flush=True)
                if isinstance(exc, GeometryUnavailable):                 # no load spent: free, but counted per source
                    self._geometry_failed(s, exc)
                else:
                    tried += 1
                if tried >= self.max_retries:
                    break
        raise RuntimeError(f"no readable volume after {tried} attempts from idx={idx}")

    def _geometry_failed(self, s: int, exc: Exception) -> None:
        """GEO_PROBE / GEO_SHARE rule for source s (C18: a geometry-less source was exempt from the retry budget, so
        it vanished from the mix -- MERLIN=1 without its table: 0 % of the draws, 282k wasted loads -- while the
        walk handed its draws to the next records)."""
        self._src_geo[s] += 1
        if self._src_tries[s] <= self.GEO_PROBE and self._src_geo[s] > self.GEO_SHARE * self.GEO_PROBE:
            raise RuntimeError(f"[octo-data] {self._src_name[s]}: {self._src_geo[s]} of its first {self._src_tries[s]} "
                               f"load attempts in this worker have no geometry (last: {exc}) -- its geometry table / "
                               f"metadata is missing or incomplete (dataset.loader_g2w)") from exc

    def check_token_budget(self, max_length: int) -> None:
        """Startup check for a fixed-size layout (fixed_tokens: max_tiles 1 + keep_all_cells, e.g. 8000 image tokens
        per volume with --grid-merge 1 --no-thumbnail), every length with TEXT_RESERVE tokens for the text after the
        images: SystemExit when one volume cannot fit max_length (the collator would fail on every sample or cut its
        answer away; at the images' own length every sample kept 0 labels) or when the manifests hold study records
        whose T1w + one more volume cannot fit (every study sample would be cut to its T1w). Silent otherwise: a
        variable layout is budgeted per sample."""
        if max_length <= 0 or not self.fixed_tokens:
            return
        t, text = self.fixed_tokens, TEXT_RESERVE
        study = any("volumes" in r for r in self.records)
        one = max(([SINGLE_RESERVE + t + text] if any("volumes" not in r for r in self.records) else [])
                  + ([study_reserve(1) + t + text] if study else []), default=0)
        if one > max_length:
            raise SystemExit(f"[fatal] --max-length {max_length} cannot hold one volume of this layout and its text: "
                             f"{t} image tokens + the chat before them + {text} for the text after them (the answer) = "
                             f"{one}; below that the collator cuts the answers away or fails (study records: skipped)")
        two = study_reserve(2) + 2 * t + text
        if study and two > max_length and any(len(r["volumes"]) >= 2 for r in self.records if "volumes" in r):
            raise SystemExit(f"[fatal] --max-length {max_length}: a study's T1w + one more volume + {text} tokens of "
                             f"text need {two} ({t} image tokens per volume), so every study sample would show its T1w "
                             f"only; raise --max-length (all 4 volumes: {study_reserve(4) + 4 * t + text}) or use a "
                             f"smaller layout")


class OctoCollator:
    """Batch -> model inputs: Qwen chat text with layout.num_tokens image placeholders, labels on the assistant turn
    only, mm_token_type_ids, a dummy image_grid_thw (switches on the 3D position path) and the vision context. suffix:
    text appended after the rendered chat (eval.py: DTV2's "Answer:" after the generation prompt)."""

    #: per backbone: the image token (layout.num_tokens of them per image) and the text the labels start after
    IMAGE_TOKEN, ANSWER_START = "<|image_pad|>", "<|im_start|>assistant\n"
    #: per backbone: apply_chat_template keywords, and whether the answer is stripped (a template that trims content)
    CHAT_KW: dict = {}
    STRIP_ANSWER = False

    def __init__(self, processor, *, max_length: int = 6144, train: bool = True, suffix: str = ""):
        self.proc = processor
        self.tok = processor.tokenizer
        self.max_length = int(max_length)
        self.train = bool(train)
        self.suffix = suffix
        self.image_id = self.tok.convert_tokens_to_ids(self.IMAGE_TOKEN)
        self.astart = self.tok.encode(self.ANSWER_START, add_special_tokens=False)

    def render(self, conversations, n_image: int, with_answer: bool = True) -> str:
        return self.render_chat(conversations, [n_image], with_answer=with_answer)

    def render_multi(self, conversations, labels: list[str], counts: list[int], with_answer: bool = True) -> str:
        """Several images in one user turn, each after its sequence label ("T1-weighted (axial): <image>"), then the
        user text; each image block gets its layout's number of <|image_pad|>."""
        return self.render_chat(conversations, counts, labels, with_answer)

    def render_chat(self, conversations, counts: list[int], labels: list[str] | None = None,
                    with_answer: bool = True) -> str:
        """The chat text of one sample, for every backbone's collator: the user turn = its images (with labels: each
        after "<label>:") then the user text, the answer (with_answer) or the generation prompt, through the
        processor's chat template; expand() then gives image i its counts[i] image tokens, and the suffix follows."""
        user = conversations[0]["content"].replace(IMAGE_PLACEHOLDER, "").strip()
        images = ([{"type": "image"}] if labels is None
                  else [x for lab in labels for x in ({"type": "text", "text": f"{lab}:"}, {"type": "image"})])
        msgs = [{"role": "user", "content": images + [{"type": "text", "text": user}]}]
        if with_answer:
            ans = conversations[1]["content"] if len(conversations) > 1 else ""
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": ans.strip() if self.STRIP_ANSWER else ans}]})
            text = self.proc.apply_chat_template(msgs, tokenize=False, **self.CHAT_KW)
        else:
            text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.CHAT_KW)
        return self.expand(text, counts, labels is not None) + self.suffix

    def expand(self, text: str, counts: list[int], labelled: bool) -> str:
        """Qwen: the template's one <|image_pad|> per image -> counts[i] of them."""
        parts = text.split(self.IMAGE_TOKEN)
        if len(parts) != len(counts) + 1:
            raise ValueError(f"expected {len(counts)} image placeholders in the rendered chat, got {len(parts) - 1}"
                             if labelled else "expected one image placeholder in the rendered chat")
        return parts[0] + "".join(self.IMAGE_TOKEN * c + p for c, p in zip(counts, parts[1:]))

    def __call__(self, batch: list[dict]) -> dict[str, Any]:
        rows = []
        multi = any(isinstance(b["layout"], (list, tuple)) for b in batch)
        for b in batch:
            lay = b["layout"]
            if isinstance(lay, (list, tuple)):                              # study record: several volumes
                counts = [x.num_tokens for x in lay]
                text = self.render_multi(b["conversations"], b["image_labels"], counts, with_answer=self.train)
            else:
                counts = [lay.num_tokens]
                text = self.render(b["conversations"], lay.num_tokens, with_answer=self.train)
            ids = self.tok(text, add_special_tokens=False).input_ids
            n_img = sum(1 for t in ids if t == self.image_id)
            if n_img != sum(counts):
                raise ValueError(f"{n_img} image tokens written, layout(s) have {sum(counts)}")
            lab = [IGNORE_INDEX] * len(ids)
            if self.train:
                for i in range(len(ids) - len(self.astart), -1, -1):
                    if ids[i:i + len(self.astart)] == self.astart:
                        start = i + len(self.astart)
                        lab[start:] = ids[start:]
                        break
                if len(ids) > self.max_length:                           # only the answer tail is ever cut
                    last_img = max(i for i, t in enumerate(ids) if t == self.image_id)
                    if last_img >= self.max_length:
                        raise ValueError(f"image block ends at {last_img}, beyond max_length {self.max_length}")
                    ids, lab = ids[:self.max_length], lab[:self.max_length]
            rows.append((ids, lab))
        width = max(len(i) for i, _ in rows)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        B = len(batch)
        ids = torch.full((B, width), pad, dtype=torch.long)
        lbl = torch.full((B, width), IGNORE_INDEX, dtype=torch.long)
        att = torch.zeros((B, width), dtype=torch.long)
        left = not self.train                                            # generation pads on the left
        for i, (a, l_) in enumerate(rows):
            sl = slice(width - len(a), width) if left else slice(0, len(a))
            ids[i, sl] = torch.tensor(a)
            lbl[i, sl] = torch.tensor(l_)
            att[i, sl] = 1
        # one image_grid_thw / pixel_values row per IMAGE (the Qwen VL contract; = B without study records):
        # generate(num_return_sequences=G) splits them by the images of each sample
        n_images = sum(len(b["layout"]) if isinstance(b["layout"], (list, tuple)) else 1 for b in batch)
        return {"input_ids": ids, "attention_mask": att, "labels": lbl,
                "mm_token_type_ids": (ids == self.image_id).int(),
                "image_grid_thw": torch.ones(n_images, 3, dtype=torch.long),
                "pixel_values": torch.zeros(n_images, 1),
                **(self._flat_vision(batch) if multi else
                   {"volumes": torch.stack([b["volume"] for b in batch]),
                    "g2w": [b["g2w"] for b in batch], "layouts": [b["layout"] for b in batch]}),
                "meta": [{"path": b["path"], "source": b["source"], "task": b["task"]} for b in batch]}

    @staticmethod
    def _flat_vision(batch: list[dict]) -> dict[str, Any]:
        """Volumes / g2w / layouts of every image of the batch in (sample, image) order = the order of the image
        blocks in input_ids, which the vision forward, the embedding scatter and the rope index all follow."""
        vols, g2w, lays = [], [], []
        for b in batch:
            if isinstance(b["layout"], (list, tuple)):
                vols.append(b["volume"])
                g2w += list(b["g2w"])
                lays += list(b["layout"])
            else:
                vols.append(b["volume"].unsqueeze(0))
                g2w.append(b["g2w"])
                lays.append(b["layout"])
        return {"volumes": torch.cat(vols), "g2w": g2w, "layouts": lays}


class Qwen35OctoCollator(OctoCollator):
    """OctoCollator for Qwen3.5-4B (octo3d.build_qwen35_3d): the same image block, mm_token_type_ids and dummy
    image_grid_thw, a non-thinking chat. Qwen3.5's template thinks by default: it writes an empty
    "<think>\\n\\n</think>\\n\\n" before every final assistant answer and ends the generation prompt with "<think>\\n"
    unless enable_thinking=False. So the labels start after that empty think block (in ANSWER_START: ms-swift's
    non-thinking recipe) and every rendering passes enable_thinking=False (it changes the generation prompt only):
    the prompt is then a token prefix of the training sequence. The template
    trims every message's content, so the answer is stripped here too and the labels are the text it writes."""

    ANSWER_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    CHAT_KW = {"enable_thinking": False}
    STRIP_ANSWER = True
