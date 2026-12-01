"""Scan and patient metadata lines for the report-generation manifests.

WHY. Four report benchmarks currently reach the model as one fixed sentence ("Write the radiology
report for this abdominal CT."), so every volume in a corpus carries an identical prompt. Merlin's
5,125 test volumes then produce 22 distinct reports, because nothing but the image distinguishes
them and the image reaches the LLM as a ~0.1% perturbation (the Q-Former's output is 99.92% a
shared DC vector). MR-RATE is the one report set that already gets per-study text — the sequence
name and `Clinical information:` — and it is also the one where the connectors are hard to tell
apart. That is the reason to add metadata AND the reason to be careful with it.

WHAT GOES IN. Only facts a radiologist has in front of them BEFORE reading the study:
demographics, acquisition protocol, and the referring indication. Everything derived from the
report being generated, and everything from the future, is excluded — see LEAKAGE below.

WHAT IS DELIBERATELY LEFT OUT
  - INSPECT labels_*.tsv: `pe_positive_nlp` and `pe_acute` are NLP-extracted FROM the impression
    this task generates, and the mortality/readmission columns are outcomes that do not exist at
    scan time.
  - CT-RATE multi_abnormality_labels and Merlin's disease CSVs: also report-derived, and CT-RATE's
    are the target of the clinical-F1 metric we score with.
  - CT-RATE `Technique_EN` and MR-RATE `technique`: these are verbatim SECTIONS of the document
    being generated. A radiologist does know the protocol beforehand, so this is not clinical
    leakage — but it is n-gram leakage straight into BLEU, and BLEU is a metric of record here.
    Available behind include_technique=True, off by default, so the choice is explicit.
  - Merlin `Race`: not standard pre-read context for an abdominal CT report, and conditioning
    generation on it invites the model to encode demographic priors as findings.

FORMATTING RULES
  - A missing field is omitted, never rendered as "unknown". A literal unknown teaches nothing and
    costs tokens on every example.
  - Continuous values are rounded to what a report would state (Merlin ships age as 26.173 years;
    21,186 distinct values across 25,414 studies is a near-unique fingerprint, and rounding to
    whole years removes it while keeping the clinically meaningful part).
  - The same builder runs for train and eval manifests, so the prompt a checkpoint was trained on
    is the prompt it is scored on. Diverging the two is the failure this module is easiest to
    cause and hardest to notice.
  - Deterministic: no RNG, no dict iteration order dependence. Rebuilding a manifest must not
    change the prompts.
"""
from __future__ import annotations

import csv
import re
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
CTRATE = REPO / "datasets/CT-RATE"
MERLIN = REPO / "datasets/Merlin"
INSPECT = REPO / "datasets/INSPECT/full"
MRRATE = Path("/home/jovyan/data-1/woohyeon/MR-RATE")

# CT-RATE and MR-RATE both write "Not given." into the indication field for about half the studies.
_EMPTY = {"", "-", "nan", "none", "not given", "not given.", "not specified", "n/a", "na", "null"}

# --------------------------------------------------------------------------- toggles
# Each line of a metadata block belongs to exactly one group, so an ablation switches groups rather
# than editing prompts. `sequence` is here even though it is part of the QUESTION rather than the
# block: MR-RATE's question has always named the pulse sequence ("this flair raw axi brain MRI"),
# which is metadata by any other name, and an ablation that leaves it in is not measuring what it
# claims to. `technique` stays out of DEFAULT_GROUPS because it is a verbatim section of the
# document being generated — clinically fair game, but n-gram leakage straight into BLEU.
GROUPS = ("patient", "acquisition", "clinical", "study", "sequence", "technique")
DEFAULT_GROUPS = frozenset({"patient", "acquisition", "clinical", "study", "sequence"})
NO_GROUPS: frozenset[str] = frozenset()


def parse_groups(spec: str | None) -> frozenset[str]:
    """'all' / 'none' / 'patient,acquisition' -> the set of enabled groups.

    'all' includes `technique`; there is no group that silently opts out of 'all', because a spec
    whose name promises everything and quietly withholds one thing is how an ablation ends up
    measuring something other than what its label says.
    """
    if spec is None:
        return DEFAULT_GROUPS
    t = spec.strip().lower()
    if t in ("", "default"):
        return DEFAULT_GROUPS
    if t == "all":
        return frozenset(GROUPS)
    if t in ("none", "off"):
        return NO_GROUPS
    want = {x.strip() for x in t.replace(" ", ",").split(",") if x.strip()}
    bad = want - set(GROUPS)
    if bad:
        raise ValueError(f"unknown metadata group(s): {sorted(bad)}; choose from {list(GROUPS)}")
    return frozenset(want)


def _s(v) -> str:
    v = "" if v is None else str(v).strip()
    return "" if v.lower() in _EMPTY else v


def _num(v):
    try:
        f = float(str(v).strip().strip("[]"))
    except (TypeError, ValueError):
        return None
    return None if f != f else f          # NaN


def _age(raw) -> str:
    """'036Y' (DICOM AS) or '26.173' (Merlin, years) -> '36-year-old'."""
    t = _s(raw)
    if not t:
        return ""
    m = re.fullmatch(r"0*(\d{1,3})\s*Y", t, re.I)
    n = int(m.group(1)) if m else None
    if n is None:
        f = _num(t)
        n = int(round(f)) if f is not None else None
    # 0 and >120 are placeholders in every one of these corpora, not centenarians.
    return f"{n}-year-old" if n and 0 < n <= 120 else ""


def _sex(raw) -> str:
    t = _s(raw).upper()[:1]
    return {"M": "male", "F": "female"}.get(t, "")


def _patient(age_raw, sex_raw) -> str:
    a, s = _age(age_raw), _sex(sex_raw)
    if a and s:
        return f"Patient: {a} {s}."
    if a:
        return f"Patient: {a}."
    if s:
        return f"Patient: {s}."
    return ""


def _fmt(f: float, digits: int) -> str:
    """Trim trailing zeros only AFTER a decimal point.

    A bare .rstrip("0") turns a ReconstructionDiameter of 350.0 mm into "35" — the bug this
    function exists to not have.
    """
    t = f"{f:.{digits}f}"
    return t.rstrip("0").rstrip(".") if "." in t else t


def _mm(v, digits=1) -> str:
    f = _num(v)
    return "" if f is None or f <= 0 else _fmt(f, digits)


def _kernel(v) -> str:
    """ConvolutionKernel arrives as "['Br40f', '3']" or "YA"; keep the kernel name only."""
    t = _s(v)
    if not t:
        return ""
    parts = re.findall(r"[A-Za-z][A-Za-z0-9.]*", t)
    return parts[0] if parts else ""


def _join(parts: list[str]) -> str:
    """One metadata block: non-empty lines, newline-separated, no trailing newline."""
    return "\n".join(p for p in parts if p)


def _clinical(raw) -> str:
    t = _s(raw)
    return f"Clinical information: {t}" if t else ""


# --------------------------------------------------------------------------- CT-RATE
@lru_cache(maxsize=1)
def _ctrate_meta() -> dict[str, dict]:
    """VolumeName -> DICOM metadata row, over both train and validation CSVs."""
    out: dict[str, dict] = {}
    for name in ("train_metadata.csv", "validation_metadata.csv"):
        p = CTRATE / "metadata" / name
        if not p.is_file():
            print(f"  [meta] CT-RATE {name} missing", file=sys.stderr)
            continue
        with open(p, newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row.get("VolumeName") or "").strip()
                if key:
                    out[key] = row
    return out


def ctrate(volume_name: str, report_row: dict | None = None,
           groups: frozenset[str] = DEFAULT_GROUPS) -> str:
    """Chest CT. `report_row` is the radiology_text_reports row (indication lives there)."""
    if not groups:
        return ""
    m = _ctrate_meta().get((volume_name or "").strip(), {})
    lines = [_patient(m.get("PatientAge"), m.get("PatientSex"))] if "patient" in groups else []

    acq = []
    z, fov = _mm(m.get("ZSpacing"), 2), _mm(m.get("ReconstructionDiameter"), 0)
    n_sl = _num(m.get("NumberofSlices"))
    if z:
        acq.append(f"{z} mm slices")
    if n_sl:
        acq.append(f"{int(n_sl)} slices")
    if fov:
        acq.append(f"{fov} mm field of view")
    k = _kernel(m.get("ConvolutionKernel"))
    if k:
        acq.append(f"{k} kernel")
    model = _s(m.get("ManufacturerModelName")) or _s(m.get("Manufacturer"))
    if model:
        acq.append(model)
    if acq and "acquisition" in groups:
        lines.append("Acquisition: " + ", ".join(acq) + ".")

    if "technique" in groups and report_row:
        t = _s(report_row.get("Technique_EN"))
        if t:
            lines.append(f"Technique: {t}")
    if "clinical" in groups and report_row:
        lines.append(_clinical(report_row.get("ClinicalInformation_EN")))
    return _join(lines)


# --------------------------------------------------------------------------- Merlin
@lru_cache(maxsize=1)
def _merlin_meta() -> dict[str, dict]:
    p = MERLIN / "metadata.csv"
    if not p.is_file():
        print("  [meta] Merlin metadata.csv missing", file=sys.stderr)
        return {}
    with open(p, newline="") as fh:
        return {(r.get("study id") or "").strip(): r
                for r in csv.DictReader(fh) if (r.get("study id") or "").strip()}


def merlin(study_id: str, groups: frozenset[str] = DEFAULT_GROUPS) -> str:
    """Abdominal CT. contrast/phase are the two that most change what a report can describe."""
    if not groups:
        return ""
    m = _merlin_meta().get((study_id or "").strip(), {})
    if not m:
        return ""
    lines = [_patient(m.get("Age"), m.get("Gender"))] if "patient" in groups else []

    acq = []
    phase = _s(m.get("phase")).replace("_", " ")
    contrast = _s(m.get("contrast")).lower()
    if contrast == "true":
        acq.append(f"contrast-enhanced, {phase} phase" if phase else "contrast-enhanced")
    elif contrast == "false":
        acq.append("non-contrast")
    elif phase:
        acq.append(f"{phase} phase")
    st = _mm(m.get("slicethickness"), 2)
    if st:
        acq.append(f"{st} mm slices")
    kvp = _num(m.get("kvp"))
    if kvp:
        acq.append(f"{int(kvp)} kVp")
    model = _s(m.get("manufacturermodelname")) or _s(m.get("manufacturer"))
    if model:
        acq.append(model)
    if acq and "acquisition" in groups:
        lines.append("Acquisition: " + ", ".join(acq) + ".")
    return _join(lines)


_ACRONYMS = {"CT", "CTA", "IV", "PE", "MR", "MRI", "W", "WO", "W/", "AP", "PA", "US", "GE"}


def _manufacturer(raw) -> str:
    """INSPECT writes vendors in caps ("GE MEDICAL SYSTEMS"); a bare .title() gives "Ge"."""
    t = _s(raw)
    if not t or not t.isupper():
        return t
    return " ".join(w if w in _ACRONYMS or len(w) <= 2 else w.title() for w in t.split())


def _study_desc(raw) -> str:
    """"CT PULMONARY EMBOLISM CHEST ONLY" -> "CT pulmonary embolism chest only".

    Lower-casing the whole string would produce "ct angio thorax", which reads as a typo rather
    than a protocol name, so the modality acronyms are kept as written.
    """
    t = _s(raw)
    if not t:
        return ""
    words = [w if w.upper() in _ACRONYMS else w.lower() for w in t.split()]
    return " ".join(words)


# --------------------------------------------------------------------------- INSPECT
@lru_cache(maxsize=1)
def _inspect_meta() -> tuple[dict[str, dict], dict[str, dict]]:
    """(impression_id -> study row, image_id -> series row). Nothing from labels_*.tsv."""
    study, series = {}, {}
    p = INSPECT / "study_metadata_20250611.tsv"
    if p.is_file():
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                k = (r.get("impression_id") or "").strip()
                if k:
                    study[k] = r
    p = INSPECT / "series_metadata_20250611.tsv"
    if p.is_file():
        by_image: dict[str, list[dict]] = {}
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                k = (r.get("image_id") or "").strip()
                if k:
                    by_image.setdefault(k, []).append(r)
        z_by_image = _inspect_zdepths(sorted(by_image))
        for k, rs in by_image.items():
            series[k] = _pick_inspect_series(rs, z_by_image.get(k))
    if not study and not series:
        print("  [meta] INSPECT metadata tsv missing", file=sys.stderr)
    return study, series


def _pick_inspect_series(rows: list[dict], z: int | None) -> dict:
    """Choose the row describing the volume we actually converted.

    One image_id carries a row per SERIES, not per instance: PE4524142 has seven, from a 1-slice
    scout to a 364-slice thin recon, and 78% of image_ids disagree on num_slices across their rows.
    Taking the first row hands the scout's geometry to the prompt. Taking the largest is wrong too
    — checked against the source NIfTI, the volume on disk was the largest series in only 2 of 12
    cases. The z-depth of the NIfTI identifies it exactly (90.7% of a 300-study sample match a
    single row); ties go to the thinnest slice, which is the diagnostic reconstruction.
    """
    def thick(r):
        t = _num(r.get("SliceThickness"))
        return t if t and t > 0 else 1e9

    if z is not None:
        hits = [r for r in rows if (_num(r.get("num_slices")) or 0) == z]
        if hits:
            return min(hits, key=thick)
    # No NIfTI to check (already pruned, or a header we could not read): the largest series is the
    # best guess left, and it is right far more often than the first row.
    return max(rows, key=lambda r: _num(r.get("num_slices")) or 0)


def _inspect_zdepths(image_ids: list[str]) -> dict[str, int]:
    """image_id -> z of datasets/INSPECT/CTPA/<id>.nii.gz, cached to JSON.

    Reading 23k gzip headers takes ~7 minutes, which is fine once and intolerable on every manifest
    rebuild — and the source NIfTI may be pruned again later, at which point the cache is the only
    remaining record of which series each npy came from.
    """
    import json as _json

    cache = REPO / "datasets/INSPECT/series_zdepth.json"
    got: dict[str, int] = {}
    if cache.is_file():
        try:
            got = {k: int(v) for k, v in _json.loads(cache.read_text()).items()}
        except (ValueError, OSError):
            got = {}
    todo = [i for i in image_ids if i not in got]
    if not todo:
        return got
    ctpa = REPO / "datasets/INSPECT/CTPA"
    if not ctpa.is_dir():
        return got
    try:
        import nibabel as nib
    except ImportError:
        return got
    print(f"  [meta] INSPECT: reading z-depth for {len(todo):,} volumes "
          f"(cached to {cache.name})", file=sys.stderr)
    for n, i in enumerate(todo, 1):
        f = ctpa / f"{i}.nii.gz"
        if not f.is_file():
            continue
        try:
            got[i] = int(nib.load(str(f)).shape[2])
        except Exception:                      # truncated gzip, unreadable header
            continue
        if n % 2000 == 0:
            print(f"  [meta]   {n:,}/{len(todo):,}", file=sys.stderr)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(_json.dumps(got))
    except OSError:
        pass
    return got


def inspect(impression_id: str, image_id: str,
            groups: frozenset[str] = DEFAULT_GROUPS) -> str:
    """CTPA. No demographics survive de-identification, so this is protocol only."""
    if not groups:
        return ""
    study_by_imp, series_by_img = _inspect_meta()
    st = study_by_imp.get((impression_id or "").strip(), {})
    se = series_by_img.get((image_id or "").strip(), {})
    lines = []

    desc = _study_desc(st.get("StudyDescription")) if "study" in groups else ""
    if desc:
        lines.append(f"Study: {desc}.")

    acq = []
    th = _mm(se.get("SliceThickness"), 2)
    if th:
        acq.append(f"{th} mm slices")
    n_sl = _num(se.get("num_slices"))
    if n_sl:
        acq.append(f"{int(n_sl)} slices")
    px = _mm(se.get("PixelSpacing_0"), 3)
    if px:
        acq.append(f"{px} mm in-plane spacing")
    kvp = _num(st.get("KVP"))
    if kvp:
        acq.append(f"{int(kvp)} kVp")
    k = _kernel(st.get("ConvolutionKernel"))
    if k:
        acq.append(f"{k} kernel")
    man = _manufacturer(_s(se.get("Manufacturer")) or _s(st.get("Manufacturer")))
    if man:
        acq.append(man)
    if acq and "acquisition" in groups:
        lines.append("Acquisition: " + ", ".join(acq) + ".")
    return _join(lines)


# --------------------------------------------------------------------------- MR-RATE
_MR_COLS = ["study_uid", "series_id", "Patient'sAge", "Patient'sSex", "FieldStrength_T",
            "TE_ms", "TR_ms", "TI_ms", "acquisition_plane", "SliceThickness", "Manufacturer"]


@lru_cache(maxsize=1)
def _mrrate_meta() -> dict[tuple[str, str], dict]:
    """(study_uid, series_id) -> the subset of the 316 DICOM columns worth stating.

    The 28 batch CSVs are 1.2 GB in total; only the columns above are read, which is what keeps
    this to a few seconds instead of minutes.
    """
    out: dict[tuple[str, str], dict] = {}
    d = MRRATE / "metadata"
    if not d.is_dir():
        print("  [meta] MR-RATE metadata/ missing", file=sys.stderr)
        return out
    try:
        import pandas as pd
    except ImportError:
        return out
    for p in sorted(d.glob("*_metadata.csv")):
        try:
            df = pd.read_csv(p, usecols=lambda c: c in _MR_COLS, low_memory=False)
        except ValueError:
            continue
        for r in df.to_dict("records"):
            key = (str(r.get("study_uid", "")).strip(), str(r.get("series_id", "")).strip())
            if key[0] and key[1]:
                out[key] = r
    return out


def mrrate(study_uid: str, series_id: str,
           groups: frozenset[str] = DEFAULT_GROUPS) -> str:
    """Brain MRI. The sequence name and the indication are handled by the caller (they live in the
    question); this adds the patient and the pulse-sequence parameters that decide what a given
    contrast can show."""
    if not groups:
        return ""
    m = _mrrate_meta().get(((study_uid or "").strip(), (series_id or "").strip()), {})
    if not m:
        return ""
    lines = [_patient(m.get("Patient'sAge"), m.get("Patient'sSex"))] if "patient" in groups else []

    acq = []
    b0 = _num(m.get("FieldStrength_T"))
    if b0 and b0 > 0:
        acq.append(f"{b0:g} T")
    plane = _s(m.get("acquisition_plane")).lower()
    if plane:
        acq.append(f"{plane} plane")
    te, tr, ti = _num(m.get("TE_ms")), _num(m.get("TR_ms")), _num(m.get("TI_ms"))
    if te and tr:
        acq.append(f"TE {te:g} ms / TR {tr:g} ms" + (f" / TI {ti:g} ms" if ti else ""))
    th = _mm(m.get("SliceThickness"), 1)
    if th:
        acq.append(f"{th} mm slices")
    man = _s(m.get("Manufacturer"))
    if man:
        acq.append(man)
    if acq and "acquisition" in groups:
        lines.append("Acquisition: " + ", ".join(acq) + ".")
    return _join(lines)
