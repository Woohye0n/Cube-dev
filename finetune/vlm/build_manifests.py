"""Build 3D-VLM training manifests as JSONL of {volume, source, task, conversations}.

Image side is already local for every source. The one that is easy to miss: 3D-RAD's train split
and all of RadGenome reference CT-RATE volumes by their original ``train_<pid>_<series>_<n>.nii.gz``
name, and we hold those as preprocessed npy — a 300-sample check matched 300/300 for both. So only
3D-RAD's *test* images, AMOS-MM and PETWB-REP ship their own volumes.

    python -m finetune.vlm.build_manifests --sources ctrate_report radgenome_region rad3d amos

Splits follow each source's own: CT-RATE valid_* volumes and AMOS-MM imagesVa are never emitted
into a train manifest, so a downstream eval on them stays clean.
"""
from __future__ import annotations

import argparse
import csv

from cube.data.volume_preprocessing import resolve_npy_path
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from finetune.vlm import report_metadata as meta

REPO = Path(__file__).resolve().parent.parent.parent
OUT = REPO / "finetune/vlm/data"
CTRATE = REPO / "datasets/CT-RATE"
RADGENOME = REPO / "datasets/vlm_text/RadGenome-ChestCT/dataset/radgenome_files"
RAD3D = REPO / "datasets_vlm/3D-RAD"
DTV = REPO / "datasets_vlm/DeepTumorVQA2"
ABDOMEN_ATLAS3 = REPO / "datasets/npy256/ct/AbdomenAtlas3"
AMOS = REPO / "datasets_vlm/AMOS-MM"
PETWB = REPO / "datasets_vlm/PETWB-REP"
MRRATE = Path("/home/jovyan/data-1/woohyeon/MR-RATE")
MERLIN = REPO / "datasets/Merlin"
INSPECT = REPO / "datasets/INSPECT/full"
NPY256 = REPO / "datasets/npy256/ct"

csv.field_size_limit(10 ** 8)
_VOL = re.compile(r"^(train|valid)_(\d+)_([a-z]+)_(\d+)$")


# CT-RATE v2. The released v1 volumes (train/, valid/) never had RescaleSlope/RescaleIntercept
# applied — the DICOM->NIfTI conversion left scl_slope=1, scl_inter=0, so their voxel intensities
# are shifted. The corrected volumes ship as train_fixed/ and valid_fixed/ (dataset/README.md,
# data_correction_note.md). The split token inside a file name stays "train"/"valid"; only the
# directory changes.
_SPLIT_DIR = {"train": "train_fixed", "valid": "valid_fixed"}


def ctrate_npy(volume_name: str) -> Path | None:
    """train_10000_a_1.nii.gz -> datasets/CT-RATE/train_fixed/train_10000/train_10000_a/..._1.npy"""
    stem = volume_name.replace(".nii.gz", "").strip()
    m = _VOL.match(stem)
    if not m:
        return None
    split, pid, series, _ = m.groups()
    p = (CTRATE / _SPLIT_DIR[split] / f"{split}_{pid}"
         / f"{split}_{pid}_{series}" / f"{stem}.npy")
    # Fall back to the .npy.zst the compression pass leaves behind. Callers filter on
    # `.exists()`, so without this every CT-RATE row is dropped once the corpus is compressed
    # and the manifest comes out empty -- silently, since an empty manifest is not an error.
    return resolve_npy_path(p)



# --------------------------------------------------------------------------- MC formatting
# Two answer FORMATS, two instruction phrasings each. The evaluator parses the leading letter, so
# both formats score correctly; what the mix buys is the ability to READ the instruction and switch
# — with a single fixed phrasing the model ignores the instruction and answers however it was
# trained, which is how an SFT on bare option text ("No") pushed unparseable answers from 9% to
# 24% on a benchmark whose prompt asks for a letter.
# The bare-text format ("No") is deliberately absent: no scorer we target accepts it.
MC_INSTRUCTIONS = {
    "letter": ["Answer with ONLY the single letter ({opts}).",          # the official wording
               "Respond with just the option letter ({opts}), nothing else."],
    "letter_text": ["Answer with the option letter and its text.",
                    "Give the correct option as its letter followed by the answer text."],
}


def _opts_phrase(letters: list[str]) -> str:
    """'A or B' / 'A, B, or C' — the instruction must match the options actually offered."""
    if len(letters) <= 1:
        return letters[0] if letters else "A"
    if len(letters) == 2:
        return f"{letters[0]} or {letters[1]}"
    return ", ".join(letters[:-1]) + f", or {letters[-1]}"


def mc_block(pairs: list[tuple[str, str]], letter: str, text: str,
             key: str) -> tuple[str, str, str]:
    """-> (rendered option block, instruction line, answer) for one MC example.

    Three axes are varied together: the letter/text separator ('.' or ':'), the answer format
    (letter only vs letter + text), and which of two phrasings states the instruction. The
    separator is chosen ONCE and used for both the options and the answer — a prompt listing
    "A: Yes" whose target answer reads "A. Yes" would teach the model to ignore the punctuation
    the question established.

    Variants come from hashing `key`, not an RNG: rebuilding the manifest must not reshuffle which
    examples teach which format, or a rebuilt corpus is a different corpus.
    """
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
    sep = "." if (h >> 2) % 2 == 0 else ":"
    fmt = "letter" if h % 2 == 0 else "letter_text"
    instr = MC_INSTRUCTIONS[fmt][(h >> 1) % 2].format(
        opts=_opts_phrase([k for k, _ in pairs]))
    block = "\n".join(f"{k}{sep} {v}" for k, v in pairs)
    ans = letter if fmt == "letter" else f"{letter}{sep} {text}"
    return block, instr, ans


META_GROUPS = meta.DEFAULT_GROUPS


def set_meta_groups(spec: str | None) -> frozenset[str]:
    """Choose which metadata groups the report sources emit. Returns the resolved set."""
    global META_GROUPS
    META_GROUPS = meta.parse_groups(spec)
    return META_GROUPS


def with_meta(question: str, block: str) -> str:
    """Append a metadata block under the task instruction.

    One newline-separated block, always in the same place, so the model sees a stable layout:

        Write the radiology report for this abdominal CT.
        Patient: 71-year-old female.
        Acquisition: contrast-enhanced, portal venous phase, 1.25 mm slices, 120 kVp.

    Empty blocks vanish rather than becoming "Patient: unknown." — see report_metadata for why.
    """
    block = (block or "").strip()
    return f"{question.strip()}\n{block}" if block else question.strip()


def rec(volume: Path, source: str, task: str, user: str, assistant: str, split: str,
        user_nometa: str | None = None) -> dict:
    """One training example. `<image>` marks where the volume's tokens go; the collator turns it
    into the model's <start_of_image>, which the 3D processor then expands to N image tokens.

    `user_nometa` is the same question with every metadata group removed. It is stored ALONGSIDE
    the full question rather than replacing it so that a consumer which ignores the field still
    trains on what the directory's _meta_spec.json advertises — the failure mode to avoid is a
    loader that silently drops metadata and reports a metadata run. VLMVolumeDataset(meta_dropout=p)
    swaps in this string for a fraction p of samples.
    """
    out = {"volume": str(volume), "source": source, "task": task, "split": split,
           "conversations": [{"role": "user", "content": f"<image>\n{user.strip()}"},
                             {"role": "assistant", "content": assistant.strip()}]}
    if user_nometa is not None and user_nometa.strip() != user.strip():
        out["user_nometa"] = f"<image>\n{user_nometa.strip()}"
    return out


# --------------------------------------------------------------------------- sources
def ctrate_report(limit: int | None = None):
    """Full findings/impression report generation over CT-RATE."""
    files = [("train_reports.csv", "train"), ("validation_reports.csv", "val")]
    for fname, split in files:
        p = CTRATE / "radiology_text_reports" / fname
        if not p.is_file():
            print(f"  [skip] {p.name} missing", file=sys.stderr)
            continue
        n = 0
        for row in csv.DictReader(open(p)):
            findings = (row.get("Findings_EN") or "").strip()
            if not findings:
                continue
            npy = ctrate_npy(row["VolumeName"])
            if npy is None or not npy.exists():
                continue
            impression = (row.get("Impressions_EN") or "").strip()
            answer = findings + (f"\n\nImpression: {impression}" if impression else "")
            base = "Write the radiology report for this chest CT."
            q = with_meta(base, meta.ctrate(row["VolumeName"], row, META_GROUPS))
            yield rec(npy, "ct-rate", "report", q, answer, split, user_nometa=base)
            n += 1
            if limit and n >= limit:
                break



#: The 18 CT-RATE abnormality columns, in the release's own order. Also the inventory NV-Reason-CT
#: appends to its reports, so a model trained on the list below can be scored by the same direct
#: set parse the paper reports at 0.6010 macro-F1 — no RadBERT extractor in the loop.
CTRATE_LABELS = ("Medical material", "Arterial wall calcification", "Cardiomegaly",
                 "Pericardial effusion", "Coronary artery wall calcification", "Hiatal hernia",
                 "Lymphadenopathy", "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
                 "Pulmonary fibrotic sequela", "Pleural effusion", "Mosaic attenuation pattern",
                 "Peribronchial thickening", "Consolidation", "Bronchiectasis",
                 "Interlobular septal thickening")

#: What an empty set looks like. A block that is merely empty is ambiguous with a truncated
#: generation, so the negative case gets an explicit token -- the same choice the paper makes.
NO_FINDING = "No chest finding"

ANSWER_OPEN, ANSWER_CLOSE = "<answer>", "</answer>"


def _ctrate_label_sets() -> dict[str, list[str]]:
    """VolumeName -> the positive abnormality names, from the release's report-derived labels."""
    out: dict[str, list[str]] = {}
    for fname in ("train_predicted_labels.csv", "valid_predicted_labels.csv"):
        p = CTRATE / "multi_abnormality_labels" / fname
        if not p.is_file():
            print(f"  [skip] {p.name} missing", file=sys.stderr)
            continue
        for row in csv.DictReader(open(p)):
            out[row["VolumeName"]] = [c for c in CTRATE_LABELS if str(row.get(c, "0")).strip() == "1"]
    return out


def ctrate_report_list(limit: int | None = None):
    """CT-RATE reports whose target ENDS IN AN EXPLICIT FINDING LIST.

    Identical to ``ctrate_report`` except the assistant turn gains a trailing

        <answer> Lung nodule, Pleural effusion </answer>

    This exists for two reasons, and both are about the abnormality metric rather than prose:

    1. Our report-path macro-F1 is 0.219 against a 0.496 supervised classifier on the same encoder,
       and the gap is recall, not precision -- the model emits 1.71 findings where the reference has
       3.47. It is never asked to enumerate, so it does not. This makes enumeration a target.
    2. GRPO's set-correctness reward is ZERO unless the completion carries exactly one well-formed
       answer block (paper S3.8). Without this format there is no reward variance inside a sampled
       group, every advantage is 0, and the policy gradient vanishes. So this is the prerequisite
       for trying GRPO at all, not merely a nice-to-have.

    Written to its own files (``ctrate_report_list_{train,val}.jsonl``) so every number measured on
    ``ctrate_report_*`` stays reproducible; the launcher selects between them.
    """
    labels = _ctrate_label_sets()
    if not labels:
        print("  [skip] ctrate_report_list: no label CSVs", file=sys.stderr)
        return
    missing = 0
    for fname, split in (("train_reports.csv", "train"), ("validation_reports.csv", "val")):
        p = CTRATE / "radiology_text_reports" / fname
        if not p.is_file():
            print(f"  [skip] {p.name} missing", file=sys.stderr)
            continue
        n = 0
        for row in csv.DictReader(open(p)):
            findings = (row.get("Findings_EN") or "").strip()
            if not findings:
                continue
            vol_name = row["VolumeName"]
            npy = ctrate_npy(vol_name)
            if npy is None or not npy.exists():
                continue
            if vol_name not in labels:
                missing += 1
                continue                      # no reference set -> nothing to enumerate
            impression = (row.get("Impressions_EN") or "").strip()
            answer = findings + (f"\n\nImpression: {impression}" if impression else "")
            found = labels[vol_name] or [NO_FINDING]
            answer += f"\n\n{ANSWER_OPEN} " + ", ".join(found) + f" {ANSWER_CLOSE}"
            base = ("Write the radiology report for this chest CT, then list the abnormalities "
                    f"you found between {ANSWER_OPEN} and {ANSWER_CLOSE}.")
            q = with_meta(base, meta.ctrate(vol_name, row, META_GROUPS))
            yield rec(npy, "ct-rate", "report_list", q, answer, split, user_nometa=base)
            n += 1
            if limit and n >= limit:
                break
    if missing:
        print(f"  [ctrate_report_list] {missing} volumes had no label row", file=sys.stderr)



#: Two answer forms for the same question, as separate sources so each carries its own mix weight.
#: Their risk profiles differ by an order of magnitude: "Yes" is 3 characters and this mixture's
#: documented failure is a model that stops early (rad3d, mean target 19 chars, at weight 2.0 pulled
#: generated reports to 0.70x the reference length), while the sentence form is 36.
YESNO_FORMS = {
    "terse": {
        "prompt": "Is there {finding} in this chest CT? Answer yes or no.",
        "pos": "Yes",
        "neg": "No",
    },
    "sent": {
        "prompt": ("Is there {finding} in this chest CT? Answer yes or no, then state the finding "
                   "in one short sentence."),
        "pos": "Yes. {Finding} is present.",
        "neg": "No. {Finding} is not present.",
    },
}


def _yesno_cells(rng_seed: int = 1234):
    """(npy, split, finding, is_positive) for the balanced train/val cells, then the full eval grid.

    Both answer forms consume this one generator with the same seed, so the terse and sentence
    corpora cover IDENTICAL (volume, finding) cells. That makes the pair a controlled comparison of
    answer format rather than of which questions each happened to be asked.
    """
    labels = _ctrate_label_sets()
    if not labels:
        print("  [skip] ctrate_yesno: no label CSVs", file=sys.stderr)
        return
    rng = random.Random(rng_seed)
    for fname, split in (("train_reports.csv", "train"), ("validation_reports.csv", "val")):
        p = CTRATE / "radiology_text_reports" / fname
        if not p.is_file():
            continue
        for row in csv.DictReader(open(p)):
            vol_name = row["VolumeName"]
            npy = ctrate_npy(vol_name)
            if npy is None or not npy.exists() or vol_name not in labels:
                continue
            pos = set(labels[vol_name])
            neg = [c for c in CTRATE_LABELS if c not in pos]
            # Equal counts, so the answer distribution carries no prior. Only 19.2% of
            # (volume x label) cells are positive, so asking all 18 would make 81% of targets "No" --
            # and the report path already fails by UNDER-reporting (recall 0.18 vs precision 0.38),
            # which a 4:1 negative majority would reinforce. An all-negative volume (11% of them)
            # contributes 3 negatives rather than 18, so it cannot become a quarter of the corpus.
            k = len(pos) if pos else 3
            for finding in list(pos) + rng.sample(neg, min(k, len(neg))):
                yield npy, split, finding, finding in pos
    # Eval grid: every finding asked of every validation volume, unbalanced, in release label order.
    p = CTRATE / "radiology_text_reports" / "validation_reports.csv"
    if p.is_file():
        for row in csv.DictReader(open(p)):
            vol_name = row["VolumeName"]
            npy = ctrate_npy(vol_name)
            if npy is None or not npy.exists() or vol_name not in labels:
                continue
            pos = set(labels[vol_name])
            for finding in CTRATE_LABELS:
                yield npy, "test", finding, finding in pos


def _ctrate_yesno(form: str, limit: int | None = None):
    """Per-abnormality Yes/No VQA over CT-RATE — NV-Reason-CT's Table 3 interface.

    The paper's 0.6140 macro-F1 comes from asking each of the 18 abnormalities separately with a
    uniform template, and its SFT mixture lists "binary and section-specific questions".

    ``form`` selects the answer shape (see YESNO_FORMS): ``terse`` answers yes/no and nothing else,
    ``sent`` adds one short sentence. Both are built so a run can weight them independently and so
    the model meets the bare form the eval parses as well as a form long enough not to teach an
    early EOS.

    Splits: balanced ``train``/``val``, plus ``test`` = all 18 questions per validation volume
    (the paper's exact eval interface, kept out of the mix, which reads only _train/_val).
    """
    spec = YESNO_FORMS[form]
    n = {"train": 0, "val": 0, "test": 0}
    for npy, split, finding, is_pos in _yesno_cells():
        if limit and n[split] >= limit:
            continue
        q = spec["prompt"].format(finding=finding.lower())
        a = (spec["pos"] if is_pos else spec["neg"]).format(Finding=finding)
        r = rec(npy, "ct-rate", f"yesno_{form}", q, a, split, user_nometa=q)
        if split == "test":
            r["finding"] = finding          # so a scorer need not re-parse the prompt
            r["label"] = int(is_pos)
        n[split] += 1
        yield r


def ctrate_yesno_terse(limit: int | None = None):
    """Yes/No only — the form score_yesno.py parses and the paper's interface asks for."""
    yield from _ctrate_yesno("terse", limit)


def ctrate_yesno_sent(limit: int | None = None):
    """Yes/No followed by one short sentence restating the finding."""
    yield from _ctrate_yesno("sent", limit)


def radgenome_region(limit: int | None = None):
    """Anatomy-grounded sentences and abnormality lists — short targets, good for alignment."""
    specs = [("region_report", "Sentence", "Describe the {anat} on this chest CT."),
             ("vqa_abnormality", "Abnormality", "What abnormalities are present in the {anat}?")]
    for split, tag in (("train", "train"), ("validation", "val")):
        for name, col, prompt in specs:
            p = RADGENOME / f"{split}_{name}.csv"
            if not p.is_file():
                continue
            n = 0
            for row in csv.DictReader(open(p)):
                text = (row.get(col) or "").strip()
                anat = (row.get("Anatomy") or "").strip()
                if not text:
                    continue
                npy = ctrate_npy(row.get("Volumename", ""))
                if npy is None or not npy.exists():
                    continue
                q = prompt.format(anat=anat) if anat else "Describe the findings on this chest CT."
                yield rec(npy, "radgenome", name, q, text, tag)
                n += 1
                if limit and n >= limit:
                    break


def rad3d(limit: int | None = None):
    """3D-RAD's six task families. Train rows point at CT-RATE; test ships its own volumes."""
    for split, tag in (("train", "train"), ("test", "test")):
        root = RAD3D / split
        if not root.is_dir():
            continue
        n = 0
        for csv_path in sorted(root.rglob("*.csv")):
            task = csv_path.parent.name
            for row in csv.DictReader(open(csv_path)):
                q, a = (row.get("Question") or "").strip(), (row.get("Answer") or "").strip()
                vol_name = (row.get("VolumeName") or "").strip()
                if not (q and a and vol_name):
                    continue
                if tag == "train":
                    vol = ctrate_npy(vol_name)
                else:
                    # test ships its own NIfTI under the same CT-RATE-style nesting:
                    # Images/test/test_1000/test_1000_a/test_1000_a_1.nii.gz
                    # CSV names volumes .nii.gz but the shipped files are preprocessed .npy
                    stem = vol_name.replace(".nii.gz", "")
                    m = re.match(r"^(test)_(\d+)_([a-z]+)_(\d+)$", stem)
                    vol = (RAD3D / "Images/test" / f"test_{m.group(2)}" /
                           f"test_{m.group(2)}_{m.group(3)}" / f"{stem}.npy") if m else None
                if vol is None or not vol.exists():
                    continue
                pairs, letter_of = [], {}
                for k, c in (("A", "Choice A"), ("B", "Choice B"),
                             ("C", "Choice C"), ("D", "Choice D")):
                    if row.get(c) and row[c] != "-":
                        pairs.append((k, row[c].strip()))
                        letter_of[row[c].strip().lower()] = k
                letter = letter_of.get(a.lower())
                if pairs and letter:
                    block, instr, a = mc_block(pairs, letter, a, f"{vol_name}|{q}")
                    user = f"{q}\n{block}\n{instr}"
                else:
                    user = q + ("\n" + "\n".join(f"{k}. {v}" for k, v in pairs) if pairs else "")
                yield rec(vol, "3d-rad", task, user, a, tag)
                n += 1
                if limit and n >= limit:
                    break


def amos(limit: int | None = None):
    """AMOS-MM: per-region findings plus multiple-choice VQA, on its own NIfTI volumes."""
    for fname, kind in (("report_generation_train_val.json", "report"),
                        ("vqa_train_val.json", "vqa")):
        p = AMOS / fname
        if not p.is_file():
            continue
        blob = json.load(open(p))
        for key, tag in (("training", "train"), ("validation", "val")):
            n = 0
            for item in blob.get(key, []):
                vol = (AMOS / item["image"].lstrip("./")).resolve()
                if not vol.exists():
                    continue
                labels = item.get("labels", {})
                if kind == "report":
                    for region, text in (labels.get("report", {}).get("findings", {}) or {}).items():
                        if not (text or "").strip():
                            continue
                        yield rec(vol, "amos-mm", f"report_{region}",
                                  f"Describe the {region} findings on this CT.", text, tag)
                        n += 1
                else:
                    for qa in labels.get("qa", []) or []:
                        q, ans = (qa.get("question") or "").strip(), (qa.get("answer") or "").strip()
                        if not (q and ans):
                            continue
                        opts = qa.get("options") or {}
                        user = q + ("\n" + "\n".join(f"{k}. {v}" for k, v in opts.items()) if opts else "")
                        if opts:
                            # AMOS stores the answer as the LETTER already ("B"); other sources
                            # store the option text. Accept either.
                            a_raw = str(ans).strip()
                            lt = a_raw.upper() if a_raw.upper() in opts else None
                            if lt is None:
                                inv = {str(v).strip().lower(): k for k, v in opts.items()}
                                lt = inv.get(a_raw.lower())
                            if lt:
                                pairs = [(k, str(v).strip()) for k, v in opts.items()]
                                block, instr, ans = mc_block(pairs, lt, str(opts[lt]).strip(),
                                                             f"{vol}|{q}")
                                user = f"{q}\n{block}\n{instr}"
                        yield rec(vol, "amos-mm", "vqa", user, ans, tag)
                        n += 1
                if limit and n >= limit:
                    break


def petwb(limit: int | None = None):
    """PET/CT whole-body reports. The CT series is used (the encoder has never seen PET SUV)."""
    p = PETWB / "report_en.csv"
    if not p.is_file():
        return
    n = 0
    for row in csv.DictReader(open(p)):
        iid = (row.get("Image ID") or "").strip()
        text = (row.get("Report Diagnosis") or row.get("Image description") or "").strip()
        if not (iid and text):
            continue
        hits = list(PETWB.glob(f"sub-{iid}/*desc-resampled_ct.nii.gz"))
        if not hits:
            continue
        yield rec(hits[0], "petwb-rep", "report",
                  "Describe the findings on this whole-body CT.", text, "train")
        n += 1
        if limit and n >= limit:
            break


def mrrate_report(limit: int | None = None):
    """Brain-MRI reports over MR-RATE — the only MRI source here, and by far the largest.

    Reports are keyed by ``study_uid``, which is also the directory name holding that study's
    volumes (``mri/batchNN/<uid>/img/<uid>_<sequence>.nii.gz``), so the join is exact: a 2,000-path
    sample matched 2,000/2,000. 88,864 of the 88,985 studies in the JEPA manifest have one.

    One report describes the whole study, so every sequence of that study (FLAIR/T1/T2/SWI, axial
    /sag/cor) yields an example against the same text. That is deliberate — it is the same
    supervision a radiologist had — but it means volume count, not example count, bounds the real
    diversity, and val must be split by study_uid rather than by row.
    """
    import itertools

    reports: dict[str, dict] = {}
    for f in sorted((MRRATE / "reports").glob("*_reports.csv")):
        for row in csv.DictReader(open(f)):
            uid = (row.get("study_uid") or "").strip()
            if uid:
                reports[uid] = row
    if not reports:
        print("  [skip] no MR-RATE reports", file=sys.stderr)
        return

    manifest = REPO / "datasets/manifests/mr_rate_train.txt"
    paths = manifest.read_text().split() if manifest.is_file() else []
    rng = random.Random(0)
    n = 0
    for vol in paths:
        vp = Path(vol)
        uid = vp.parent.parent.name
        row = reports.get(uid)
        if row is None:
            continue
        findings = (row.get("findings") or "").strip()
        if not findings:
            continue
        impression = (row.get("impression") or "").strip()
        answer = findings + (f"\n\nImpression: {impression}" if impression else "")
        clinical = (row.get("clinical_information") or "").strip()
        seq = vp.stem.replace(".nii", "").split("_", 1)[-1]      # e.g. flair-raw-axi
        # The sequence name lives in the question rather than the block, but it IS metadata: an
        # ablation that keeps "this flair raw axi brain MRI" while dropping everything else is not
        # measuring the absence of metadata.
        bare = "Write the radiology report for this brain MRI."
        base = (f"Write the radiology report for this {seq.replace('-', ' ')} brain MRI."
                if "sequence" in META_GROUPS else bare)
        q = with_meta(base, meta.mrrate(uid, seq, META_GROUPS))
        if "clinical" in META_GROUPS and clinical \
                and clinical.lower() not in ("not given.", "not given"):
            q += f"\nClinical information: {clinical}"
        # Hold out whole studies, not rows: the sequences of one study share a report.
        # md5, not hash(): str hashing is salted per process, so `hash(uid) % 100` put a study in
        # val on one build and in train on the next — every rebuild silently reshuffled the split
        # and leaked the previous val set into training.
        split = "val" if int(hashlib.md5(uid.encode()).hexdigest()[:8], 16) % 100 < 1 else "train"
        yield rec(vp, "mr-rate", "report", q, answer, split, user_nometa=bare)
        n += 1
        if limit and n >= limit:
            break



#: MR-RATE's 37 report-derived pathology labels, keyed by study_uid in
#: pathology_labels/mrrate_labels.csv. Read from the CSV header rather than hardcoded -- unlike
#: CT-RATE's 18 this list is long and the release could revise it, and a stale copy here would
#: silently score against the wrong inventory.
MRRATE_NO_FINDING = "No brain finding"

#: Labels rarer than this are kept in the target (the report says what it says) but a macro average
#: over all 37 is dominated by them: 18 of the 37 sit under 1% prevalence, against CT-RATE's
#: minimum of 7%. Scorers report both the full macro and a macro over this subset.
MRRATE_MIN_PREVALENCE = 0.01


def mrrate_labels_path() -> Path:
    return MRRATE / "pathology_labels" / "mrrate_labels.csv"


def _mrrate_label_sets() -> tuple[dict[str, list[str]], tuple[str, ...]]:
    """(study_uid -> positive pathology names, the label inventory in CSV column order)."""
    p = mrrate_labels_path()
    if not p.is_file():
        print(f"  [skip] {p} missing", file=sys.stderr)
        return {}, ()
    out: dict[str, list[str]] = {}
    labels: tuple[str, ...] = ()
    for row in csv.DictReader(open(p)):
        if not labels:
            labels = tuple(c for c in row if c != "study_uid")
        uid = (row.get("study_uid") or "").strip()
        if uid:
            out[uid] = [c for c in labels if str(row.get(c, "0")).strip() == "1"]
    return out, labels


def _mrrate_split_of() -> dict[str, str]:
    """study_uid -> official split from splits.csv (train / val / test)."""
    p = MRRATE / "splits.csv"
    if not p.is_file():
        return {}
    return {r["study_uid"]: r["split"] for r in csv.DictReader(open(p))}


def mrrate_report_list(limit: int | None = None):
    """MR-RATE reports with a trailing pathology list, on the OFFICIAL splits.

    The MR counterpart of ``ctrate_report_list``, and it differs from its CT sibling in two ways
    that matter for how a number off it may be read:

    * **Official splits.** ``mrrate_report`` holds out a 1%-of-train md5 slice as "val" and never
      touches the release's own val/test, so there is no fixed MR test set to report on. This source
      reads splits.csv and emits train/val/test, with the val/test volume manifests built by
      scripts/data/build_raw_nifti_manifests.py --mr-rate-splits val,test.
    * **One report, many sequences.** A study's FLAIR/T1/T2/SWI x axi/sag/cor all carry the same
      report, so a volume-level average counts a study once per sequence and lets sequence-rich
      studies dominate. ``study_uid`` is written into every record so a scorer can aggregate per
      study; MR-RATE averages ~7 volumes per study against CT-RATE's ~2 reconstructions.
    """
    labels, inventory = _mrrate_label_sets()
    if not labels:
        print("  [skip] mrrate_report_list: no label CSV", file=sys.stderr)
        return
    split_of = _mrrate_split_of()

    reports: dict[str, dict] = {}
    for f in sorted((MRRATE / "reports").glob("*_reports.csv")):
        for row in csv.DictReader(open(f)):
            uid = (row.get("study_uid") or "").strip()
            if uid:
                reports[uid] = row

    paths: list[str] = []
    for name in ("mr_rate_train.txt", "mr_rate_val.txt", "mr_rate_test.txt"):
        m = REPO / "datasets/manifests" / name
        if m.is_file():
            paths.extend(m.read_text().split())
        else:
            print(f"  [warn] {name} missing — that split will be empty", file=sys.stderr)

    n, no_label, no_report = 0, 0, 0
    for vol in paths:
        vp = Path(vol)
        uid = vp.parent.parent.name
        row = reports.get(uid)
        if row is None:
            no_report += 1
            continue
        findings = (row.get("findings") or "").strip()
        if not findings:
            continue
        if uid not in labels:
            no_label += 1
            continue
        split = split_of.get(uid)
        if split not in ("train", "val", "test"):
            continue
        impression = (row.get("impression") or "").strip()
        answer = findings + (f"\n\nImpression: {impression}" if impression else "")
        found = labels[uid] or [MRRATE_NO_FINDING]
        answer += f"\n\n{ANSWER_OPEN} " + ", ".join(found) + f" {ANSWER_CLOSE}"
        seq = vp.stem.replace(".nii", "").split("_", 1)[-1]
        # Instruction wording is IDENTICAL to ctrate_report_list's by design: the two corpora are
        # mixed in one SFT run, and a model that meets two phrasings for the same task has to learn
        # both before it learns the task. Only the modality noun and the negative token differ.
        bare = ("Write the radiology report for this brain MRI, then list the abnormalities "
                f"you found between {ANSWER_OPEN} and {ANSWER_CLOSE}.")
        base = (f"Write the radiology report for this {seq.replace('-', ' ')} brain MRI, then list "
                f"the abnormalities you found between {ANSWER_OPEN} and {ANSWER_CLOSE}."
                if "sequence" in META_GROUPS else bare)
        q = with_meta(base, meta.mrrate(uid, seq, META_GROUPS))
        clinical = (row.get("clinical_information") or "").strip()
        if "clinical" in META_GROUPS and clinical \
                and clinical.lower() not in ("not given.", "not given"):
            q += f"\nClinical information: {clinical}"
        r = rec(vp, "mr-rate", "report_list", q, answer, split, user_nometa=bare)
        r["study_uid"] = uid                 # lets a scorer aggregate per study, not per sequence
        yield r
        n += 1
        if limit and n >= limit:
            break
    if no_label or no_report:
        print(f"  [mrrate_report_list] skipped: {no_label} without labels, "
              f"{no_report} without a report", file=sys.stderr)


def merlin_report(limit: int | None = None):
    """Abdominal CT reports. The raw NIfTI was pruned after the 256^3 npy conversion, so images
    come from datasets/npy256/ct/Merlin; ``study id`` is the npy stem and joins 25,489/25,489.
    The sheet carries the official train/val/test split, which is reused verbatim."""
    import pandas as pd

    xlsx = MERLIN / "reports_final.xlsx"
    if not xlsx.is_file():
        print("  [skip] Merlin reports_final.xlsx missing", file=sys.stderr)
        return
    n = 0
    for row in pd.read_excel(xlsx).itertuples(index=False):
        sid, findings = str(row[0]).strip(), str(row[1]).strip()
        if not findings or findings == "nan":
            continue
        vol = NPY256 / "Merlin" / f"{sid}.npy"
        if not vol.exists():
            continue
        split = {"train": "train", "val": "val", "validation": "val"}.get(
            str(row[2]).strip().lower(), "test")
        base = "Write the radiology report for this abdominal CT."
        q = with_meta(base, meta.merlin(sid, META_GROUPS))
        yield rec(vol, "merlin", "report", q, findings, split, user_nometa=base)
        n += 1
        if limit and n >= limit:
            break


def inspect_report(limit: int | None = None):
    """CTPA impressions for pulmonary-embolism studies.

    impressions are keyed by ``impression_id``, an integer that is NOT the image name; the link
    runs through study_mapping's ``image_id`` (the PE-prefixed npy stem). Joining on the impression
    key directly silently yields zero rows, which is why the mapping table is loaded first.
    """
    imp_f, map_f, split_f = (INSPECT / f"{n}_20250611.tsv"
                             for n in ("impressions", "study_mapping", "splits"))
    if not (imp_f.is_file() and map_f.is_file()):
        print("  [skip] INSPECT tsv missing", file=sys.stderr)
        return
    tsv = lambda p: csv.DictReader(open(p), delimiter="\t")
    imps = {r["impression_id"]: (r.get("impressions") or "").strip() for r in tsv(imp_f)}
    splits = ({r["impression_id"]: (r.get("split") or "train").strip() for r in tsv(split_f)}
              if split_f.is_file() else {})
    n = 0
    for row in tsv(map_f):
        iid, image_id = row["impression_id"], (row.get("image_id") or "").strip()
        text = imps.get(iid, "")
        if not (text and image_id):
            continue
        vol = NPY256 / "INSPECT" / "CTPA" / f"{image_id}.npy"
        if not vol.exists():
            continue
        split = {"train": "train", "valid": "val", "val": "val"}.get(splits.get(iid, "train"), "test")
        base = "Summarise the impression for this CT pulmonary angiogram."
        q = with_meta(base, meta.inspect(iid, image_id, META_GROUPS))
        yield rec(vol, "inspect", "impression", q, text, split, user_nometa=base)
        n += 1
        if limit and n >= limit:
            break


def _dtv_meta(row) -> str:
    """Scan metadata line prepended to every DeepTumorVQA question.

    Our pipeline resamples every volume to a fixed 256^3 cube, so voxel spacing and array shape —
    the two things any mm^3 answer depends on — are gone from the image by the time the model sees
    it. They ARE available as metadata (the train CSV and the benchmark jsonl both carry `spacing`
    and `shape`, as a DICOM header would at inference), so stating them restores the information
    the resample removed.

    Applied to every question rather than only the ones that obviously need it: the model is what
    decides which facts a question needs, and branching on `question type` would bake the
    benchmark's own taxonomy into our prompts and make train and inference prompts diverge for any
    question whose category we labelled differently.

    Absolute HU is NOT included because it is not recoverable: the [0,1] rescale uses each volume's
    own 0.5/99.5 percentiles, the window is not stored, and the original NIfTI is not on disk.
    """
    sp_raw = (row.get("spacing") or "").strip("[] ")
    shp_raw = (row.get("shape") or "").strip("() ")
    try:
        sp = [float(x) for x in sp_raw.replace(",", " ").split()]
        shp = [int(float(x)) for x in shp_raw.replace(",", " ").split()]
    except ValueError:
        return ""
    if len(sp) != 3 or len(shp) != 3:
        return ""
    vox = sp[0] * sp[1] * sp[2]
    extent = [sp[i] * shp[i] for i in range(3)]
    return ("Scan metadata: voxel spacing {:.3f} x {:.3f} x {:.3f} mm "
            "(voxel volume {:.3f} mm^3); array shape {} x {} x {}; "
            "field of view {:.0f} x {:.0f} x {:.0f} mm.").format(
                sp[0], sp[1], sp[2], vox, shp[0], shp[1], shp[2], *extent)


def dtv(limit: int | None = None):
    """DeepTumorVQA 2.0 training pool — 428K abdominal-CT QA over 8,334 AbdomenAtlas volumes.

    Volumes are the SAME AbdomenAtlas3 npys we already hold (8,334/8,334 present), so this adds
    no download and goes through the training preprocessing.

    The official split is used verbatim, including the 68 volumes it shares with the 991-volume
    benchmark. That is a deliberate choice to match how the leaderboard's fine-tuned entries were
    trained; it does mean our benchmark number is not leak-free and cannot be read as held-out.

    Every question is prefixed with the scan metadata line (see _dtv_meta) — no per-category
    branching.

    The answer keeps the option LETTER and its text ("A. 1293.7"), matching the 3D-RAD format, so
    a letter-parsing MC evaluator and a text-matching one both score it correctly.
    """
    import csv as _csv
    _csv.field_size_limit(10 ** 7)
    qa = DTV / "train/train_qa.csv"
    if not qa.is_file():
        return
    n = 0
    for row in _csv.DictReader(open(qa)):
        vid = (row.get("Image ID") or "").strip()
        if not vid:
            continue
        vol = ABDOMEN_ATLAS3 / vid / "ct.npy"
        if not vol.is_file():
            continue
        q = (row.get("multiple-choice question") or "").strip()
        letter = (row.get("correct option") or "").strip().upper()
        text = (row.get("answer") or "").strip()
        if not (q and letter and text):
            continue
        meta_line = _dtv_meta(row)
        if meta_line:
            q = meta_line + "\n" + q
        # the CSV renders its options inline as "A: 1293.7 B: ..."; keep that text verbatim and
        # let the answer follow the separator the question already uses
        letters = re.findall(r"(?:^|\s)([A-D]):", q) or ["A", "B", "C", "D"]
        pairs = [(x, "") for x in letters]
        _, instr, ans = mc_block(pairs, letter, text, row.get("Question ID") or q)
        ans = ans.replace(f"{letter}. ", f"{letter}: ", 1)
        yield rec(vol, "deeptumorvqa", (row.get("question subtype") or "?").strip(),
                  q + "\n" + instr, ans, "train")
        n += 1
        if limit and n >= limit:
            break


SOURCES = {"ctrate_report": ctrate_report, "ctrate_report_list": ctrate_report_list,
           "mrrate_report_list": mrrate_report_list,
           "ctrate_yesno_terse": ctrate_yesno_terse,
           "ctrate_yesno_sent": ctrate_yesno_sent,
           "radgenome_region": radgenome_region,
           "rad3d": rad3d, "amos": amos, "petwb": petwb,
           "mrrate_report": mrrate_report,
           "merlin_report": merlin_report, "inspect_report": inspect_report,
           "dtv": dtv}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    ap.add_argument("--limit", type=int, default=0, help="per-source cap, for smoke runs")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--meta", default="default",
                    help="metadata groups for the report sources: 'default' "
                         f"({','.join(sorted(meta.DEFAULT_GROUPS))}), 'all' (adds technique), "
                         f"'none', or a comma list from {list(meta.GROUPS)}")
    args = ap.parse_args()
    groups = set_meta_groups(args.meta)
    print(f"[meta] groups = {sorted(groups) or 'none'}", file=sys.stderr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = args.limit or None
    grand = defaultdict(int)

    for name in args.sources:
        counts, vols = defaultdict(int), defaultdict(set)
        handles = {}
        for r in SOURCES[name](limit):
            split = r.pop("split")
            if split not in handles:
                handles[split] = open(out_dir / f"{name}_{split}.jsonl", "w")
            handles[split].write(json.dumps(r, ensure_ascii=False) + "\n")
            counts[split] += 1
            vols[split].add(r["volume"])
            grand[split] += 1
        (out_dir / "_meta_spec.json").write_text(
            json.dumps({"meta": args.meta, "groups": sorted(groups)}, indent=2))
        for h in handles.values():
            h.close()
        summary = "  ".join(f"{s}: {counts[s]:,} ex / {len(vols[s]):,} vol" for s in sorted(counts))
        print(f"{name:<18} {summary or '(none)'}")

    print("\ntotal: " + "  ".join(f"{s} {n:,}" for s, n in sorted(grand.items())))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
