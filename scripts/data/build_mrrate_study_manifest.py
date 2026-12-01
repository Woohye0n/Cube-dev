"""MR-RATE report-list manifests at STUDY level: one record per study with one volume per sequence type, so the
report / <answer> labels (written for the whole study) match what the model is shown (user 2026-11-02: study-level
input, T1 always, T2 / FLAIR / SWI each droppable in training).

    python3 scripts/data/build_mrrate_study_manifest.py            # train / val / test (env `woo`: dataset.py imports torch)

Input  finetune/vlm/data_meta/mrrate_report_list_{split}.jsonl (one row per sequence; every row of a study carries the
       same report + <answer> target).
Output finetune/vlm/data_meta/mrrate_study_report_list_{split}.jsonl (tmp + os.replace), records
       {source "mr-rate", task "report_list", study_uid, volumes [{seq, name, path, acq}] in the order T1w, T2w, FLAIR,
        SWI (those the study has), patient, clinical, conversations [user (every sequence, with the metadata), assistant
        (the study target)], user_nometa}.
Per type the series is picked by plane axial > sagittal > coronal > oblique, then the base series before -2, -3, ...
(axial is the standard reading plane; SWI is axial only). `volume_choices` lists, aligned with `volumes`, every series of
that type in the same preference order (the first = the one in `volumes`): with --series-random the training dataset
draws one of them per type and epoch (augmentation over planes / repeats); evaluation uses `volumes`. The training
dataset (finetune/cube_vl/dataset.py) always loads T1w and drops each of the others with --seq-dropout, rebuilding
the prompt from these fields.
The prompt (dataset.STUDY_INSTRUCTION + the metadata lines) and the image labels are written with dataset.py's
study_prompt / study_image_label, the one definition training rebuilds them with, so the text stored here (what eval
reads) cannot drift from it (review R1, 2026-11-02); after an edit there, rebuild. patient / acq = the per-sequence
rows' one-line "Patient: " / "Acquisition: " entries under the instruction; clinical = the WHOLE text after the first
"\nClinical information: ", which build_manifests appends last (multi-line, may hold its own "Clinical information:"
lines; review C15: the old per-line parse kept only the last such line -> 417 studies cut, 8 of them emptied).
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from finetune.cube_vl.dataset import PLANE_LABEL, SEQ_LABEL, study_image_label, study_prompt  # noqa: E402

DATA = REPO / "finetune/vlm/data_meta"
TYPES = ("t1w", "t2w", "flair", "swi")
PLANE_RANK = {"axi": 0, "sag": 1, "cor": 2, "obl": 3}
NAME_RX = re.compile(r"^[^_]+_(?P<seq>[a-z0-9]+)-raw-(?P<plane>[a-z]+)(?:-(?P<k>\d+))?\.nii")
CLINICAL = "\nClinical information: "          # finetune/vlm/build_manifests.mrrate_report_list: appended last
if not set(TYPES) <= set(SEQ_LABEL) or not set(PLANE_RANK) <= set(PLANE_LABEL):
    raise SystemExit(f"[fatal] sequence types {TYPES} / planes {sorted(PLANE_RANK)} lack a label in "
                     f"finetune/cube_vl/dataset.py (SEQ_LABEL {sorted(SEQ_LABEL)}, PLANE_LABEL {sorted(PLANE_LABEL)})")


def meta_lines(user: str) -> dict:
    """Metadata of a per-sequence prompt: "Patient:" / "Acquisition:" from the block above the clinical information
    (one line each), "Clinical information:" = everything after its first marker (several lines possible)."""
    head, sep, clinical = user.partition(CLINICAL)
    out = {"Clinical information:": clinical.strip()} if sep else {}
    for line in head.splitlines():
        for key in ("Patient:", "Acquisition:"):
            if line.startswith(key) and key not in out:
                out[key] = line[len(key):].strip()
    return out


def build(split: str) -> dict:
    src = DATA / f"mrrate_report_list_{split}.jsonl"
    by_study = defaultdict(list)
    for line in open(src):
        r = json.loads(line)
        by_study[r["study_uid"]].append(r)
    out_path = DATA / f"mrrate_study_report_list_{split}.jsonl"
    tmp = out_path.with_suffix(".jsonl.tmp")
    stats, n_types, unparsed = Counter(), Counter(), 0
    with open(tmp, "w") as fo:
        for study, rows in by_study.items():
            targets = {r["conversations"][1]["content"] for r in rows}
            if len(targets) != 1:
                stats["skipped_target_differs"] += 1
                continue
            best, cands = {}, defaultdict(list)
            for r in rows:
                m = NAME_RX.match(Path(r["volume"]).name)
                if not m or m.group("seq") not in TYPES:
                    unparsed += 1
                    continue
                key = (PLANE_RANK.get(m.group("plane"), 9), int(m.group("k") or 1))
                t = m.group("seq")
                cands[t].append((key, m.group("plane"), r))
                if t not in best or key < best[t][0]:
                    best[t] = (key, m.group("plane"), r)
            if "t1w" not in best:
                stats["skipped_no_t1w"] += 1
                continue
            vols, choices, patient, clinical = [], [], "", ""

            def entry(t, plane, r):
                meta = meta_lines(r["conversations"][0]["content"])
                return meta, {"seq": t, "plane": plane, "name": Path(r["volume"]).name, "path": r["volume"],
                              "acq": meta.get("Acquisition:", "")}

            for t in TYPES:
                if t in best:
                    _, plane, r = best[t]
                    meta, v = entry(t, plane, r)
                    patient = patient or meta.get("Patient:", "")
                    clinical = clinical or meta.get("Clinical information:", "")
                    vols.append(v)
                    choices.append([entry(t, pl, rr)[1] for _, pl, rr in sorted(cands[t], key=lambda c: c[0])])
                    stats[f"choices_{t}"] += len(cands[t])
            n_types[len(vols)] += 1
            for v in vols:
                stats[f"has_{v['seq']}"] += 1
            target = rows[0]["conversations"][1]
            rec = {"source": "mr-rate", "task": "report_list", "study_uid": study, "volume": vols[0]["path"],
                   "volumes": vols, "volume_choices": choices, "patient": patient, "clinical": clinical,
                   "image_labels": [study_image_label(v) for v in vols],
                   "conversations": [{"role": "user", "content": study_prompt(vols, patient, clinical, True)},
                                     {"role": target.get("role", "assistant"), "content": target["content"]}],
                   "user_nometa": study_prompt(vols, patient, clinical, False)}
            fo.write(json.dumps(rec) + "\n")
            stats["studies"] += 1
    os.replace(tmp, out_path)
    stats["unparsed_rows"] = unparsed
    print(f"{split}: {len(by_study):,} studies in, {stats['studies']:,} written -> {out_path.name}; types per study "
          f"{dict(sorted(n_types.items()))}; " + ", ".join(f"{k} {v:,}" for k, v in sorted(stats.items())
                                                           if k not in ("studies",)), flush=True)
    return stats


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        build(split)
