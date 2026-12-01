"""AbdomenAtlas 3.0 report generation as train.py manifests: the RadGPT structured reports of the AbdomenAtlas 3.0 CTs
that DTV2 trains on (user ~03:0x KST 11/09: "HoloCT 4B·RadSight 4B 조사 결과 데이터도 align과 sft에 포함시켜줘"; both
models train report generation on these reports, RadSight with DTV's patient-level partition).

    python3 scripts/data/build_aa3_report_manifest.py                    # env `woo`, CPU only

Source datasets/AbdomenAtlas3.0Mini/AbdomenAtlas3.0MiniWithMeta.csv (9,262 CTs; 'structured report'). The CT sets are
those of finetune/vlm/data_meta/dtv2_train.jsonl (train) and dtv2_val.jsonl (val, the 100 held-out CTs), which
scripts/data/build_dtv2_train_manifest.py made from DTV2's training pool without the DTV2 test CTs: so no DTV2 test or val
CT is in aa3_report_train. Each record: the CT's volume path from those manifests, the AA3 instruction (PROMPT) with
Merlin-style patient / contrast lines (user_nometa without them for the metadata dropout) and the structured report with
its "(image N)" slice references removed (slice indices of the source series, not visible on our resampled canvas).
Output finetune/vlm/data_meta/aa3_report_{train,val}.jsonl (tmp + rename).

PROMPT is the AA3 template's own instruction (review 11/09 ~05:3x KST): the first build used Merlin's "Write the
radiology report for this abdominal CT." -- byte-identical to every merlin_report row without metadata -- for a
different target (the RadGPT organ / lesion template, not Merlin's narrative report), so one prompt had two answer
formats (AA3 = 34.8 % of the samples with it). HoloCT also gives the AA3 reports their own prompts.
"""
import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
META = REPO / "datasets/AbdomenAtlas3.0Mini/AbdomenAtlas3.0MiniWithMeta.csv"
D = REPO / "finetune/vlm/data_meta"
PROMPT = ("Write the structured report for this abdominal CT: each organ's size, volume in cc and mean HU value, each "
          "lesion's location, size, volume and enhancement, then the impression.")
_IMAGE_REF = re.compile(r"\s*\(image \d+\)")


def volumes(manifest: Path) -> dict:
    out = {}
    for line in open(manifest):
        r = json.loads(line)
        out.setdefault(r["image_id"], r["volume"])
    return out


def patient_line(row: dict) -> str:
    age, sex = (row.get("age") or "").strip(), (row.get("sex") or "").strip().upper()
    who = {"F": "female", "M": "male"}.get(sex, "")
    try:
        age = f"{int(float(age))}-year-old"
    except ValueError:
        age = ""
    return " ".join(x for x in (age, who) if x)


def main() -> None:
    csv.field_size_limit(10 ** 9)
    meta = {r["BDMAP ID"]: r for r in csv.DictReader(open(META))}
    stats = {}
    for split in ("train", "val"):
        vols = volumes(D / f"dtv2_{split}.jsonl")
        rows, skipped = [], 0
        for cid in sorted(vols):
            m = meta.get(cid)
            rep = _IMAGE_REF.sub("", (m or {}).get("structured report") or "").strip()
            if not rep:
                skipped += 1
                continue
            lines = [PROMPT]
            who = patient_line(m)
            if who:
                lines.append(f"Patient: {who}.")
            phase = (m.get("contrast") or "").strip()
            if phase and phase.lower() not in ("nan", "unknown"):
                lines.append(f"Acquisition: {phase}.")
            rows.append({"volume": vols[cid], "source": "aa3", "task": "report", "image_id": cid,
                         "conversations": [{"role": "user", "content": "<image>\n" + "\n".join(lines)},
                                           {"role": "assistant", "content": rep}],
                         "user_nometa": "<image>\n" + PROMPT})
        out = D / f"aa3_report_{split}.jsonl"
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        tmp.replace(out)
        stats[split] = {"records": len(rows), "cts_in_dtv2": len(vols), "without_report": skipped}
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
