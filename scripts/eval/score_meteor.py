"""METEOR for the CT-RATE and MR-RATE report tables of the results page (user 02:56 KST 11/10: "ctrate랑 mrrate에 meteor 열도 추가해줘").
RadEval 2.2.1 has no METEOR, so this is coco-caption's, the METEOR of the report-generation literature (R2Gen, CT2Rep): pycocoevalcap 1.2's
Meteor (woo env) = the METEOR 1.5 jar with -l en -norm (its own tokenization and lowercasing; exact, stem, WordNet-synonym and paraphrase
matches; the jar's English parameters). The jar needs a JVM: OpenJDK 17 from conda-forge in /tmp/cube_java, put first on PATH here, one
processor per JVM.

Both texts go in without the <answer> block (as scripts/eval/score_radeval.py), with '|||' removed and whitespace collapsed (a newline would break
the jar's line protocol); an empty prediction stays empty and scores 0. meteor = the jar's corpus score from the statistics of all rows
(compute_score's first value, what R2Gen-style code reports); meteor_row_mean = the mean of the row scores, beside it.
Writes finetune/results_report/meteor/<ds>_<tag>.meteor.json and <ds>_<tag>.meteor_rows.jsonl (uid -> row score).
    python scripts/eval/score_meteor.py --ds ctrate_report_list_val --tags q35_sft_s11734 nvfm
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from finetune.vlm.report_metrics import strip_answer_block  # noqa: E402

PRED = REPO / "finetune/results_report/predictions"
OUT = REPO / "finetune/results_report/meteor"
JAVA = Path("/tmp/cube_java/bin")


def clean(text):
    return " ".join(strip_answer_block(text).replace("|||", " ").split())


def write(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def report_set(name: str) -> str:
    """CT-RATE / MR-RATE reports, or one of their degraded 200-row sets (<base>_d200_<set>)."""
    if not any(name == b or name.startswith(b + "_d200_") for b in ("ctrate_report_list_val", "mrrate_study_report_list_val")):
        raise argparse.ArgumentTypeError(f"{name}: not a CT-RATE / MR-RATE report set")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, type=report_set)
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    os.environ["PATH"] = f"{JAVA}:{os.environ['PATH']}"
    os.environ.setdefault("JAVA_TOOL_OPTIONS", "-XX:ActiveProcessorCount=1 -XX:+UseSerialGC")
    java = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()
    from importlib.metadata import version
    from pycocoevalcap.meteor.meteor import Meteor
    m = Meteor()
    OUT.mkdir(parents=True, exist_ok=True)
    for tag in args.tags:
        t0 = time.time()
        rows = [json.loads(line) for line in open(PRED / f"{args.ds}_{tag}.jsonl")]
        gts = {i: [clean(r["gold"])] for i, r in enumerate(rows)}
        res = {i: [clean(r.get("pred", ""))] for i, r in enumerate(rows)}
        score, scores = m.compute_score(gts, res)
        out = {"ds": args.ds, "tag": tag, "n": len(rows), "n_empty_pred": sum(not v[0] for v in res.values()), "meteor": score,
               "meteor_row_mean": sum(scores) / len(scores), "impl": f"pycocoevalcap {version('pycocoevalcap')} Meteor (meteor-1.5.jar -l en -norm)",
               "java": next((x for x in java if "version" in x), "")}
        write(OUT / f"{args.ds}_{tag}.meteor_rows.jsonl", "".join(json.dumps({"uid": r["uid"], "meteor": s}) + "\n" for r, s in zip(rows, scores)))
        write(OUT / f"{args.ds}_{tag}.meteor.json", json.dumps(out, indent=1))
        print(f"{args.ds} {tag}: n {len(rows)}, METEOR {100 * score:.2f} (row mean {100 * out['meteor_row_mean']:.2f}), {time.time() - t0:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
