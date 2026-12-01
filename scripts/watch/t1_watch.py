#!/home/jovyan/data-1/.conda/envs/woo/bin/python
"""3-hour tripwires of the next GRPO recipe, from the run's own logs (read-only).

    python scripts/watch/t1_watch.py --run checkpoints/<dir> --recipe FULL_OPEN [--steps 1330] [--end STEP]

Window = the last --steps logged steps (3 h ~ 1,330 steps at 8.1 s/step). Reports pooled r_set, labels per answer / gold, miss, block, tok mean and SD,
grad norm, and from samples.jsonl the share of completions (report without the answer block) with a word 4-gram >= 4 times; TRIP lines name what crossed.
Thresholds are fixed per recipe below, from the runs of 10/28 - 11/05."""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from finetune.vlm.report_metrics import tokenize, strip_answer_block  # noqa: E402
COMMON = dict(r_set=22.0, block=98.5, tok_sd=50.0, rep4x=25.0, gnorm=0.35, ratio_lo=1.0, ratio_hi=1.70, miss=10.0, tok_lo=270.0, tok_hi=370.0, mr_none=100.0, loop3=100.0)
TRIP = {"P25_NF25_H": dict(ratio_lo=1.10, ratio_hi=1.60, miss=16.0, mr_none=30.0),
        "FULL_OPEN": dict(ratio_lo=1.10, ratio_hi=1.60, miss=16.0, mr_none=30.0, gnorm=0.90, tok_sd=45.0, loop3=3.0)}
def load(p):
    out = {}
    for l in open(p):
        try: r = json.loads(l)
        except ValueError: continue
        if "step" in r: out[r["step"]] = r
    return out
def rep4x(text):
    t = tokenize(strip_answer_block(text))
    return len(t) >= 4 and max(Counter(tuple(t[i:i+4]) for i in range(len(t)-3)).values()) >= 4
MD = re.compile(r"\*\*|^\s*\d+[.)]\s|^\s*[-*\u2022]\s|^#+\s", re.M)
def tandem3(t, maxn=8):                                                 # a phrase of 1-8 words three times in a row
    for n in range(1, maxn+1):
        for i in range(len(t)-3*n+1):
            if t[i:i+n] == t[i+n:i+2*n] == t[i+2*n:i+3*n]: return True
    return False
def sent3(text):                                                        # one sentence three times
    s = [x.strip().lower() for x in re.split(r"[.\n]+", text) if len(x.split()) >= 3]
    return bool(s) and max(Counter(s).values()) >= 3
def loop3(text):
    """The full-LLM collapse of 11/01 in one flag: tandem repeats, repeated sentences or markdown. LoRA runs: window max 2.31 %."""
    n = strip_answer_block(text)
    return tandem3(tokenize(n)) or sent3(n) or bool(MD.search(n))
def mr_findings_share(run):
    """Share of the run's prompts that are MR-RATE studies with findings, from the sampler lines of train.log (None if absent)."""
    t = (run / "train.log").read_text(errors="replace") if (run / "train.log").exists() else ""
    s, nf = re.search(r"mr-rate [\d.]+ % of the records, ([\d.]+) % of the run's", t), re.search(r"\[grpo\] mr-rate: .*?no finding [\d.]+ -> ([\d.]+) %", t)
    return float(s.group(1)) / 100 * (1 - float(nf.group(1)) / 100) if s and nf else None
def check(run, recipe, steps, end=None):
    th = {**COMMON, **TRIP[recipe]}
    log = load(run / "train_log.jsonl")
    last = end or max(log)
    sel = [r for s, r in sorted(log.items()) if last - steps < s <= last]
    a = {k: np.array([r.get(k, np.nan) for r in sel], float) for k in ("r_set", "n_pred", "n_ref", "block", "tok", "grad_norm", "miss")}
    m = dict(step=last, n=len(sel), r_set=100*a["r_set"].mean(), ratio=a["n_pred"].mean()/a["n_ref"].mean(), miss=100*np.nanmean(a["miss"]) if np.isfinite(a["miss"]).any() else None,
             block=100*a["block"].mean(), tok=a["tok"].mean(), tok_sd=a["tok"].std(ddof=1), gnorm=a["grad_norm"].mean())
    v, none, lp = [], [], []                                                    # none: no-finding answers on MR studies with findings (~14 prompts in 3 h: noisy)
    f = run / "samples.jsonl"
    if f.exists():
        for l in open(f):
            d = json.loads(l)
            if last - steps < d["step"] <= last:
                v += [rep4x(c["text"]) for c in d["completions"]]
                lp += [loop3(c["text"]) for c in d["completions"]]
                if d["ref"] and ("MR-RATE" in str(d["volume"]) or "/mri/" in str(d["volume"])):
                    none += [c["status"] == "none" for c in d["completions"]]
    m["rep4x"] = 100*np.mean(v) if v else None; m["n_text"] = len(v)
    m["mr_none"] = 100*np.mean(none) if none else None; m["n_mr_abn"] = len(none)
    m["loop3"] = 100*np.mean(lp) if lp else None
    sh = mr_findings_share(run)                                                 # every such answer is a miss: the all-rank miss caps mr_none
    m["mr_none_max"] = 100*(m["miss"]/100 - (1 - m["block"]/100))/sh if sh and m["miss"] is not None else None
    trips = []
    if m["r_set"] < th["r_set"]: trips.append(f"r_set {m['r_set']:.2f} < {th['r_set']}")
    if m["ratio"] > th["ratio_hi"]: trips.append(f"labels / gold {m['ratio']:.2f} > {th['ratio_hi']}")
    if m["ratio"] < th["ratio_lo"]: trips.append(f"labels / gold {m['ratio']:.2f} < {th['ratio_lo']}")
    if m["miss"] is not None and m["miss"] > th["miss"]: trips.append(f"miss {m['miss']:.2f} > {th['miss']}")
    if m["block"] < th["block"]: trips.append(f"block {m['block']:.2f} < {th['block']}")
    if m["tok_sd"] >= th["tok_sd"]: trips.append(f"tok SD {m['tok_sd']:.0f} >= {th['tok_sd']:.0f}")
    if not th["tok_lo"] <= m["tok"] <= th["tok_hi"]: trips.append(f"tok {m['tok']:.0f} outside {th['tok_lo']:.0f}-{th['tok_hi']:.0f}")
    if m["gnorm"] > th["gnorm"]: trips.append(f"grad norm {m['gnorm']:.2f} > {th['gnorm']}")
    if m["rep4x"] is not None and m["rep4x"] > th["rep4x"]: trips.append(f"4-gram >= 4x {m['rep4x']:.1f} % > {th['rep4x']}")
    if m["loop3"] is not None and m["loop3"] > th["loop3"]: trips.append(f"loop3 {m['loop3']:.1f} % > {th['loop3']}")
    if m["mr_none"] is not None and m["mr_none"] > th["mr_none"]: trips.append(f"MR no finding on findings {m['mr_none']:.1f} % > {th['mr_none']}"
        + (f" (samples; all-rank miss caps it at {m['mr_none_max']:.1f} %)" if m["mr_none_max"] is not None else ""))
    return m, trips
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--recipe", choices=sorted(TRIP), required=True)
    ap.add_argument("--steps", type=int, default=1330); ap.add_argument("--end", type=int, default=None)
    a = ap.parse_args()
    run = Path(a.run) if Path(a.run).is_absolute() else REPO / a.run
    m, t = check(run, a.recipe, a.steps, a.end)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()}))
    print("OK" if not t else "TRIP: " + "; ".join(t))
