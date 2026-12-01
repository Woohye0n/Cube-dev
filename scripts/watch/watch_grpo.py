"""Status of a Cube-VL GRPO run (finetune/cube_vl/grpo.py) for the periodic check-ins.

  python3 scripts/watch/watch_grpo.py --run checkpoints/<run> --stdout <its stdout> --pid-file <its launcher pid file> \
      [--hours 3] [--state <json>]

Prints: processes alive (launcher group from --pid-file, rank processes), the newest train_log.jsonl
record and its age (a hang shows as an old record), progress since the previous check (--state remembers the time,
step and stdout offset of the last call), per-window means of the step records (last --hours vs the window before;
window lengths from the logged s_per_step), new warnings / errors / [graph-decode] captures in the stdout since the
previous check, the checkpoints (latest.pt step, step<N>.pt) and the GPUs. Times in KST. Read-only except --state.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KST = dt.timezone(dt.timedelta(hours=9))
KEYS = ("reward", "r_set", "r_len", "n_pred", "n_ref", "tok", "block", "trunc", "grad_norm", "s_per_step",
        "gen_s_max", "pg_s_max")
ALERTS = re.compile(r"\[warn\]|non-finite|Traceback|Error|\[fatal\]|out of memory|NCCL|DIVERGED|Killed|END rc=")


def kst(t: float) -> str:
    return dt.datetime.fromtimestamp(t, KST).strftime("%m/%d %H:%M KST")


def records(path: Path) -> list[dict]:
    out = {}
    for line in path.open():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "step" in r:
            out[r["step"]] = r                                          # a resume may re-log a step: keep the last
    return [out[k] for k in sorted(out)]


def windows(recs: list[dict], hours: float) -> tuple[list[dict], list[dict]]:
    """Split the newest records into the last `hours` and the `hours` before, by summed step time."""
    span, cur, prev, t = hours * 3600, [], [], 0.0
    for i in range(len(recs) - 1, 0, -1):
        dt_rec = recs[i]["s_per_step"] * max(1, recs[i]["step"] - recs[i - 1]["step"])
        (cur if t < span else prev).append(recs[i])
        t += dt_rec
        if t >= 2 * span:
            break
    return cur[::-1], prev[::-1]


def means(rs: list[dict]) -> dict:
    if not rs:
        return {}
    m = {k: sum(r.get(k, 0.0) for r in rs) / len(rs) for k in KEYS}
    m["bad"] = sum(sum(v for k, v in r.items() if k.startswith("bad_")) for r in rs) / len(rs)
    m["steps"] = f"{rs[0]['step']}-{rs[-1]['step']}"
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stdout", required=True)
    ap.add_argument("--pid-file", required=True)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--state", default="", help="json remembering the previous call (progress + new stdout lines)")
    a = ap.parse_args()
    os.chdir(REPO)
    run, now = Path(a.run), time.time()
    print(f"[grpo-watch] {kst(now)}  run {run}")

    pid_txt = Path(a.pid_file).read_text().split() if Path(a.pid_file).exists() else []     # empty = launch_next.sh made it, no launcher wrote it
    pgid = int(pid_txt[0]) if pid_txt else None
    alive = False
    if pgid:
        try:
            os.killpg(pgid, 0)
            alive = True
        except OSError:
            pass
    ranks = 0
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if any(f"-m finetune.{m}.grpo" in cmd for m in ("cube_vl", "vlm_octo")) and f"--output {run}" in cmd \
                and "torch.distributed.run" not in cmd:                   # vlm_octo = the module name before 11/14
            if os.getpgid(int(d.name)) == int(d.name):                  # the rank itself, not its loader workers
                ranks += 1
    print(f"  processes: launcher group {pgid} {'alive' if alive else 'GONE'}, rank processes {ranks}")

    recs = records(run / "train_log.jsonl") if (run / "train_log.jsonl").exists() else []
    if not recs:                                                         # a new run before its first logged step
        print(f"  no step record yet in {run / 'train_log.jsonl'}")
        return 0
    last = recs[-1]
    age = now - (run / "train_log.jsonl").stat().st_mtime
    eta = now + last["eta_h"] * 3600
    print(f"  newest record: step {last['step']} / epoch {last['epoch']}, written {age / 60:.1f} min ago"
          f"{'  <-- STALE (no record for > 15 min)' if age > 900 else ''}; eta {last['eta_h']:.1f} h -> {kst(eta)}")

    state = json.loads(Path(a.state).read_text()) if a.state and Path(a.state).exists() else {}
    if state:
        dh = (now - state["time"]) / 3600
        ds = last["step"] - state["step"]
        print(f"  since the previous check ({kst(state['time'])}, step {state['step']}): {ds} steps in {dh:.2f} h"
              f" = {3600 * dh / max(ds, 1):.2f} s/step")

    cur, prev = windows(recs, a.hours)
    mc, mp = means(cur), means(prev)
    fmt = {"reward": 4, "r_set": 4, "r_len": 4, "n_pred": 2, "n_ref": 2, "tok": 1, "block": 4, "trunc": 4,
           "grad_norm": 4, "s_per_step": 2, "gen_s_max": 2, "pg_s_max": 2, "bad": 4}
    print(f"  window means (last {a.hours:g} h = steps {mc.get('steps')} vs the {a.hours:g} h before = steps "
          f"{mp.get('steps')}):")
    for k, n in fmt.items():
        if k in mc:
            pv = f"{mp[k]:.{n}f}" if k in mp else "-"
            print(f"    {k:<10} {mc[k]:.{n}f}   (before {pv})")
    nan = [r["step"] for r in cur if any(isinstance(v, float) and v != v for v in r.values())]
    if nan:
        print(f"  NaN in records of steps {nan[:10]}")

    out = Path(a.stdout)
    off = state.get("stdout_offset", 0) if state.get("stdout") == str(out) else 0
    size = out.stat().st_size
    if off > size:
        off = 0
    with out.open("rb") as f:
        f.seek(off)
        new = f.read().decode(errors="replace").splitlines()
    alerts = [l for l in new if ALERTS.search(l)]
    caps = [l for l in new if l.startswith("[graph-decode]")]
    lp = [l for l in new if l.startswith("[logprob-check]")]
    print(f"  stdout since {'the previous check' if off else 'its start'}: {len(new)} lines, alerts {len(alerts)}, "
          f"[graph-decode] captures {len(caps)}, log-prob checks {len(lp)}")
    for l in alerts[-8:]:
        print(f"    ! {l[:200]}")
    if caps:
        print(f"    last capture: {caps[-1][:160]}")

    ck = run / "latest.pt"
    try:
        import torch
        step = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)["step"]
    except Exception as exc:                                             # noqa: BLE001
        step = f"unreadable ({type(exc).__name__})"
    steps = sorted(int(m.group(1)) for p in run.glob("step*.pt") if (m := re.fullmatch(r"step(\d+)\.pt", p.name)))
    if ck.exists():
        print(f"  checkpoints: latest.pt step {step} ({kst(ck.stat().st_mtime)}), step files {steps}")
    else:                                                                # before the first save
        print(f"  checkpoints: no latest.pt yet, step files {steps}")

    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split("\n")
    gpus = [l.split(", ") for l in q if l.strip()]
    if gpus:
        print("  GPUs: " + "  ".join(f"{g[0]}:{int(g[1]) // 1024}G/{g[2]}%/{float(g[3]):.0f}W" for g in gpus))

    if a.state:
        Path(a.state).write_text(json.dumps({"time": now, "step": last["step"], "stdout": str(out),
                                             "stdout_offset": size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
