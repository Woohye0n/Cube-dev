"""Preflight for run_jepa_v4.sh: does the degradation cache configured in the environment serve the
training's CT volumes, and with what strength?

Reads CUBE_DEGCACHE_ROOTS / CUBE_DEGCACHE_K / CUBE_DEGCACHE_TASKS exactly as the dataset does
(cube.data.degradation_cache), samples CT paths from the training manifests, and reports per task the
share of sampled volumes that have SOME realisation k < K (degradation_cache.load_for's rule: a miss on
the drawn k falls back to the others), plus the PROFILE_k*.json "profile" of every (root, k) that serves
hits ("base?" = no PROFILE file, i.e. a cache built before 2026-10-21 = the base strength).

Why (review, 2026-10-21): STRONG_SYNTH=1 with the default root reads the BASE cache and trains at base
strength under a strong label; the s2 root with CUBE_DEGCACHE_K=1 misses every ct_all volume (they
are at k=1 there), so each read is synthesised live (~8 s) while BalancedTaskBatchSampler costs it as a
cache hit. --expect-strong --strict turns both into a refused launch.

    python scripts/data/check_degcache_coverage.py --manifests a.txt b.txt [--extra c.txt] [--metal-all-ct]
        [--expect-strong] [--strict] [--allow-partial] [--n 400] [--min-coverage 0.98]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--metal-all-ct", action="store_true")
    ap.add_argument("--expect-strong", action="store_true")
    ap.add_argument("--expect-base", action="store_true",
                    help="a base-strength run: any hit served by a \"strong\" realisation is a (fatal) mismatch")
    ap.add_argument("--strict", action="store_true", help="exit non-zero on a failed check")
    ap.add_argument("--allow-partial", action="store_true", help="coverage below --min-coverage only warns")
    ap.add_argument("--n", type=int, default=400, help="CT paths sampled per list group; 0 = every path")
    ap.add_argument("--min-coverage", type=float, default=0.98)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from cube.data import degradation_cache as dc
    from cube.data.reconstruction_dataset import PreprocessedVolumeDataset as P

    roots, K, tasks = dc.DEFAULT_ROOTS, int(dc.DEFAULT_REALISATIONS), tuple(dc.CACHED_TASK_IDS)
    print(f"[degcache-check] roots {[str(r) for r in roots]} K={K} tasks {tasks}", flush=True)
    if K <= 0 or not tasks:
        print("[degcache-check] cache disabled (K=0 or no tasks): nothing to check", flush=True)
        return 0
    # The corpus manifests and the --extra lists are checked as separate groups (2026-10-21 review): the extra
    # downstream volumes are ~1% of the CT paths but ~15% of the CT draws (x30 sampling), so a pooled
    # uniform sample could pass while most of them miss. --n 0 checks every path.
    groups: dict[str, list[str]] = {}
    for label, lists in (("corpus", list(args.manifests)), ("extra", list(args.extra))):
        ps: list[str] = []
        for m in lists:
            with open(m) as f:
                ps += [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")
                       and P._is_probably_ct_path(Path(ln.strip()))]
        ps = sorted(set(ps))
        if ps:
            groups[label] = ps if int(args.n) <= 0 else random.Random(args.seed).sample(ps, min(int(args.n), len(ps)))
    anatomy = None
    if 4 in tasks and not args.metal_all_ct:
        from cube.data.ct_anatomy import AnatomyIndex
        anatomy = AnatomyIndex()

    def profile(root: Path, k: int) -> str:
        f = root / f"PROFILE_k{k}.json"
        if not f.exists():
            return "base?"
        try:
            rec = json.loads(f.read_text())
        except Exception:
            return "?"
        prof = str(rec.get("profile", "?"))
        mv = rec.get("metal_variant")   # recorded by builds after 2026-10-21 18:4x KST
        if prof == "strong" and mv is not None and mv != "clinical_strong":
            return f"strong-but-metal-{mv}"
        return prof

    failures: list[str] = []          # coverage: fatal only with --strict (and not --allow-partial)
    mismatches: list[str] = []        # profile: always fatal
    for t, (label, sample) in [(t, g) for t in tasks for g in groups.items()]:
        eligible = [p for p in sample if t != 4 or anatomy is None or p in anatomy]
        served: dict[tuple[str, int], int] = {}
        hit, missing = 0, []
        for p in eligible:
            found = False
            for k in range(K):   # every realisation: load_for draws any of them
                root = dc.root_for(k, roots)
                if dc.cache_path(root, t, p, k).exists():
                    served[(str(root), k)] = served.get((str(root), k), 0) + 1
                    found = True
            hit += int(found)
            if not found and len(missing) < 3:
                missing.append(p)
        cov = hit / max(1, len(eligible))
        profs = {f"{r}:k{k}": f"{n} ({profile(Path(r), k)})" for (r, k), n in sorted(served.items())}
        print(f"[degcache-check] task {t} ({dc.TASK_DIRNAME.get(t, '?')}) {label}: {hit}/{len(eligible)} = "
              f"{cov:.2%} served by {profs}" + (f"; e.g. missing {missing}" if missing else ""), flush=True)
        if cov < float(args.min_coverage):
            msg = f"task {t} {label} coverage {cov:.2%} < {args.min_coverage:.1%}"
            (print(f"[degcache-check] WARN {msg} (allowed partial)", flush=True) if args.allow_partial
             else failures.append(msg))
        if args.expect_strong:
            weak = [rk for rk in served if profile(Path(rk[0]), rk[1]) != "strong"]
            if weak:
                mismatches.append(f"task {t} served by non-strong realisations {weak}")
        if args.expect_base:
            strong = [rk for rk in served if profile(Path(rk[0]), rk[1]).startswith("strong")]
            if strong:
                mismatches.append(f"task {t}: a base run would read STRONG realisations {strong}")
    for f in failures:
        print(f"[degcache-check] {'FAIL' if args.strict else 'WARN'} {f}", flush=True)
    for f in mismatches:
        print(f"[degcache-check] FAIL {f}", flush=True)
    return 2 if (mismatches or (failures and args.strict)) else 0


if __name__ == "__main__":
    sys.exit(main())
