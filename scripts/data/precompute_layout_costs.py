"""Per-volume vision layouts of the training volumes, for the cost-balanced batch sampler (finetune/cube_vl/sampler.py;
user ~03:5x KST 11/09: "4번은 cpu 96개 코어를 최대한 활용해서 빠르게 처리해봐").

    python3 scripts/data/precompute_layout_costs.py --volumes <json list of paths> --out <jsonl> [--workers 80]

Each volume goes through the training loader exactly (dataset.load_octo with the dataset's g2w rule: .npy geometry from
the path, NIfTI from the loaded header) and octo3d.plan_layout with the given layout options (default the pilot's: tile rule
ceil, raster sar, max_tiles 64 so that a volume over the training cap is recorded too). One line per volume: path,
image tokens (layout.num_tokens), tiles (the canvas tile count), thumb_is_tile (thumb_from_tile reuses its tile), the
foreground box (S, R, A mm). Workers run at nice 19 (a live training's loaders keep priority), one torch thread each,
and drop each file's page cache after reading it (the memory cgroup counts page cache). Lines are appended as they come:
a rerun skips the paths already in --out.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _init():
    os.nice(19)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)


def _drop_cache(path: str) -> None:
    for p in (path, path + ".zst") if not path.endswith(".zst") else (path,):
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _one(path: str, layout_kw: dict, max_tiles: int) -> dict:
    from finetune.cube_vl import dataset as DS
    from cube.vlm import cube_vl as O
    try:
        g = None if str(path).endswith(DS.NIFTI) else DS.loader_g2w(path, None)
        _, _, lay = DS.load_octo(path, max_tiles, layout_kw, g2w=g)
        out = {"path": path, "tokens": int(lay.num_tokens), "tiles": int(lay.tiles[0] * lay.tiles[1] * lay.tiles[2]),
               "thumb_is_tile": bool(O.thumbnail_is_tile(lay)), "box": [round(float(x), 1) for x in lay.box_mm]}
    except Exception as exc:                                             # noqa: BLE001
        out = {"path": path, "error": f"{type(exc).__name__}: {exc}"[:300]}
    _drop_cache(path)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=80)
    ap.add_argument("--tile-rule", default="ceil")
    ap.add_argument("--raster", default="sar")
    ap.add_argument("--max-tiles", type=int, default=64)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from finetune.cube_vl.dataset import plan_layout_kw
    layout_kw = plan_layout_kw(tile_rule=a.tile_rule, raster=a.raster)
    paths = json.load(open(a.volumes))
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in open(out):
            try:
                done.add(json.loads(line)["path"])
            except Exception:                                            # noqa: BLE001
                pass
    todo = [p for p in paths if p not in done]
    print(f"{len(paths)} volumes, {len(done)} done before, {len(todo)} to do, {a.workers} workers, layout {layout_kw}",
          flush=True)
    t0, n, bad = time.time(), 0, 0
    with open(out, "a") as f, ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        futs = [ex.submit(_one, p, layout_kw, a.max_tiles) for p in todo]
        for fu in as_completed(futs):
            r = fu.result()
            f.write(json.dumps(r) + "\n")
            n += 1
            bad += "error" in r
            if n % 5000 == 0:
                f.flush()
                el = time.time() - t0
                print(f"{n} / {len(todo)} in {el / 60:.1f} min ({n / el:.0f} vol/s), {bad} errors", flush=True)
    print(f"done: {n} volumes in {(time.time() - t0) / 60:.1f} min, {bad} errors", flush=True)


if __name__ == "__main__":
    main()
