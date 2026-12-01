#!/usr/bin/env python3
"""Hand files to the 3DMed-2 server through a PRIVATE Hugging Face repo.

The lab NAS keeps resetting 3DMed-2's IP before the SSH banner, so the user opened this route (2026-10-19:
"앞으로도 계속 저 서버랑 소통 해야되는데 nas가 이렇게 막히니까 hf를 뚫어놓긴 해야될거아니야"). Only model checkpoints,
code, docs and result files travel this way -- never imaging data or dataset manifests: anything outside the
suffix allowlist below, or under a dataset tree, is refused.

    python3 scripts/hf_xfer.py whoami
    python3 scripts/hf_xfer.py put v42 checkpoints/jepa_v42_261019_encoders/v42_step15000_encoders.pt [more ...]
    python3 scripts/hf_xfer.py --repo wooohyeooon/Cube put . checkpoints/hf_release/cube/* --message "Upload Cube" --no-sums   # "." = the repo root
    python3 scripts/hf_xfer.py ls [v42]
    python3 scripts/hf_xfer.py rm v42          # once the receiver has checked the sha256
    python3 scripts/hf_xfer.py purge [--dry-run]   # free quota held by deleted files (irreversible)
    python3 scripts/hf_xfer.py datasets            # the token user's dataset repos: files, size
    python3 scripts/hf_xfer.py rm-dataset NAME [NAME ...] [--dry-run]   # delete whole dataset repos (irreversible)
    python3 scripts/hf_xfer.py rm-repo NAME [NAME ...] [--dry-run]      # delete whole model repos (irreversible)
    python3 scripts/hf_xfer.py get x3d2_code finetune/from_3dmed2/code [--only 'finetune/*'] [--extract]

get is the other direction (2026-10-22, user: "외부 m/x 검증 및 파인튜닝 세팅들 전부 받아와서 얼라인 맞춰. 이제 gpu
활용은 여기서만 할거야"): 3DMed-2 uploads a folder with SHA256SUMS (`<sha256>  <relative path>` per line) committed
last; get refuses a folder without it, downloads every listed file with its relative path, checks each sha256,
and moves it into place only then. Ingress accepts the outbound types plus per-case records (.jsonl, .tsv) and
packed trees (.tar.gz / .tgz, unpacked by --extract only after every member is checked: a regular file with a
safe relative path, not imaging / binary / nested archive, <= 64 MiB -- code trees carry LICENSE, .gitignore, .cfg
and the like, so members are screened by what they must NOT be); imaging formats (.nii.gz, .npy, .npz, .zst, ...)
are refused either way. An existing file with a different sha256 is never overwritten without --overwrite.

put commits the files into <subdir>/ of the repo, then <subdir>/SHA256SUMS in a second commit (a previous
SHA256SUMS is deleted first), so SHA256SUMS present = folder complete, as on the NAS; the remote LFS sha256 of
every file is then compared with the local one. put --message (a release, user 2026-11-16) commits the files and
SHA256SUMS together in one commit under that message; --no-sums (with --message) leaves SHA256SUMS out, for a model
release, whose files' sha256 the Hub shows itself (user 2026-11-16: "SHA256 이건 왜올리는거야?"). The repo is created
private and refused if it is not private.
The token comes from HF_TOKEN or the HF cache under HF_HOME and is never printed. Repo: --repo, else
$HF_XFER_REPO, else <token user>/cube-handoff.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/home/jovyan/data-1/.cache/huggingface")

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi  # noqa: E402

ALLOWED_SUFFIXES = {".pt", ".pth", ".safetensors", ".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml",
                    ".toml", ".csv", ".png", ".pdf", ".log", ".sha256"}
ALLOWED_NAMES = {"SHA256SUMS"}
# imaging data and manifests never go this way, whatever the suffix
REFUSED_PARTS = ("datasets", "MR-RATE", "CT-RATE", "OpenMind", "npy256", "datasets_vlm", "data_meta", "INSPECT",
                 "Merlin", "cube_degcache")
MAX_BYTES = 2 * 1024 ** 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check_allowed(path: Path, max_bytes: int = MAX_BYTES) -> None:
    rp = path.resolve()
    if not rp.is_file():
        raise SystemExit(f"not a file: {path}")
    if rp.suffix.lower() not in ALLOWED_SUFFIXES and rp.name not in ALLOWED_NAMES:
        raise SystemExit(f"refused (suffix {rp.suffix or '-'} is not a checkpoint / code / doc / result type): {path}")
    if any(part in REFUSED_PARTS for part in rp.parts):
        raise SystemExit(f"refused (inside a dataset tree): {path}")
    if rp.stat().st_size > max_bytes:
        raise SystemExit(f"refused (> {max_bytes / 2**30:g} GiB; put --max-gib raises it for this call): {path}")


def repo_id(api: HfApi, args) -> str:
    if args.repo:
        return args.repo
    if os.environ.get("HF_XFER_REPO"):
        return os.environ["HF_XFER_REPO"]
    return f"{api.whoami()['name']}/cube-handoff"


def cmd_whoami(api: HfApi, args) -> None:
    w = api.whoami()
    tok = (w.get("auth") or {}).get("accessToken") or {}
    fg = tok.get("fineGrained") or {}
    scoped = [(s.get("entity", {}).get("type"), s.get("entity", {}).get("name"), s.get("permissions"))
              for s in fg.get("scoped", [])]
    print(f"user {w.get('name')} | token role {tok.get('role')} | fine-grained global {fg.get('global')}")
    for s in scoped:
        print(f"  scoped: {s}")
    print(f"handoff repo would be {repo_id(api, args)} (private)")


def ensure_private_repo(api: HfApi, rid: str) -> None:
    api.create_repo(rid, private=True, exist_ok=True, repo_type="model")
    if not api.repo_info(rid, repo_type="model").private:
        raise SystemExit(f"{rid} is NOT private -- refusing to upload")


def cmd_put(api: HfApi, args) -> None:
    files = [Path(f) for f in args.files]
    for f in files:
        check_allowed(f, int(args.max_gib * 2 ** 30))
    sub = args.subdir.strip("/")
    pre = "" if sub in ("", ".") else f"{sub}/"   # "." = the repo root (a model repo: README.md shows as its card)
    rid = repo_id(api, args)
    ensure_private_repo(api, rid)
    sums = {f.name: sha256(f) for f in files}
    if len(sums) != len(files):
        raise SystemExit("two files share a name")
    if "SHA256SUMS" in sums:
        raise SystemExit("SHA256SUMS is written by put itself: leave it out of the files")
    if args.no_sums and not args.message:
        raise SystemExit("--no-sums is for a release (--message): a handoff without SHA256SUMS is refused by get")
    existing = set(api.list_repo_files(rid, repo_type="model"))
    if f"{pre}SHA256SUMS" in existing:       # absent SHA256SUMS = folder incomplete while the new files go up
        api.create_commit(rid, repo_type="model",
                          operations=[CommitOperationDelete(path_in_repo=f"{pre}SHA256SUMS")],
                          commit_message=f"{pre or '/'}: drop old SHA256SUMS")
    adds = [CommitOperationAdd(path_in_repo=f"{pre}{f.name}", path_or_fileobj=str(f)) for f in files]
    text = "".join(f"{h}  {n}\n" for n, h in sums.items())
    sums_add = CommitOperationAdd(path_in_repo=f"{pre}SHA256SUMS", path_or_fileobj=text.encode())
    if args.message:                         # a release: one commit
        api.create_commit(rid, repo_type="model", operations=adds + ([] if args.no_sums else [sums_add]),
                          commit_message=args.message)
    else:
        api.create_commit(rid, repo_type="model", operations=adds,
                          commit_message=f"{pre or '/'}: {', '.join(f.name for f in files)}")
        api.create_commit(rid, repo_type="model", operations=[sums_add],
                          commit_message=f"{pre or '/'}: SHA256SUMS (folder complete)")
    info = {p.path: p for p in api.get_paths_info(rid, [f"{pre}{n}" for n in sums], repo_type="model")}
    bad = 0
    for f in files:
        p = info.get(f"{pre}{f.name}")
        remote_sha = getattr(getattr(p, "lfs", None), "sha256", None) if p else None
        ok = p is not None and p.size == f.stat().st_size and (remote_sha is None or remote_sha == sums[f.name])
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {pre}{f.name}: {f.stat().st_size} B, sha256 {sums[f.name]}"
              f"{'' if remote_sha else ' (no LFS hash: size checked)'}")
    print(f"{'published' if not bad else 'FAILED'}: {rid} {pre or '/'}{'' if args.no_sums else ' + SHA256SUMS'}")
    sys.exit(1 if bad else 0)


def cmd_ls(api: HfApi, args) -> None:
    rid = repo_id(api, args)
    for p in api.list_repo_tree(rid, path_in_repo=args.subdir or None, recursive=True, repo_type="model"):
        size = getattr(p, "size", None)
        print(f"{p.path}{'' if size is None else f'  {size} B'}")


GET_EXTRA_SUFFIXES = {".jsonl", ".tsv"}
GET_EXTRA_NAMES = {"DONE", "CANCELLED", "STOPPED", "NO_BEST"}   # run / evaluator status markers (empty or tiny text)
# a run log kept under a status tag, e.g. train.log.cancelled_1020 / .log.stopped_1022c (plain text)
LOG_BACKUP_TAG = __import__("re").compile(r"\.log\.[a-z0-9_]{1,40}$")
ARCHIVE_SUFFIXES = (".tar.gz", ".tgz")
IMAGING_SUFFIXES = (".nii.gz", ".nii", ".npy", ".npz", ".zst", ".mha", ".mhd", ".nrrd", ".dcm", ".h5", ".hdf5")
REPO_ROOT = Path(__file__).resolve().parents[1]
BINARY_SUFFIXES = (".so", ".dll", ".dylib", ".exe", ".whl", ".egg", ".pyc", ".pyd", ".o", ".a", ".bin")
MAX_MEMBER_BYTES = 64 * 1024 ** 2


def ingress_ok(name: str, archives: bool = True) -> bool:
    n = name.lower()
    if n.endswith(IMAGING_SUFFIXES):
        return False
    if n.endswith(ARCHIVE_SUFFIXES):
        return archives
    return (Path(n).suffix in ALLOWED_SUFFIXES or Path(n).suffix in GET_EXTRA_SUFFIXES
            or Path(name).name in ALLOWED_NAMES or Path(name).name in GET_EXTRA_NAMES
            or bool(LOG_BACKUP_TAG.search(n)))


def safe_rel(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or not rel or any(part in ("..", "") for part in p.parts):
        raise SystemExit(f"refused (unsafe relative path): {rel!r}")
    return p


def check_dest(dest: Path) -> Path:
    d = dest.resolve()
    if any(part in REFUSED_PARTS for part in d.parts):
        raise SystemExit(f"refused (destination inside a dataset tree): {dest}")
    if not (str(d).startswith(str(REPO_ROOT) + os.sep) or str(d).startswith("/tmp/")):
        raise SystemExit(f"refused (destination outside the repo and /tmp): {dest}")
    return d


def _member_rel(name: str) -> str:
    return name[2:] if name.startswith("./") else name


def extract_checked(archive: Path, out_dir: Path) -> int:
    """Unpack only relative regular files of the accepted types; refuse the whole archive otherwise."""
    import tarfile

    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()
        total = 0
        for m in members:
            if m.isdir():
                continue
            if not m.isfile():
                raise SystemExit(f"refused {archive.name}: {m.name} is not a regular file")
            low = _member_rel(m.name).lower()
            safe_rel(_member_rel(m.name))
            if low.endswith(IMAGING_SUFFIXES + ARCHIVE_SUFFIXES + BINARY_SUFFIXES):
                raise SystemExit(f"refused {archive.name}: imaging / archive / binary member: {m.name}")
            if m.size > MAX_MEMBER_BYTES:
                raise SystemExit(f"refused {archive.name}: member over {MAX_MEMBER_BYTES >> 20} MiB: {m.name}")
            total += m.size
        if total > 64 * 1024 ** 3:
            raise SystemExit(f"refused {archive.name}: {total / 2**30:.1f} GiB unpacked")
        n = 0
        for m in members:
            if m.isfile():
                rel = safe_rel(_member_rel(m.name))
                target = out_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                tmp = target.with_name(target.name + f".{os.getpid()}.part")
                with open(tmp, "wb") as f:
                    while chunk := src.read(1 << 24):
                        f.write(chunk)
                os.replace(tmp, target)
                n += 1
    return n


def cmd_get(api: HfApi, args) -> None:
    """Parallel plain-HTTP download (2026-10-22): this server gets 0.2-2 MB/s per stream from HF's CDN (the data
    session's measurement; 0.53 GB took 5 min one file at a time), so throughput comes from --workers streams at
    once. Each file's sha256 is computed while it streams and checked against SHA256SUMS before it is moved."""
    import fnmatch
    import hashlib
    import shutil
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from huggingface_hub import get_token, hf_hub_download, hf_hub_url

    sub = args.subdir.strip("/")
    rid = repo_id(api, args)
    dest = check_dest(Path(args.dest))
    remote = {p[len(sub) + 1:] for p in api.list_repo_files(rid, repo_type="model") if p.startswith(sub + "/")}
    if "SHA256SUMS" not in remote:
        raise SystemExit(f"{rid} {sub}/ has no SHA256SUMS yet (upload incomplete) -- nothing fetched")
    stage = dest / f".hfget_{os.getpid()}"
    stage.mkdir(parents=True, exist_ok=True)
    try:
        sums_path = hf_hub_download(rid, f"{sub}/SHA256SUMS", repo_type="model", local_dir=str(stage))
        sums: dict[str, str] = {}
        for ln in Path(sums_path).read_text().splitlines():
            if not ln.strip():
                continue
            h, rel = ln.split(maxsplit=1)
            rel = rel.lstrip("*").strip()
            safe_rel(rel)
            if len(h) != 64:
                raise SystemExit(f"malformed SHA256SUMS line: {ln!r}")
            sums[rel] = h.lower()
        wanted = {r: h for r, h in sums.items() if not args.only or any(fnmatch.fnmatch(r, g) for g in args.only)}
        refused = [r for r in wanted if not ingress_ok(r)]
        if refused:
            raise SystemExit(f"refused (type not accepted): {refused[:5]}{' ...' if len(refused) > 5 else ''}")
        absent = [r for r in wanted if r not in remote]
        if absent:
            raise SystemExit(f"listed in SHA256SUMS but not in the repo: {absent[:5]}")
        unlisted = sorted(remote - set(sums) - {"SHA256SUMS"})
        if unlisted:
            print(f"[get] {len(unlisted)} file(s) in {sub}/ not in SHA256SUMS -- skipped: {unlisted[:5]}")

        token = get_token()
        tl = threading.local()
        lock = threading.Lock()
        tally = {"got": 0, "kept": 0, "bad": 0, "bytes": 0}
        t0 = time.time()

        def stalled(t_req, got):
            """A stream that has been open --stall-s seconds at under --min-kbps is dropped and retried on a fresh
            connection (2026-10-22: single HF CDN streams sometimes trickle at a few KB/s for many minutes)."""
            el = time.time() - t_req
            if el > args.stall_s and got / el < args.min_kbps * 1e3:
                raise IOError(f"stalled: {got} B in {el:.0f} s")

        def client():
            c = getattr(tl, "c", None)
            if c is None:
                c = tl.c = httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120, connect=30),
                                        headers={"Authorization": f"Bearer {token}"} if token else {})
            return c

        def present(rel, h):
            """True = the target already holds this file; None = a different file is there (refused); False = fetch."""
            target = dest / rel
            if target.exists() and sha256(target) == h:
                with lock:
                    tally["kept"] += 1
                return True
            if target.exists() and not args.overwrite:
                with lock:
                    tally["bad"] += 1
                print(f"BAD {rel}: a different file exists at {target} (use --overwrite)", flush=True)
                return None
            return False

        def finish(rel, h, part, n):
            if sha256(part) != h:
                return False
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(part), str(target))
            with lock:
                tally["got"] += 1
                tally["bytes"] += n
                done, rate = tally["got"] + tally["kept"], tally["bytes"] / max(1e-9, time.time() - t0)
            print(f"ok  {rel}  {n} B  [{done}/{len(wanted)}, {rate / 2**20:.1f} MiB/s]", flush=True)
            return True

        # Large files are fetched as byte ranges by several streams at once (2026-10-22: one ~300 MB decoder per stream
        # crawled at ~0.25 MB/s); each range lands at its offset of a preallocated .part file, and the whole file's
        # sha256 is checked against SHA256SUMS once its last range is in. A failed check refetches it as one stream.
        sizes = {}
        if args.range_mib > 0:
            for e in api.list_repo_tree(rid, path_in_repo=sub, recursive=True, repo_type="model"):
                if getattr(e, "size", None) is not None:
                    sizes[e.path[len(sub) + 1:]] = int(e.size)
        part_b = max(1, int(args.range_mib)) << 20
        remaining: dict[str, int] = {}
        failed: set[str] = set()

        def fetch_range(item):
            rel, h, start, end = item
            part = stage / (rel + ".part")
            url = hf_hub_url(rid, f"{sub}/{rel}", repo_type="model")
            ok = False
            for attempt in range(8):
                try:
                    pos = start
                    t_req = time.time()
                    with client().stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as resp:
                        if resp.status_code != 206:
                            raise IOError(f"HTTP {resp.status_code} to a range request")
                        fd = os.open(part, os.O_WRONLY)
                        try:
                            for ch in resp.iter_bytes(1 << 16):
                                if pos + len(ch) > end + 1:
                                    raise IOError("server sent more than the range")
                                os.pwrite(fd, ch, pos)
                                pos += len(ch)
                                stalled(t_req, pos - start)
                        finally:
                            os.close(fd)
                    if pos != end + 1:
                        raise IOError(f"short range {pos - start} of {end + 1 - start} B")
                    ok = True
                    break
                except Exception as e:      # noqa: BLE001 -- any failure: fresh client, back off, retry
                    tl.c = None
                    if attempt == 7:
                        print(f"range {rel} {start}-{end} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    else:
                        time.sleep(5 * (attempt + 1))
            with lock:
                if not ok:
                    failed.add(rel)
                remaining[rel] -= 1
                last = remaining[rel] == 0
            if not last:
                return
            if rel not in failed and finish(rel, h, part, sizes[rel]):
                return
            print(f"    {rel}: ranged fetch did not check out -- refetching as one stream", flush=True)
            fetch((rel, h), skip_check=True)

        def fetch(item, skip_check=False):
            rel, h = item
            if not skip_check:
                st = present(rel, h)
                if st is not False:
                    return
            target = dest / rel
            part = stage / (rel + ".part")
            part.parent.mkdir(parents=True, exist_ok=True)
            url = hf_hub_url(rid, f"{sub}/{rel}", repo_type="model")
            for attempt in range(6):
                try:
                    hh, n = hashlib.sha256(), 0
                    t_req = time.time()
                    with client().stream("GET", url) as resp:
                        resp.raise_for_status()
                        with open(part, "wb") as f:
                            for ch in resp.iter_bytes(1 << 16):
                                f.write(ch)
                                hh.update(ch)
                                n += len(ch)
                                stalled(t_req, n)
                    if hh.hexdigest() != h:
                        raise IOError("sha256 mismatch")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(part), str(target))
                    with lock:
                        tally["got"] += 1
                        tally["bytes"] += n
                        done, rate = tally["got"] + tally["kept"], tally["bytes"] / max(1e-9, time.time() - t0)
                    print(f"ok  {rel}  {n} B  [{done}/{len(wanted)}, {rate / 2**20:.1f} MiB/s]", flush=True)
                    return
                except Exception as e:      # noqa: BLE001 -- any failure: fresh client, back off, retry
                    tl.c = None
                    if attempt == 5:
                        with lock:
                            tally["bad"] += 1
                        print(f"BAD {rel}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    else:
                        time.sleep(5 * (attempt + 1))

        whole, ranges = [], []
        for rel, h in sorted(wanted.items(), key=lambda kv: (-sizes.get(kv[0], 0), kv[0])):   # largest first
            if present(rel, h) is not False:
                continue
            size = sizes.get(rel, 0)
            if args.range_mib > 0 and size >= 2 * part_b:
                part = stage / (rel + ".part")
                part.parent.mkdir(parents=True, exist_ok=True)
                with open(part, "wb") as f:
                    f.truncate(size)
                cuts = list(range(0, size, part_b))
                remaining[rel] = len(cuts)
                ranges += [(rel, h, s, min(s + part_b, size) - 1) for s in cuts]
            else:
                whole.append((rel, h))
        if ranges:
            print(f"[get] {len(remaining)} large file(s) as {len(ranges)} ranges of {args.range_mib} MiB, "
                  f"{len(whole)} file(s) whole, {int(args.workers)} streams", flush=True)
        with ThreadPoolExecutor(max(1, int(args.workers))) as ex:
            futs = [ex.submit(fetch_range, it) for it in ranges] + [ex.submit(fetch, it, True) for it in whole]
            for fu in futs:
                fu.result()
        if args.extract and not tally["bad"]:
            for rel in sorted(wanted):
                if rel.lower().endswith(ARCHIVE_SUFFIXES):
                    target = dest / rel
                    out = target.parent / Path(rel).name.split(".tar")[0].removesuffix(".tgz")
                    print(f"    unpacked {extract_checked(target, out)} file(s) from {rel} -> {out}", flush=True)
        el = time.time() - t0
        print(f"[get] {rid} {sub}/ -> {dest}: {tally['got']} fetched ({tally['bytes'] / 2**30:.2f} GiB in {el:.0f} s, "
              f"{tally['bytes'] / max(1e-9, el) / 2**20:.1f} MiB/s), {tally['kept']} already present, {tally['bad']} bad"
              f"{f' ({len(sums) - len(wanted)} not selected)' if args.only else ''}")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    sys.exit(1 if tally["bad"] else 0)


def cmd_rm(api: HfApi, args) -> None:
    rid = repo_id(api, args)
    api.delete_folder(args.subdir.strip("/"), repo_id=rid, repo_type="model",
                      commit_message=f"{args.subdir}: received and checked, removed")
    print(f"removed {rid} {args.subdir}/")


def cmd_purge(api: HfApi, args) -> None:
    """Free the private quota held by deleted handoffs (user 2026-10-26 ~21:2x KST, asked first: irreversible).
    Permanently deletes every LFS object the current HEAD does not reference, then squashes the history to one commit;
    files at HEAD are kept. Refused on a non-private repo."""
    rid = repo_id(api, args)
    if not api.repo_info(rid, repo_type="model").private:
        sys.exit(f"refusing: {rid} is not private")
    head = {f.lfs.sha256 for f in api.list_repo_tree(rid, recursive=True, repo_type="model")
            if getattr(f, "lfs", None)}
    stale = [f for f in api.list_lfs_files(rid, repo_type="model") if f.file_oid not in head]
    gib = sum(f.size for f in stale) / 1024 ** 3
    print(f"{rid}: {len(stale)} unreferenced LFS objects, {gib:.1f} GiB (HEAD references {len(head)})")
    if args.dry_run:
        return
    if stale:
        api.permanently_delete_lfs_files(rid, stale, repo_type="model")
    api.super_squash_history(rid, repo_type="model", commit_message="squash: deleted handoffs purged")
    print(f"purged {gib:.1f} GiB, history squashed; HEAD files unchanged")


def own_dataset(api: HfApi, name: str, kind: str = "dataset") -> str:
    user = api.whoami()["name"]
    rid = name if "/" in name else f"{user}/{name}"
    if rid.split("/")[0] != user:
        sys.exit(f"refusing: {rid} is not a {kind} repo of the token user {user}")
    return rid


def cmd_datasets(api: HfApi, args) -> None:
    """The token user's dataset repos with their file count and size (this tool itself writes model repos only)."""
    for d in api.list_datasets(author=api.whoami()["name"]):
        try:
            sizes = [f.size for f in api.list_repo_tree(d.id, recursive=True, repo_type="dataset")
                     if getattr(f, "size", None) is not None]
            what = f"{len(sizes)} files, {sum(sizes) / 2 ** 30:.2f} GiB"
        except Exception as e:                  # a disabled or half-deleted repo the listing still shows
            what = f"tree unreadable ({type(e).__name__})"
        mod = f"{d.last_modified:%Y-%m-%d}" if d.last_modified else "?"
        print(f"{d.id}  private={d.private}  modified {mod}  {what}")


def dataset_listed(api: HfApi, rid: str) -> bool:
    return any(d.id == rid for d in api.list_datasets(author=rid.split("/")[0], search=rid.split("/")[1]))


def cmd_rm_dataset(api: HfApi, args) -> None:
    """Delete whole dataset repos of the token user, named exactly (user 2026-11-14: the six earlier transfer-round repos,
    gone by 11/01 but still listed on the profile, their pages 404). A listed repo the Hub no longer has is recreated
    empty and private, then deleted, which drops the stale listing. Irreversible; --dry-run prints the state only."""
    import time
    for name in args.names:
        rid = own_dataset(api, name)
        exists, shown = api.repo_exists(rid, repo_type="dataset"), dataset_listed(api, rid)
        print(f"{rid}: repo {'exists' if exists else 'not found (404)'}, {'listed' if shown else 'not listed'}")
        if args.dry_run or not (exists or shown):
            continue
        if not exists:
            api.create_repo(rid, repo_type="dataset", private=True)
        api.delete_repo(rid, repo_type="dataset")
        for _ in range(12):                                 # the listing follows a delete within seconds
            if not dataset_listed(api, rid):
                break
            time.sleep(5)
        print(f"  -> repo {'STILL THERE' if api.repo_exists(rid, repo_type='dataset') else 'gone'}, "
              f"{'STILL LISTED' if dataset_listed(api, rid) else 'not listed'}")


def cmd_rm_repo(api: HfApi, args) -> None:
    """Delete whole model repos of the token user, named exactly (user 2026-11-16: wooohyeooon/Cube and Cube-VL, uploaded
    again as clean releases by put --message). Irreversible; --dry-run prints the state only."""
    for name in args.names:
        rid = own_dataset(api, name, kind="model")
        exists = api.repo_exists(rid, repo_type="model")
        print(f"{rid}: repo {'exists' if exists else 'not found (404)'}")
        if args.dry_run or not exists:
            continue
        api.delete_repo(rid, repo_type="model")
        print(f"  -> repo {'STILL THERE' if api.repo_exists(rid, repo_type='model') else 'gone'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default="")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("whoami")
    p = sp.add_parser("put"); p.add_argument("subdir"); p.add_argument("files", nargs="+")
    p.add_argument("--max-gib", type=float, default=MAX_BYTES / 2 ** 30,
                   help="per-file size cap for this call (default 2; a release whose one tensor exceeds it, 11/13)")
    p.add_argument("--message", default="",
                   help="a release: the files and SHA256SUMS in one commit with this message (default: two commits)")
    p.add_argument("--no-sums", action="store_true",
                   help="with --message: no SHA256SUMS (a model release; the Hub shows each file's sha256)")
    p = sp.add_parser("ls"); p.add_argument("subdir", nargs="?", default="")
    p = sp.add_parser("rm"); p.add_argument("subdir")
    p = sp.add_parser("purge"); p.add_argument("--dry-run", action="store_true")
    sp.add_parser("datasets")
    p = sp.add_parser("rm-dataset"); p.add_argument("names", nargs="+"); p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("rm-repo"); p.add_argument("names", nargs="+"); p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("get"); p.add_argument("subdir"); p.add_argument("dest")
    p.add_argument("--only", nargs="*", default=[], help="fnmatch patterns on the relative paths")
    p.add_argument("--extract", action="store_true", help="unpack .tar.gz / .tgz after checking every member")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--workers", type=int, default=48, help="parallel HTTP streams")
    p.add_argument("--stall-s", type=float, default=60, help="seconds before the stall check starts on a stream")
    p.add_argument("--min-kbps", type=float, default=32, help="streams slower than this (KB/s) after --stall-s are retried")
    p.add_argument("--range-mib", type=int, default=8,
                   help="files of at least twice this size are fetched as byte ranges of this size in parallel (0 = off)")
    args = ap.parse_args()
    api = HfApi()
    {"whoami": cmd_whoami, "put": cmd_put, "ls": cmd_ls, "rm": cmd_rm, "get": cmd_get, "purge": cmd_purge,
     "datasets": cmd_datasets, "rm-dataset": cmd_rm_dataset, "rm-repo": cmd_rm_repo}[args.cmd](api, args)


if __name__ == "__main__":
    main()
