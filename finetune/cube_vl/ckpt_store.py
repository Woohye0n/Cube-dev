"""Checkpoint writes that do not end the run when the output file system is full (torch.save into a full GPFS fails
with "basic_ios::clear: iostream error" or "unexpected pos ... vs ...").

write_checkpoint() saves to <output>/<name> as before (tmp + rename). When that directory lacks the room (free space plus a
stale <name>.tmp below the file's last size + 2 %) or the write fails anyway (GPFS short write: RuntimeError; ENOSPC:
OSError), the partial .tmp is removed and the checkpoint goes to FALLBACK_ROOT/<output's name>/<name> on the local /tmp.
/tmp does not survive a container rebuild, so restore_fallback() (train.py calls it after every checkpoint written to
<output>) moves the files back once <output> has room, oldest first (copy to <name>.tmp + rename, the old mtime kept), and
drops a fallback copy that <output> already holds newer. A --resume reads the newer latest.pt of the two (resolve_latest).
The run's other writes there do not end it either: append_line (train_log.jsonl) and write_text (info.json) fall back the
same way; restore_fallback moves only the .pt files (lines written to the fallback train_log.jsonl stay there).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch

FALLBACK_ROOT = Path(os.environ.get("CUBE_CKPT_FALLBACK", "/tmp/cube_ckpt_fallback"))
MARGIN = 1.02


def fallback_dir(output: Path) -> Path:
    return FALLBACK_ROOT / Path(output).name


def resolve_latest(output: Path, name: str = "latest.pt") -> Path:
    """The newer (mtime) of <output>/<name> and its fallback copy; <output>/<name> when neither exists."""
    found = [p for p in (Path(output) / name, fallback_dir(output) / name) if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else Path(output) / name


def _free(d: Path, tmp: Path) -> int:
    """Bytes a write of tmp can use in d: the free space plus the stale tmp it truncates."""
    return shutil.disk_usage(d).free + (tmp.stat().st_size if tmp.is_file() else 0)


def _unlink(p: Path) -> None:
    try:
        p.unlink()
    except OSError:
        pass


def write_checkpoint(blob, output: Path, name: str, log=print) -> Path:
    """torch.save(blob) as <output>/<name>, or as the fallback copy when <output> has no room; the path written."""
    output, fb = Path(output), fallback_dir(output)
    hint = max((p.stat().st_size for p in (output / name, fb / name) if p.is_file()), default=0)
    for d in (output, fb):
        tmp = d / (name + ".tmp")
        if d == output and hint and _free(d, tmp) < hint * MARGIN:
            log(f"[save] {name}: {d} has {_free(d, tmp) / 2**30:.1f} GiB for ~{hint / 2**30:.1f} GiB -> {fb}")
            continue
        try:
            d.mkdir(parents=True, exist_ok=True)
            torch.save(blob, tmp)
            os.replace(tmp, d / name)
        except (OSError, RuntimeError) as exc:
            _unlink(tmp)
            if d == fb:
                raise
            log(f"[save] {name}: writing into {d} failed ({type(exc).__name__}: {str(exc)[:160]}) -> {fb}")
            continue
        if d == output:
            _unlink(fb / name)                                   # an older fallback copy of this name
        return d / name
    raise AssertionError("unreachable")


def append_line(output: Path, name: str, line: str) -> Path | None:
    """Append one line to <output>/<name>, or to its fallback copy while <output> cannot take it (the run's
    train_log.jsonl, whose failed append would end the run too); None when neither can. A short write is cut back, no half line."""
    data = line.encode()
    for d in (Path(output), fallback_dir(output)):
        try:
            d.mkdir(parents=True, exist_ok=True)
            fd = os.open(d / name, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        except OSError:
            continue
        try:
            size = os.fstat(fd).st_size
            try:
                if os.write(fd, data) == len(data):
                    return d / name
            except OSError:
                pass
            try:
                os.ftruncate(fd, size)
            except OSError:
                pass
        finally:
            os.close(fd)
    return None


def write_text(output: Path, name: str, text: str) -> Path | None:
    """<output>/<name> by tmp + rename (a failed write leaves the old file whole), or its fallback copy; None if neither."""
    for d in (Path(output), fallback_dir(output)):
        tmp = d / (name + ".tmp")
        try:
            d.mkdir(parents=True, exist_ok=True)
            tmp.write_text(text)
            os.replace(tmp, d / name)
            return d / name
        except OSError:
            _unlink(tmp)
    return None


def restore_fallback(output: Path, log=print) -> None:
    """Move the fallback's checkpoints back into <output> while it has room, oldest first."""
    output, fb = Path(output), fallback_dir(output)
    if not fb.is_dir():
        return
    for src in sorted(fb.glob("*.pt"), key=lambda p: p.stat().st_mtime):
        dst, tmp = output / src.name, output / (src.name + ".tmp")
        st = src.stat()
        if dst.is_file() and dst.stat().st_mtime >= st.st_mtime:
            _unlink(src)
            log(f"[save] {src} dropped: {dst} is newer")
            continue
        if _free(output, tmp) < st.st_size * MARGIN:
            log(f"[save] {src} stays in the fallback: {output} has {_free(output, tmp) / 2**30:.1f} GiB for "
                f"{st.st_size / 2**30:.1f} GiB")
            return
        try:
            shutil.copyfile(src, tmp)
            os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))    # its age, for resolve_latest
            os.replace(tmp, dst)
        except OSError as exc:
            _unlink(tmp)
            log(f"[save] moving {src} back failed ({type(exc).__name__}: {exc}); it stays there")
            return
        _unlink(src)
        log(f"[save] {src.name} moved back from {fb} to {output}")
