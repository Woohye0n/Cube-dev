#!/usr/bin/env python3
"""tee for a training's stdout that a full disk does not end (user 05:1x KST 11/11: "저장공간이 가득차면 학습을 끊지 말고 일단 tmp에
저장되게 해줘"). Each line goes to stdout (errors ignored) and is appended to FILE, or to FALLBACK while FILE cannot take it (a
short write is cut back); it reads to EOF whatever fails, so the training never writes into a closed pipe. GNU tee stops once
all its outputs have failed: the Qwen3.5 SFT retry at 04:34 KST 11/11 died of that (train.log and the chain's .out both on a
full data-1, "Disk quota exceeded", python rc 120). Stdlib only, unbuffered writes.
    cmd 2>&1 | python3 scripts/tee_resilient.py FILE FALLBACK
"""
import os
import sys


def append(path: str, data: bytes) -> bool:
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    except OSError:
        return False
    try:
        size = os.fstat(fd).st_size
        try:
            if os.write(fd, data) == len(data):
                return True
        except OSError:
            pass
        try:
            os.ftruncate(fd, size)
        except OSError:
            pass
        return False
    finally:
        os.close(fd)


def main() -> None:
    path, fallback = sys.argv[1], sys.argv[2]
    try:
        os.makedirs(os.path.dirname(fallback) or ".", exist_ok=True)
    except OSError:
        pass
    for line in sys.stdin.buffer:
        try:
            os.write(1, line)
        except OSError:
            pass
        if not append(path, line):
            append(fallback, line)


if __name__ == "__main__":
    main()
