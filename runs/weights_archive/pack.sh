#!/usr/bin/env bash
# One .tar.xz of the Cube / Cube-VL / Cube-RL / vanilla I-JEPA weights without optimizer states (user 2026-11-21: "옵티마이저
# 뺀 가중치 파일들만 모아서 최대압축률로 압축", then "그냥 빠르게 압축 해봐"): tar of stage/ (symlinks dereferenced) ->
# 64 chunks, each compressed by its own single-threaded xz with LZMA2 literal settings for 4-byte floats (preset 9e, lc=0,
# lp=2, pb=2: 15.2 % smaller on 256 MiB samples, plain -9e 9.4 %, zstd -22 7.3 %) -> every chunk decompressed and compared
# with its byte range of the tar -> chunks concatenated in order (one xz stream per chunk; xz -d and tar -xJf read the
# concatenation as one stream). Log: pack.log.
set -euo pipefail
W=/home/jovyan/data-1/woohyeon/Cube-repro/checkpoints/weights_archive_20261121
OUT=$W/cube_weights_20261121.tar.xz
P=64
cd "$W"
echo $$ > pack.pid
say() { echo "$(TZ=Asia/Seoul date '+%F %T KST') $*" | tee -a pack.log; }
say "start (PID $$)"
tar -chf all.tar -C stage cube cube_vl cube_rl vanilla_ijepa
SIZE=$(stat -c %s all.tar)
MIB=$((1024 * 1024))
CH=$(( ( (SIZE + P - 1) / P + MIB - 1) / MIB * MIB ))
N=$(( (SIZE + CH - 1) / CH ))
say "tar: $SIZE bytes; $N chunks of $CH bytes"
tar -tvf all.tar | tee -a pack.log
mkdir -p parts
export CH
seq 0 $((N - 1)) | xargs -P "$P" -I{} bash -c 'f=$(printf "parts/%04d.xz" {}); tail -c +$(({} * CH + 1)) all.tar | head -c "$CH" | xz -T1 -c --lzma2=preset=9e,lc=0,lp=2,pb=2 > "$f.tmp" && mv "$f.tmp" "$f"'
say "compressed: $(du -cb parts/*.xz | tail -1 | cut -f1) bytes"
seq 0 $((N - 1)) | xargs -P "$P" -I{} bash -c 'cmp <(xz -dc "$(printf "parts/%04d.xz" {})") <(tail -c +$(({} * CH + 1)) all.tar | head -c "$CH")'
say "verified: every chunk decompresses to its tar range"
cat parts/*.xz > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
xz -l "$OUT" | tee -a pack.log
say "sha256 $(sha256sum "$OUT" | cut -d' ' -f1)"
rm -f "$W/all.tar"
rm -rf "$W/parts" "$W/test"
say "done: $OUT ($(stat -c %s "$OUT") bytes)"
