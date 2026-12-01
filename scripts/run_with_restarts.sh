#!/usr/bin/env bash
# Run a training launcher and relaunch it after a crash, so it resumes from its own latest.pt.
#
#   RUN_NAME=... WANDB_RUN_ID=... LOG=logs/<run>.log \
#     setsid nohup bash scripts/run_with_restarts.sh run_jepa_v4.sh > logs/<run>.restarts.log 2>&1 &
#
# Meant for launchers that resume from checkpoints/<RUN_NAME>/latest.pt when it exists
# (run_jepa_v4.sh does), so each relaunch continues from the last checkpoint. Keep WANDB_RUN_ID
# set so every relaunch writes into the same W&B run.
#
#   exit 0 from the launcher   training finished -> stop
#   death within MIN_UPTIME_S  a bug or a broken setup, not a transient -> stop instead of looping
#   more than MAX_RESTARTS     stop
#
# Written after the JEPA v4.1 run died at step 20000 on a hung validation DataLoader at 19:45 KST
# and sat dead until someone noticed four hours later (2026-10-08).
#
# Do not edit the launcher while this wrapper runs: every relaunch re-reads it from disk.
set -u
LAUNCHER="${1:?usage: run_with_restarts.sh <launcher.sh> [args]}"
shift
MAX_RESTARTS="${MAX_RESTARTS:-5}"
MIN_UPTIME_S="${MIN_UPTIME_S:-1800}"
LOG="${LOG:?set LOG=<path> for the launcher output}"
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1   # the repository root
say() { echo "[restarts $(TZ=Asia/Seoul date '+%F %T KST')] $*"; }

n=0
while :; do
  t0=$(date +%s)
  say "launch #$n: bash $LAUNCHER $* (output appended to $LOG)"
  bash "$LAUNCHER" "$@" >> "$LOG" 2>&1
  rc=$?
  up=$(( $(date +%s) - t0 ))
  if [ "$rc" -eq 0 ]; then
    say "launcher exited 0 after ${up}s -- done"
    exit 0
  fi
  say "launcher exited $rc after ${up}s; last error line: $(tr '\r' '\n' < "$LOG" | grep -E 'Error|error:' | tail -1 | cut -c1-200)"
  if [ "$up" -lt "$MIN_UPTIME_S" ]; then
    say "died within ${MIN_UPTIME_S}s of launch -- not restarting"
    exit "$rc"
  fi
  n=$((n + 1))
  if [ "$n" -gt "$MAX_RESTARTS" ]; then
    say "used all ${MAX_RESTARTS} restarts -- giving up"
    exit "$rc"
  fi
  sleep 120   # let the dead job's processes release the GPUs before the launcher frees them
done
