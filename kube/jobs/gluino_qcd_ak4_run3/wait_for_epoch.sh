#!/bin/bash
# Exits on the first thing worth waking a human for, so the calling session
# gets exactly one notification. Read-only: only `kubectl get` and an `ls`.
#
#   usage: ./wait_for_epoch.sh <target_epoch> [poll_seconds] [max_polls]
#
# Fires when BOTH arms have LOGGED <target_epoch> (a matched comparison is worth
# the extra ~1 h of waiting for the slower arm), or early if either arm stops
# running or starts burning its backoffLimit.
#
# 2026-12-25: progress is read from the tfevents scalar, NOT from the checkpoint
# directory. Lightning's ModelCheckpoint keeps only the top-k by accuracy, so
# "does epoch=N.ckpt exist" is false for any epoch that was not a top-k result
# -- and permanently false for an arm that plateaus, since nothing new ever
# makes the top-k. The first version of this script waited 11 h for an
# epoch=20 file that vanilla was never going to write.
TARGET=${1:-20}
POLL=${2:-300}
MAX=${3:-140}                       # 140 x 300 s = ~11.7 h
NS=ucsd-maad
P=gluino-job-train-ak4-run3-presel-500-2500-pairwise
V=gluino-job-train-ak4-run3-presel-500-2500-vanilla

pod_name()  { kubectl get pods -n $NS -l job-name=$1 -o jsonpath='{.items[0].metadata.name}' 2>/dev/null; }
pod_phase() { kubectl get pods -n $NS -l job-name=$1 -o jsonpath='{.items[0].status.phase}'   2>/dev/null; }
job_failed(){ kubectl get job  -n $NS $1 -o jsonpath='{.status.failed}' 2>/dev/null; }
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-2437}
# echoes "<last_logged_epoch> <accuracy>", or nothing
last_epoch() {
  local job=$1 run=$2 pod
  pod=$(pod_name "$job"); [ -z "$pod" ] && return 1
  kubectl exec -n $NS "$pod" -- python -I /maad-vol/logs/tb_last_epoch.py \
    "/maad-vol/logs/$run/version_2" "$STEPS_PER_EPOCH" 2>/dev/null
}
# 0 if the arm has logged $TARGET or later
has_epoch() {
  local e
  e=$(last_epoch "$1" "$2" | awk '{print $1}')
  [ -n "$e" ] && [ "$e" -ge "$TARGET" ] 2>/dev/null
}

for i in $(seq 1 "$MAX"); do
  for J in $P $V; do
    F=$(job_failed $J)
    if [ -n "$F" ] && [ "$F" -ge 12 ] 2>/dev/null; then
      echo "ALARM: $J has $F failed pods of backoffLimit 20  ($(date '+%F %T %Z'))"; exit 0
    fi
  done
  for J in $P $V; do
    PH=$(pod_phase $J)
    if [ -n "$PH" ] && [ "$PH" != "Running" ] && [ "$PH" != "Pending" ]; then
      echo "ALARM: $J pod is $PH  ($(date '+%F %T %Z'))"; exit 0
    fi
  done
  if has_epoch $P ak4_qcd_gluino_run3_presel_500_2500_pairwise \
  && has_epoch $V ak4_qcd_gluino_run3_presel_500_2500_vanilla; then
    echo "BOTH ARMS REACHED EPOCH $TARGET  ($(date '+%F %T %Z'))"; exit 0
  fi
  sleep "$POLL"
done
echo "gave up waiting for epoch $TARGET after $((MAX*POLL/3600)) h  ($(date '+%F %T %Z'))"
