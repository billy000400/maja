#!/bin/bash
# Exits on the FIRST interesting event, so the calling session gets one
# notification. Read-only: it only ever runs `kubectl get`.
#   - the vanilla arm leaves Pending (gets a nodeName)
#   - the pairwise arm stops Running (node fault, OOM, completion)
#   - either Job's .status.failed climbs toward backoffLimit 20
NS=ucsd-maad
P=gluino-job-train-ak4-run3-presel-500-2500-pairwise
V=gluino-job-train-ak4-run3-presel-500-2500-vanilla
pod_node() { kubectl get pods -n $NS -l job-name=$1 -o jsonpath='{.items[0].spec.nodeName}' 2>/dev/null; }
pod_phase() { kubectl get pods -n $NS -l job-name=$1 -o jsonpath='{.items[0].status.phase}' 2>/dev/null; }
job_failed() { kubectl get job -n $NS $1 -o jsonpath='{.status.failed}' 2>/dev/null; }

P_WAS=$(pod_phase $P)
V_WAS=$(pod_node $V)   # baseline: only a CHANGE from this is an event
for i in $(seq 1 480); do          # 480 x 60 s = 8 h
  VN=$(pod_node $V)
  if [ -n "$VN" ] && [ "$VN" != "$V_WAS" ]; then
    echo "VANILLA SCHEDULED on $VN  ($(date '+%Y-%m-%d %H:%M:%S %Z'))"
    exit 0
  fi
  PP=$(pod_phase $P)
  if [ "$P_WAS" = "Running" ] && [ -n "$PP" ] && [ "$PP" != "Running" ]; then
    echo "PAIRWISE left Running: $P_WAS -> $PP  ($(date '+%Y-%m-%d %H:%M:%S %Z'))"
    exit 0
  fi
  [ -n "$PP" ] && P_WAS=$PP
  for J in $P $V; do
    F=$(job_failed $J)
    if [ -n "$F" ] && [ "$F" -ge 12 ] 2>/dev/null; then
      echo "$J has $F failed pods of backoffLimit 20  ($(date '+%Y-%m-%d %H:%M:%S %Z'))"
      exit 0
    fi
  done
  sleep 60
done
echo "8 h elapsed with no event; re-arm if still needed  ($(date '+%Y-%m-%d %H:%M:%S %Z'))"
