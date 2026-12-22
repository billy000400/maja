#!/bin/bash
# Watch one arm of the gluino SPANet training for its WHOLE life.
#
#   ./watch_training.sh pairwise      # the main run
#   ./watch_training.sh vanilla       # the no-pairwise control
#
# Why this exists: attempt 2 died 2h44m in from a node GPU fault and went
# unnoticed overnight, because the first version of this script stopped
# watching after the 15-minute dataset-load window. It now polls to the end.
# Both jobs carry backoffLimit 6 and resume from the newest last.ckpt, so a
# RESTARTS bump is the self-healing working, not a failure -- this reports it
# and keeps watching.
set -u
ARM=${1:?usage: watch_training.sh pairwise|vanilla}
case "$ARM" in
  pairwise|vanilla) ;;
  *) echo "arm must be 'pairwise' or 'vanilla'"; exit 2 ;;
esac
JOB=gluino-job-train-ak4-run3-presel-500-2500-$ARM
RUN=ak4_qcd_gluino_run3_presel_500_2500_$ARM
LABEL=$(echo "$ARM" | tr '[:lower:]' '[:upper:]')
POLL=${2:-120}

node_health() {
  n=${1:-}; [ -z "$n" ] && return
  echo "--- node $n ---"
  kubectl get nodes -o jsonpath='{range .items[?(@.metadata.name=="'"$n"'")]}unschedulable={.spec.unschedulable} allocGPU={.status.allocatable.nvidia\.com/gpu} capGPU={.status.capacity.nvidia\.com/gpu}{"\n"}{range .status.conditions[?(@.status=="True")]}  TRUE {.type}={.reason} at {.lastTransitionTime}{"\n"}{end}{end}' 2>&1
  kubectl get nodes --show-labels 2>&1 | grep -F "$n" | tr ',' '\n' | grep -q 'nvidia.com/gpu.product=' \
    && echo "  gpu.product: present" \
    || echo "  gpu.product: MISSING -- GPU feature discovery is down, node self-excludes"
}
# Billy wants validation_average_jet_accuracy in every status report. It is
# written into the checkpoint FILENAMES, so there is no need to parse
# tfevents -- just list them newest first. Needs a pod that mounts /maad-vol,
# so it is silent while the pod is Pending.
ckpt_progress() {
  p=${1:-}
  echo "--- $RUN: epoch / val_avg_jet_acc (newest first) ---"
  if [ -z "$p" ]; then echo "  (no running pod to read /maad-vol from)"; return; fi
  kubectl exec "$p" -- bash -c \
    "ls -t /maad-vol/logs/$RUN/version_*/checkpoints/epoch=*.ckpt 2>/dev/null | head -6" 2>/dev/null \
    | /usr/bin/sed -E 's|.*/version_([0-9]+)/checkpoints/epoch=([0-9]+)-step=([0-9]+)-validation_average_jet_accuracy=([0-9.]+)\.ckpt|  v\1  epoch \2  step \3  val_avg_jet_acc \4|' \
    || echo "  (could not read checkpoints)"
}
snapshot() {
  p=$1
  kubectl top pod "$p" 2>&1 | tail -n +2
  kubectl exec "$p" -- nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>&1
  kubectl logs "$p" --tail=3 2>&1 | grep -E "Epoch|RESUMING" || true
  ckpt_progress "$p"
}
report_dead() {
  echo "=== $LABEL JOB IS DEAD at $(date '+%F %H:%M:%S %Z') (backoffLimit exhausted) ==="
  kubectl get job $JOB -o jsonpath='{range .status.conditions[*]}{.type}={.status} {.reason}: {.message}{"\n"}{end}' 2>&1
  kubectl get pod -l job-name=$JOB -o jsonpath='{range .items[*]}{.metadata.name} node={.spec.nodeName} phase={.status.phase}{"\n"}{range .status.containerStatuses[*]}  reason={.state.terminated.reason} exit={.state.terminated.exitCode} finished={.state.terminated.finishedAt}{"\n"}{end}{end}' 2>&1
  node_health "${1:-}"
  # the pod is gone, so this is the last reading taken while it still ran
  echo "--- last known progress ---"
  echo "${LAST_CKPT:-  (none recorded)}"
  echo "--- last 40 log lines ---"; kubectl logs -l job-name=$JOB --tail=40 2>&1
  exit 0
}

echo "=== watching $LABEL ($JOB) from $(date '+%F %H:%M:%S %Z') ==="
fails=0; lastphase=""; lastnode=""; restarts=0
LAST_CKPT=""; ticks=0
# how many polls between progress reports -- an epoch is ~42 min, so report
# roughly every half hour and the log keeps a readable accuracy history
PROGRESS_EVERY=$(( 1800 / POLL )); [ $PROGRESS_EVERY -lt 1 ] && PROGRESS_EVERY=1
while :; do
  jstat=$(kubectl get job $JOB -o jsonpath='{.status.failed} {.status.succeeded}' 2>&1)
  if [ $? -ne 0 ]; then
    fails=$((fails+1)); echo "kubectl error ($fails): $jstat"
    [ $fails -ge 15 ] && { echo "ABORT: kubectl unreachable"; exit 1; }
    sleep $POLL; continue
  fi
  fails=0
  # job-level verdict first
  if kubectl get job $JOB -o jsonpath='{.status.conditions[*].type}' 2>/dev/null | grep -q Failed; then
    report_dead "$lastnode"
  fi
  if kubectl get job $JOB -o jsonpath='{.status.conditions[*].type}' 2>/dev/null | grep -q Complete; then
    echo "=== $LABEL FINISHED at $(date '+%F %H:%M:%S %Z') ==="
    kubectl logs -l job-name=$JOB --tail=20 2>&1; exit 0
  fi
  # NB: a Pending pod has no .spec.nodeName, so fields must be separated by a
  # literal delimiter -- with plain spaces awk would collapse the empty field
  # and hand us the pod name as the node.
  out=$(kubectl get pod -l job-name=$JOB --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].status.phase}|{.items[-1:].spec.nodeName}|{.items[-1:].metadata.name}' 2>/dev/null)
  phase=$(echo "$out"|cut -d'|' -f1); node=$(echo "$out"|cut -d'|' -f2); pod=$(echo "$out"|cut -d'|' -f3)
  nfail=$(kubectl get job $JOB -o jsonpath='{.status.failed}' 2>/dev/null); nfail=${nfail:-0}
  if [ "$nfail" != "$restarts" ]; then
    echo "--- $LABEL SELF-HEALED at $(date '+%F %H:%M:%S %Z'): pod failure #$nfail, now on ${node:-<pending>} (pod $pod) ---"
    node_health "$lastnode"
    echo "--- progress banked before the restart ---"
    echo "${LAST_CKPT:-  (none recorded)}"
    restarts=$nfail
  fi
  if [ "$phase" != "$lastphase" ]; then
    echo "[$(date '+%F %H:%M:%S')] $LABEL pod $pod -> $phase ${node:+on $node}"
    [ "$phase" = "Running" ] && { sleep 60; snapshot "$pod"; }
    lastphase=$phase
  fi
  # periodic accuracy report, and keep the newest reading for report_dead
  ticks=$((ticks+1))
  if [ "$phase" = "Running" ] && [ $((ticks % PROGRESS_EVERY)) -eq 0 ]; then
    LAST_CKPT=$(ckpt_progress "$pod")
    echo "[$(date '+%F %H:%M:%S')] $LABEL progress"
    echo "$LAST_CKPT"
  fi
  [ -n "$node" ] && lastnode=$node
  sleep $POLL
done
