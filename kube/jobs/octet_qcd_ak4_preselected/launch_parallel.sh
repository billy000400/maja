#!/bin/bash
# launch_parallel.sh
# Mimic a Job's `parallelism: N` by launching N INDEPENDENT single-pod Jobs,
# each with a distinct name suffix (-0, -1, ...), then monitor them and restart
# any copy that stays stuck in the scheduler queue (unscheduled) longer than a
# threshold. Restart = delete + recreate the whole Job object, so the freshly
# resubmitted job regains your cluster's "newest job first" scheduling priority.
#
# Why per-job instead of deleting pending pods: the YAML has backoffLimit: 0, so
# deleting a *pod* counts as a failure and fails the whole Job. Deleting/recreating
# the Job object resets that counter cleanly.
#
# PREREQUISITE: set `parallelism: 1` in the YAML before running this.
#
# Usage: ./launch_parallel.sh <job.yaml> [count] [pending_threshold_s] [scan_interval_s]
#   count               number of parallel copies            (default 4)
#   pending_threshold_s restart a copy unscheduled this long (default 300 = 5 min)
#   scan_interval_s     seconds between scans                (default 30)
#
# Ctrl+C stops monitoring; the launched jobs keep running in the cluster.

set -uo pipefail

JOB_FILE_ARG="${1:-}"
COUNT="${2:-4}"
PENDING_THRESHOLD="${3:-300}"
SCAN_INTERVAL="${4:-30}"

if [ -z "$JOB_FILE_ARG" ] || [ ! -f "$JOB_FILE_ARG" ]; then
  echo "Usage: $0 <job.yaml> [count] [pending_threshold_s] [scan_interval_s]"
  exit 1
fi
JOB_FILE="$(cd "$(dirname "$JOB_FILE_ARG")" && pwd)/$(basename "$JOB_FILE_ARG")"

ORIG_NAME=$(kubectl apply -f "$JOB_FILE" --dry-run=client -o jsonpath='{.metadata.name}' 2>/dev/null)
if [ -z "$ORIG_NAME" ]; then
  echo "Error: could not parse .metadata.name from $JOB_FILE (valid Job YAML?)"
  exit 1
fi

PAR=$(kubectl apply -f "$JOB_FILE" --dry-run=client -o jsonpath='{.spec.parallelism}' 2>/dev/null)
if [ -n "$PAR" ] && [ "$PAR" != "1" ]; then
  echo "WARNING: .spec.parallelism is '$PAR', expected 1."
  echo "         Each of the $COUNT copies will itself spawn $PAR pods."
fi

# Render one YAML per copy by suffixing the (unique) job name everywhere it appears.
WORKDIR=$(mktemp -d)
trap 'rm -rf "$WORKDIR"' EXIT

JOB_NAMES=()
i=0
while [ "$i" -lt "$COUNT" ]; do
  NEW_NAME="${ORIG_NAME}-${i}"
  sed "s|${ORIG_NAME}|${NEW_NAME}|g" "$JOB_FILE" > "$WORKDIR/${NEW_NAME}.yaml"
  JOB_NAMES[$i]="$NEW_NAME"
  pending_since[$i]=0   # 0 = not currently counted as pending
  i=$((i + 1))
done

ts() { date '+%Y-%m-%d %H:%M:%S'; }

echo "Launching $COUNT copies of '$ORIG_NAME' (suffixes -0..-$((COUNT-1)))"
for idx in "${!JOB_NAMES[@]}"; do
  kubectl apply -f "$WORKDIR/${JOB_NAMES[$idx]}.yaml"
done
echo "---"
echo "Monitoring every ${SCAN_INTERVAL}s; restart a copy unscheduled > ${PENDING_THRESHOLD}s."
echo "Ctrl+C stops monitoring (jobs keep running)."
echo "---"

while true; do
  now=$(date +%s)
  all_terminal=1

  for idx in "${!JOB_NAMES[@]}"; do
    job="${JOB_NAMES[$idx]}"

    # Job object gone entirely -> recreate.
    if ! kubectl get job "$job" &>/dev/null; then
      echo "$(ts): [$job] job object missing -> creating."
      kubectl apply -f "$WORKDIR/${job}.yaml" >/dev/null
      pending_since[$idx]=$now
      all_terminal=0
      continue
    fi

    succeeded=$(kubectl get job "$job" -o jsonpath='{.status.succeeded}' 2>/dev/null)
    failed=$(kubectl get job "$job" -o jsonpath='{.status.failed}' 2>/dev/null)

    if [ "${succeeded:-0}" -gt 0 ] 2>/dev/null; then
      echo "$(ts): [$job] SUCCEEDED."
      pending_since[$idx]=0
      continue
    fi
    if [ "${failed:-0}" -gt 0 ] 2>/dev/null; then
      # Real failure (crash/OOM/preemption with backoffLimit 0). Not auto-restarted.
      echo "$(ts): [$job] FAILED (left as-is; not a pending restart)."
      pending_since[$idx]=0
      continue
    fi

    all_terminal=0

    # Inspect pods: phase + nodeName. nodeName set => scheduled (out of the queue).
    pods=$(kubectl get pods -l job-name="$job" \
      -o jsonpath='{range .items[*]}{.status.phase}{"|"}{.spec.nodeName}{"\n"}{end}' 2>/dev/null)

    running=0
    scheduled=0
    if [ -n "$pods" ]; then
      while IFS='|' read -r phase node; do
        [ -z "$phase" ] && continue
        [ "$phase" = "Running" ] && running=1
        [ -n "$node" ] && scheduled=1
      done <<< "$pods"
    fi

    if [ "$running" -eq 1 ]; then
      echo "$(ts): [$job] running."
      pending_since[$idx]=0
      continue
    fi
    if [ "$scheduled" -eq 1 ]; then
      echo "$(ts): [$job] scheduled, starting up (image pull / init) -- not counted as pending."
      pending_since[$idx]=0
      continue
    fi

    # Unscheduled (stuck in queue) or no pod yet -> accrue pending time.
    if [ "${pending_since[$idx]}" -eq 0 ]; then
      pending_since[$idx]=$now
    fi
    elapsed=$(( now - pending_since[$idx] ))

    if [ "$elapsed" -ge "$PENDING_THRESHOLD" ]; then
      echo "$(ts): [$job] pending ${elapsed}s (>= ${PENDING_THRESHOLD}s) -> restarting."
      kubectl delete job "$job" --wait=false &>/dev/null
      while kubectl get job "$job" &>/dev/null; do sleep 2; done
      kubectl apply -f "$WORKDIR/${job}.yaml" >/dev/null
      pending_since[$idx]=$(date +%s)
    else
      echo "$(ts): [$job] pending ${elapsed}s (< ${PENDING_THRESHOLD}s) -- waiting."
    fi
  done

  if [ "$all_terminal" -eq 1 ]; then
    echo "$(ts): all $COUNT copies terminal (succeeded/failed). Exiting."
    break
  fi
  sleep "$SCAN_INTERVAL"
done
