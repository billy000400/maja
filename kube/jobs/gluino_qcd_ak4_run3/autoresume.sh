#!/bin/bash
# Re-launch a training Job that Kubernetes has given up on, so the run continues
# from its newest checkpoint.  Billy, 2026-12-25: "如果训练被打断就重新launch训练
# 从最新的checkpoint继续训练".
#
#   usage: ./autoresume.sh [poll_seconds] [max_polls]
#
# WHAT THE CLUSTER ALREADY DOES, so this script must not duplicate it:
# `restartPolicy: Never` + `backoffLimit: 20` means a pod that dies is replaced
# by the Job controller, up to 20 times, and the container's own command re-picks
# the newest last.ckpt across version_* by mtime.  Single pod deaths -- the ~2.5 h
# MTBF of consumer RTX 3090, a node wedging -- are therefore already handled.
#
# WHAT IT DOES NOT DO, which is the whole point of this script:
#   - once the 20 retries are spent the Job goes Failed/BackoffLimitExceeded and
#     stays dead forever.  That is how a run was lost before.
#   - a Job deleted outright (by a person, by a cluster sweep) never comes back.
#   - a Job left with no active pod and no Failed condition is wedged, not retrying.
#
# It never edits a yaml and never touches anything but these two Jobs by exact
# name.  Re-applying is delete + apply because a live Job's spec.template is
# immutable; the yaml's own `-cf $(ls -t .../last.ckpt | head -1)` is what makes
# the new pod resume rather than restart.
POLL=${1:-120}
MAX=${2:-1440}                      # 1440 x 120 s = 48 h
NS=ucsd-maad
DIR="$(cd "$(dirname "$0")" && pwd)"
MAX_RELAUNCH=8                      # per arm, over the life of this watcher
MIN_GAP=900                         # seconds between relaunches of one arm
STUCK_POLLS=8                       # active=0 with no Failed condition this long = wedged

ARMS="pairwise vanilla"
# /bin/bash on macOS is 3.2, which has no associative arrays -- `declare -A` is
# not an error there, it is silently ignored, and every `COUNT[$arm]` then
# collides at index 0. Per-arm state is kept in mangled scalars instead.
setv() { eval "$1_$2=\$3"; }                 # setv COUNT pairwise 3
getv() { eval "printf '%s' \"\${$1_$2:-0}\""; }   # getv COUNT pairwise
for a in $ARMS; do
  setv COUNT "$a" 0; setv LAST "$a" 0; setv ZERO "$a" 0; setv PENDING_CHECK "$a" 0
done

log() { echo "$(date '+%F %T %Z')  $*"; }

job_name() { echo "gluino-job-train-ak4-run3-presel-500-2500-$1"; }
yaml()     { echo "$DIR/train_presel_500_2500_$1.yaml"; }

relaunch() {
  local arm=$1 why=$2 J now n last
  J=$(job_name "$arm"); now=$(date +%s)
  n=$(getv COUNT "$arm"); last=$(getv LAST "$arm")
  if [ "$n" -ge "$MAX_RELAUNCH" ]; then
    log "REFUSING to relaunch $arm ($why): already relaunched $n times."
    log "    Something is wrong that restarting does not fix. Left alone for a human."
    return 1
  fi
  if [ $(( now - last )) -lt $MIN_GAP ]; then
    log "HOLDING off on $arm ($why): last relaunch was $(( now - last ))s ago, min gap ${MIN_GAP}s."
    return 1
  fi
  log "RELAUNCHING $arm -- $why"
  kubectl delete job -n $NS "$J" --ignore-not-found=true 2>&1 | /usr/bin/sed 's/^/    /'
  sleep 15                          # let the old pod release its GPUs before the new one lands
  if kubectl apply -f "$(yaml "$arm")" 2>&1 | /usr/bin/sed 's/^/    /'; then
    setv COUNT "$arm" $(( n + 1 )); setv LAST "$arm" "$now"
    setv PENDING_CHECK "$arm" 1; setv ZERO "$arm" 0
    log "    relaunch $(( n + 1 ))/$MAX_RELAUNCH of $arm submitted"
  else
    log "    APPLY FAILED for $arm -- leaving it alone"
  fi
}

# After a relaunch, confirm from the pod's own log which checkpoint it resumed from.
confirm_resume() {
  local arm=$1 J P line
  J=$(job_name "$arm")
  P=$(kubectl get pods -n $NS -l job-name="$J" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
  [ -z "$P" ] && return
  line=$(kubectl logs -n $NS "$P" 2>/dev/null | grep -m1 '^RESUMING FROM')
  [ -z "$line" ] && return
  log "$arm resumed: $line"
  setv PENDING_CHECK "$arm" 0
}

log "autoresume armed: $ARMS, poll ${POLL}s, up to $(( MAX * POLL / 3600 )) h,"
log "    at most $MAX_RELAUNCH relaunches per arm, >= ${MIN_GAP}s apart."

for i in $(seq 1 "$MAX"); do
  for arm in $ARMS; do
    J=$(job_name "$arm")
    JSON=$(kubectl get job -n $NS "$J" -o json 2>/dev/null)
    if [ -z "$JSON" ]; then
      relaunch "$arm" "the Job is gone"
      continue
    fi
    FAILED_COND=$(echo "$JSON" | python3 -I -c 'import json,sys
j=json.load(sys.stdin)
cs=j.get("status",{}).get("conditions",[]) or []
for c in cs:
    if c.get("type")=="Failed" and c.get("status")=="True":
        print(c.get("reason","Failed")); break' 2>/dev/null)
    ACTIVE=$(echo "$JSON" | python3 -I -c 'import json,sys;print(json.load(sys.stdin).get("status",{}).get("active",0))' 2>/dev/null)
    COMPLETE=$(echo "$JSON" | python3 -I -c 'import json,sys
j=json.load(sys.stdin)
for c in (j.get("status",{}).get("conditions",[]) or []):
    if c.get("type")=="Complete" and c.get("status")=="True": print("yes"); break' 2>/dev/null)

    if [ -n "$COMPLETE" ]; then
      log "$arm is Complete -- training finished, nothing to resume"
      continue
    fi
    if [ -n "$FAILED_COND" ]; then
      relaunch "$arm" "Job condition Failed/$FAILED_COND"
      continue
    fi
    if [ "$ACTIVE" = "0" ]; then
      Z=$(( $(getv ZERO "$arm") + 1 )); setv ZERO "$arm" "$Z"
      if [ "$Z" -ge "$STUCK_POLLS" ]; then
        relaunch "$arm" "no active pod for $(( Z * POLL / 60 )) min and no Failed condition"
      fi
    else
      setv ZERO "$arm" 0
      [ "$(getv PENDING_CHECK "$arm")" = "1" ] && confirm_resume "$arm"
    fi
  done
  sleep "$POLL"
done
log "autoresume finished its $(( MAX * POLL / 3600 )) h window and is no longer watching"
