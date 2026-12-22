# Running work on NRP Nautilus (`ucsd-maad`)

Operational notes for agents working on this project. Everything in the
"Traps" section cost real time to discover — read it before launching anything.

- Cluster context: `nautilus`
- Namespace: `ucsd-maad` (already the default in this kubeconfig; `kubectl` needs no `-n`)
- Shared storage: PVC `maad-vol`, mounted at `/maad-vol` in every pod
- Standard image: `gitlab-registry.nrp-nautilus.io/jmduarte/hhh:latest`

```bash
kubectl config current-context          # -> nautilus
kubectl get pods                        # namespace is already ucsd-maad
```

---

## 1. Pods vs Jobs

| | Pod | Job |
|---|---|---|
| Manifests | `kube/pod*.y*ml` | `kube/jobs/<group>/*.yml` |
| Use for | interactive work, inspecting `/maad-vol`, short scripts | training, long inference, anything you walk away from |
| Restart | `restartPolicy: Never` | `backoffLimit: 0` (no silent retries) |

Interactive pod (CPU-only, no GPU request):

```bash
kubectl apply -f kube/pod_cpu.yml
kubectl exec maja-pod-billy-cpu -- ls /maad-vol
kubectl delete pod maja-pod-billy-cpu
```

GPU pod: `kube/pod.yaml` or `kube/pod_any_gpu.yaml` (`nvidia.com/gpu: 1` in both
`limits` and `requests` — NRP requires them to match).

---

## 2. Traps

### 2.1 `activeDeadlineSeconds` is silently capped at 6 hours

NRP's admission controller **rewrites** `activeDeadlineSeconds` down to `21600`
(6 h) and reports nothing. `kubectl apply` prints `created`, and the stored spec
differs from what you submitted.

```bash
# what you asked for vs. what the cluster stored
kubectl get pod <name> -o jsonpath='{.spec.activeDeadlineSeconds}'; echo
```

A pod that hits the cap dies with `status.phase: Failed`,
`reason: DeadlineExceeded`, exit code 137. Plan work in units under 6 h, or
re-launch.

### 2.2 Never poll long work by `kubectl exec` into a *different* pod

If the pod you are exec'ing through dies, `kubectl exec` fails — and if the
command is wrapped in `2>/dev/null`, the failure becomes *empty output*, which
is indistinguishable from "not finished yet". A finished build once sat
unnoticed for ~10 hours this way.

Watch the worker's own status instead, keep stderr visible, and abort after a
few consecutive failures:

```bash
fails=0
while :; do
  phase=$(kubectl get pod <worker> -o jsonpath='{.status.phase}') || { fails=$((fails+1)); }
  [ "$fails" -ge 5 ] && { echo "ABORT: 5 consecutive kubectl failures"; break; }
  case "$phase" in Succeeded|Failed) echo "done: $phase"; break ;; esac
  sleep 60
done
```

### 2.3 `nodeName` is rejected by the gatekeeper webhook

Pinning with `spec.nodeName` is denied. Use `nodeSelector`, or `nodeAffinity`:

```yaml
affinity:
  nodeAffinity:
    # hard exclusion
    requiredDuringSchedulingIgnoredDuringExecution:
      nodeSelectorTerms:
      - matchExpressions:
        - key: kubernetes.io/hostname
          operator: NotIn
          values: [patternlab.calit2.optiputer.net, k8s-haosu-16.sdsc.optiputer.net]
```

Use `preferredDuringSchedulingIgnoredDuringExecution` to *steer* toward nodes
without risking an unschedulable pod.

### 2.4 CephFS locality — the single biggest performance trap

`maad-vol` is hosted in **San Diego**. A pod scheduled on a far node (e.g. the
Korea nodes) will crawl or hang in uninterruptible I/O on `/maad-vol`, with no
error — it just never finishes.

**A `preferred` host affinity is not enough.** With only the three-host
`preferredDuringScheduling` block below, `jobs/gluino_qcd_ak4_run3/combine_split.yaml`
was scheduled onto `dtn-gpu2.kreonet.net` (`topology.kubernetes.io/zone=korea`) on
its first launch: when none of the preferred hosts can take the pod, the scheduler
drops the preference entirely and the next node it picks may be anywhere.

Pin the **zone** hard, and keep the host preference only to steer within it:

```yaml
affinity:
  nodeAffinity:
    requiredDuringSchedulingIgnoredDuringExecution:
      nodeSelectorTerms:
      - matchExpressions:
        - key: topology.kubernetes.io/zone
          operator: In
          values: [ucsd, ucsd-sdsc, ucsd-sdsc-400g, ucsd-sdsc-yu,
                   ucsd-sdsc-expanse, ucsd-nrp, ucsd-t2]
    preferredDuringSchedulingIgnoredDuringExecution:
    - weight: 100
      preference:
        matchExpressions:
        - key: kubernetes.io/hostname
          operator: In
          values:
          - nrp-ai-100-01.sdsc.optiputer.net
          - k8s-haosu-17.sdsc.optiputer.net
          - patternlab.calit2.optiputer.net
```

Those seven zones held ~120 schedulable nodes when this was written, so the hard
requirement does not usually make a CPU pod unschedulable. Useful labels:

```bash
kubectl get nodes -L topology.kubernetes.io/region,topology.kubernetes.io/zone,netbox.io/site
```

If a pod is inexplicably slow reading `/maad-vol`, check where it landed before
debugging anything else:

```bash
kubectl get pod <name> -o jsonpath='{.spec.nodeName}'; echo
```

### 2.5 GPU etiquette — this one has real consequences

NRP tracks GPU utilisation. **A GPU sitting under 50% for 2 hours gets the
project in trouble.** Therefore:

- Request a GPU only for work that actually saturates it (training, large-batch
  inference). Use `kube/pod_cpu.yml` for everything else.
- Arm a utilisation watch **in the same breath** as launching a GPU pod.
- Delete the GPU pod the moment the work finishes — do not leave it idling
  "in case".

```bash
kubectl exec <gpu-pod> -- nvidia-smi \
  --query-gpu=utilization.gpu,memory.used --format=csv,noheader
```

---

### 2.6 Multi-GPU memory is per rank, and you must size on the PEAK

Two separate mistakes, both of which cost a night.

**Every DDP rank loads the whole dataset.** PyTorch Lightning's `ddp` strategy re-runs the
script in each subprocess, so each rank builds its own `LightningModule` and its own copy of
every dataset. `DistributedSampler` shards the *indices*, not the storage. 4 GPUs = 4 full
copies, loaded at the same moment, in one cgroup.

**The OOM killer counts peak RSS, not steady-state RSS.** For SPANet the two differ by 2.1x,
because h5py reads each column whole before it is sliced and converted to a tensor. Measuring
current RSS (`VmRSS`, `/proc/self/statm`) and extrapolating gives a number that is right about
the steady state and useless for sizing. Read the high-water mark instead:

```bash
grep -E 'VmRSS|VmHWM' /proc/self/status
```

Measured for the 21.0M-event gluino training set (22.79 GiB of HDF5 datasets):

| | one rank | 4 ranks |
|---|---|---|
| steady RSS | 10.14 GiB | 40.6 GiB |
| **peak RSS** | **21.37 GiB** | **85.5 GiB** |

64Gi was OOMKilled (exit 137) 2m35s in, at `Initializing distributed: GLOBAL_RANK: 0,
MEMBER: 1/4`. An `OOMKilled` in the first few minutes of a multi-GPU job is almost always
this, not a leak.

Two more things charged to the same limit:

- `/dev/shm` as an `emptyDir` with `medium: Memory` is tmpfs, and its pages count against the
  pod's memory limit. Raising `sizeLimit` does not give you more memory.
- a Guaranteed-QoS pod (requests == limits) gets no slack at all.

Rule of thumb: `n_gpus x peak_RSS_of_one_rank x 1.5`. And do not trade memory away for
schedulability — trade GPUs. Memory is not what makes a GPU job hard to schedule here: of the
in-zone nodes with >=4 free GPUs almost all have 196-792 GiB allocatable, and going from 64Gi
to 128Gi moved the scheduler's "Insufficient memory" count from 8 to 11 nodes out of 541.
Free GPUs and taints are the real constraint.

## 3. Recipes

### Launch, wait, collect, delete

```bash
kubectl apply -f kube/jobs/<group>/<job>.yml
kubectl get job <job-name> -o jsonpath='{.status.succeeded} {.status.failed}'; echo
kubectl logs job/<job-name> --tail=100
kubectl delete job <job-name>
```

### Get files in and out

`kubectl cp` is the reliable route; it avoids every shell-quoting problem.

```bash
kubectl cp ./script.py <pod>:/tmp/script.py
kubectl cp <pod>:/maad-vol/some/output.pdf ./output.pdf
```

### Do not inline Python through nested shells

A heredoc piped through `ssh` + `kubectl exec` hits quoting bugs that look like
Python errors (e.g. `SyntaxError: f-string expression part cannot include a
backslash`). Write the script to a file, `kubectl cp` it, then run it.

---

## 4. Where things live

| Path | What |
|---|---|
| `/maad-vol/hhh_analysis` | analysis code (`src/analysis/maad/...`) |
| `/maad-vol/logs/<run>/version_N/checkpoints` | SPANet training checkpoints; val accuracy is in the filename |
| `/maad-vol/spanet_predictions/<tag>` | inference outputs, one `.h5` per sample |
| `/maad-vol/option_files/` | SPANet training option JSONs |
| `/maad-vol/fig4pub` | figures kept for publication, plus their provenance README |

Checkpoint filenames encode the metric, which is how you pick one:

```
epoch=105-step=128048-validation_average_jet_accuracy=0.495.ckpt
```

Combine/limit work does **not** run here — it runs on `uaf-2.t2.ucsd.edu`,
which has the patched CMSSW/Combine. NRP builds the datacards; uaf-2 fits them.
