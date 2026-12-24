AK4 Run 3 combined QCD + RPV-gluino (go -> u d s) trainings, made 2026-12-21.
This is the main gluino training: jet assignment AND the QCD-vs-signal classification head,
over ALL 21 mass points (500-2500 GeV).

Built from /maad-vol/option_files/ak4_gluino_run3/presel_500_1500_pairwise.json (the Nov-20
assignment-only gluino training). Exactly five settings differ, and they are the same five
that separate the octet's assignment-only and balanced_class configs:
    num_classification_layers  0   -> 3
    balance_classifications    0   -> 1
    classification_loss_scale  0.0 -> 1.0
    event_info_file   -> /maad-vol/event_files/assign_resolved_gluino_uds_qcd.yaml
                         (assign_resolved_gluino_uds.yaml + CLASSIFICATIONS/EVENT/signal_category)
    training_file / testing_file:
      presel_* -> data/combined_ak4_qcd_gluino_run3_after_pre_selection_dataset/
                  combined_{train,test}_ak4_qcd_gluino_run3_after_preselection_trijet.h5
      full_*   -> data/combined_ak4_qcd_gluino_run3_data/
                  unweighted_combined_{train,test}_ak4_qcd_gluino_run3.h5
Everything else -- architecture, optimiser, batch_size 2048, 4 GPUs, 500 epochs -- is identical
to both the Nov-20 gluino training and the Run 3 octet trainings.

presel_* is the main one: its input carries the CMS trijet region pre-selection
(arXiv:1810.10092 Table 2, region-1 envelope), 21,022,261 train / 1,106,266 test events.
See that directory's PRESELECTION.md.

KNOWN DIFFERENCE FROM THE OCTET TRAININGS
-----------------------------------------
The octet presel files are "weighted_": they carry CLASSIFICATIONS/EVENT/xsec_weight, built by
add_qcd_pthat_weights.py + drop_low_pthat_qcd.py in the octet pre-selection directory. Those
weights EQUALISE the QCD pt-hat bins in the classification loss -- a training device, not a
physical cross-section weighting (the script says so explicitly). Our gluino files have no such
field, so SPANet's load_classification_weight() falls back to ones and prints
    "Warning: no classification weights in the dataset, creating ones weights"
That warning is expected and is not an error. Consequences:
  - The JET ASSIGNMENT head is completely unaffected: the assignment loss never uses
    xsec_weight (see jet_reconstruction_training.py add_classification_loss).
  - The signal-vs-QCD imbalance (in the presel train file, 18,196,319 gluino vs 2,825,942 QCD,
    6.4:1; in the un-preselected file 19.7M vs 23.5M) IS handled, by
    balance_classifications=1, which computes class weights from the training set itself.
  - What is missing is only the per-pt-hat-bin flattening, so the classification head sees the
    sample's own pt-hat composition. Add the weights and retrain the head if that turns out
    to matter for the limit.

Launch: kube/jobs/gluino_qcd_ak4_run3/train_presel_500_2500_pairwise.yaml (main)
        kube/jobs/gluino_qcd_ak4_run3/train_presel_500_2500_vanilla.yaml  (no-pairwise control)
Resume after an interruption: add  -cf <path to .ckpt>  to the spanet.train command.

WHAT IT ACTUALLY NEEDS (measured 2026-12-21, after an OOM)
----------------------------------------------------------
The first launch used the 500-1500 template's 64Gi and was OOMKilled (exit 137) 2m35s in,
at "Initializing distributed: GLOBAL_RANK: 0, MEMBER: 1/4". Measured by building the three
datasets the LightningModule builds -- train 19,971,148 + val 1,051,113 + the whole test
file 1,106,266 -- in a single process and reading VmRSS/VmHWM:

      one rank:  steady RSS 10.14 GiB      PEAK RSS 21.37 GiB

The peak is 2.1x the steady state: h5py reads each column whole before it is sliced and
converted to a tensor. Two things make that the pod's bill rather than one rank's:
  - every DDP rank builds its OWN copy of all three datasets (jet_reconstruction_base.py
    create_datasets). DistributedSampler shards the indices, not the storage.
  - all four ranks load at the same moment, right after DDP init.
So the pod peaks at 4 x 21.37 = 85.5 GiB, plus a CUDA context and the model per rank.
The job now asks for 128Gi, and /dev/shm is back to 8Gi (emptyDir medium:Memory pages count
against the same cgroup limit).

Scale, for the next person: the Nov-20 500-1500 run fit in 64Gi with the same 4 GPUs on
9.84 GiB of datasets / 9.17M events. This one is 22.79 GiB / 21.0M events -- 2.3x -- and that
ratio is the whole of the difference.

If 128Gi ever OOMs, do not raise it further; halve the replication instead by going to
2 GPUs, changing BOTH --gpus/nvidia.com/gpu in the yaml and "num_gpu" in the option JSON
(steps_per_epoch is computed from it).

The test file is loaded by every rank and never used during training ("This is not used in
the main training script", jet_reconstruction_base.py). Dropping testing_file from the option
would save 0.50 GiB per rank -- not worth breaking the evaluation scripts that read it.

THE PAIRWISE / NO-PAIRWISE CONTROL EXPERIMENT (2026-12-21)
-----------------------------------------------------------
Four option files now sit in option_files/combined_ak4_qcd_gluino_run3/:

    presel_500_2500_pairwise_balanced_class.json     <- the main training
    presel_500_2500_balanced_class.json              <- its control
    full_500_2500_pairwise_balanced_class.json
    full_500_2500_balanced_class.json

Within each pair the files differ in EXACTLY one line, checked with diff:

    "use_pairwise_interactions": true   ->   false

Nothing else moves -- architecture, optimiser, losses, learning rate, dropout,
and `"dataset_randomization": 0`, so both runs see the same events in the same
order. It is the same single-line split that separates the octet's
500_1500_balanced_class.json from its _pairwise_ twin, so the gluino and octet
pairwise comparisons mean the same thing.

The two job files likewise differ in only four lines, all of them the run's own
name (job name, the resume-checkpoint glob, -of, -n):

    train_presel_500_2500_pairwise.yaml
    train_presel_500_2500_vanilla.yaml

**Keep --gpus 4 and --batch_size 2048 identical in both.** SPANet's batch_size is
per process, so the effective batch is batch_size x num_gpu. Dropping the control
to 2 GPUs because they happen to be free would quietly halve its effective batch
and the comparison would no longer be controlled. `"num_gpu"` in the option JSON
must match `--gpus` as well: steps_per_epoch is
`len(training_dataset) // (batch_size * num_gpu)`.

Host memory is unchanged by the switch -- it is set by the dataset (4 ranks x
21.37 GiB peak), not the model -- so the control also asks for 128Gi. Pairwise
attention costs GPU memory as O(n_jets^2), but at 10 jets and hidden_dim 96 that
is small; measured on an RTX 3090 the pairwise run sits at 17.7 of 24 GB.

Compare the two under /maad-vol/logs/:
    ak4_qcd_gluino_run3_presel_500_2500_pairwise
    ak4_qcd_gluino_run3_presel_500_2500_vanilla


NODE GPU FAULTS ARE THE LIMIT, NOT MEMORY (2026-12-22)
------------------------------------------------------
Both arms died the same way within 14 hours of each other, on two different
nodes, after running cleanly for ~2.5 h at full tilt:

    pairwise  k8s-chase-ci-07  22:23 -> 01:07 PST  2h44m  3 epochs
    vanilla   ry-gpu-08        07:46 -> 10:11 PST  2h23m  2 epochs

The vanilla pod survived long enough to be caught in the act, and its log is
the clearest statement of what happens:

    Epoch 2/499  2329/2437  0:42:26
    [W CUDAGuardImpl.h:124] CUDA warning: unspecified launch failure
    terminate called after throwing an instance of 'c10::Error'
      what():  CUDA error: unspecified launch failure
    exit 139 (SIGSEGV)

Afterwards each node reported GPUFailed=GPUDisconnected, NVRMRPCFailed, and in
ry-gpu-08's case GPUNVLinkFailed=GPUNVLinkResetRequired, and lost its
nvidia.com/gpu.product label. Both are nautilus.io/gpu-tier=consumer,
gpu-class=rtx3090. The GPU fell off the bus under sustained 4-way 100% load.

Scale: the cluster normally carries ~8 of 537 nodes flagged GPUFailed, and
picks up a new one every two or three days. We hit two in fourteen hours. That
is not coincidence, it is load-correlated, and it means **4x consumer RTX 3090
has an effective MTBF of about 2.5 h for this job.** k8s-chase-ci-07 cleared
itself within ~5 h, so these are transient wedges, not dead hardware.

Two consequences:
  - A wedged node de-labels itself, so it drops out of the gpu.product affinity
    on its own. Never add a hostname blocklist; it would be stale within hours.
  - Design for interruption, not against it. Checkpoints are per epoch (~42 min),
    both jobs now resume from the newest last.ckpt automatically, and
    backoffLimit is 6 so a lost pod is replaced without waiting for a human.

If this keeps costing more than it buys, the lever to reach for is the
gpu.product list -- prefer the datacenter parts already in it (A10, RTX-A5000,
Quadro-RTX-6000, Tesla-V100) over the consumer 3090/4090 -- NOT fewer GPUs and
NOT a smaller batch, either of which would void the controlled comparison.

Watch either arm with:

    ./watch_training.sh pairwise      # the main run
    ./watch_training.sh vanilla       # the no-pairwise control

It reports validation_average_jet_accuracy per epoch (SPANet writes it into the
checkpoint filename) about every half hour, polls to the end of the run rather
than just through the dataset-load window, and
reports a backoffLimit retry as "SELF-HEALED" with the dead node's GPU
conditions. It used to live in a scratch directory and was lost to a reboot,
which is why it is in the repo now.

## THE QUEUE, NOT THE CONFIG, IS THE LIMIT (2026-12-22 night)

Both arms sat Pending for hours -- pairwise 14 h, vanilla 7 h after its first
self-heal -- so the affinity was audited against the live cluster rather than
guessed at. `kubectl describe node` is Forbidden for this account, but
`kubectl get nodes -o jsonpath` with the zone label selector is not, and that
is enough to list every node, its `nvidia.com/gpu.product`, its GPU capacity,
its allocatable cpu and memory, and its taints.

The pool this job can actually reach, after the zone pin, the gpu.product list
and the taints, is about ten nodes:

| node | card | GPUs | alloc mem | note |
|---|---|---|---|---|
| k8s-4090-01 | RTX-4090 | 8 | 792 GB | |
| k8s-chase-ci-07 | RTX-3090 | 6 | 196 GB | wedged attempt 2, since recovered |
| knuron | RTX-3090 | 8 | 462 GB | only 20 cores |
| ry-gpu-08 | RTX-3090 | 8 | 528 GB | wedged the vanilla arm; GPU feature discovery still down, so it advertises 0 GPUs and no product label |
| k8s-haosu-03/05/07/09/11/12/23 | RTX-2080-Ti | 5-8 | 362-394 GB | seven nodes, 76 cores each |
| k8s-chase-ci-10 | RTX-2080-Ti | 8 | 125.6 GiB | a 128Gi **request** can never fit here |

Everything else is excluded, and two exclusions are worth knowing:

- **ry-gpu-01 .. ry-gpu-16 carry `nautilus.io/reservation=NoSchedule`** -- all of
  them except ry-gpu-06 and ry-gpu-08. That is someone else's reservation, so
  the whole ucsd-sdsc-yu rack of RTX 3090s is off limits bar those two, and
  ry-gpu-08 is the one the vanilla arm has been living on.
- **The H100 and A100 nodes advertise no `nvidia.com/gpu` at all** (the
  exp-19-* H100 boxes) or a capacity of 0 (node-1-*, node-2-*). They are not
  schedulable through this resource, so adding them to the gpu.product list
  would do nothing.

So the binding constraint is other people's jobs, not the spec. What the spec
can still do is widen the funnel, and three changes were made:

- **cpu request 8 -> 4.** Took the scheduler's "Insufficient cpu" bucket from
  11 nodes to 7. The dataset is held in RAM, so the cores feed collate and the
  optimizer step, not disk reads.
- **memory request 128Gi -> 110Gi, limit left at 128Gi.** Scheduling is done on
  the *request*; the OOM killer enforces the *limit*. So this is strictly more
  schedulable with exactly the protection 128Gi always gave, and it is what
  makes a node like k8s-chase-ci-10 (125.6 GiB allocatable, 8 cards) reachable
  at all. 110Gi is still 29% above the 85.5 GiB peak measured across 4 ranks.
  NRP's admission policy caps the limit/request ratio at 1.2 -- 128/110 = 1.16
  passes, and a matching cpu burst (8/4 = 2.0) was rejected and reverted.
- **backoffLimit 6 -> 20.** A ten-hour unattended window at the measured ~2.5 h
  MTBF of the consumer cards can burn through six restarts.

None of these is an experimental variable: gpus, batch_size, the zone pin and
the gpu.product list are untouched, so the pairwise/vanilla comparison holds.

### Is 11 GB of VRAM enough? (open, probed)

`NVIDIA-GeForce-RTX-2080-Ti` is an 11 GB card and has been in the gpu.product
list from the start, but every run so far has landed on a 24 GB RTX 3090, so
the assumption has never been tested -- and seven of the ten reachable nodes
are 2080-Ti. With backoffLimit now 20, a wrong assumption is expensive: the job
would land, fail on VRAM, and crash-loop through its whole retry budget.

The arithmetic says it is fine. The model is small: `hidden_dim` 96,
`transformer_dim` 96, 8 encoder layers, 6 heads. At batch 2048 and ~12 jets an
activation tensor is 2048 x 12 x 96 x 4 B = 9.4 MB, and the pairwise
interaction tensor, the biggest thing in the graph, is
2048 x 12 x 12 x 96 x 4 B = 113 MB per layer. That is a few GB in total, which
is consistent with the 3090 runs sitting at 100% *compute* utilisation rather
than thrashing memory.

`vram_probe_11gb.yaml` is queued to confirm it: one GPU on a GTX-1080-Ti or
TITAN-Xp -- cards the trainings deliberately do not ask for, so it competes
with nobody -- running a real rank at the real batch size with nvidia-smi
sampled every 20 s. It has a ten-hour deadline so it can land whenever a card
frees. If it ever reports a peak near 11 GB, drop RTX-2080-Ti from both
gpu.product lists before the next long unattended run.

## THE ZONE PIN WAS THE BOTTLENECK, AND IT WAS NEVER NEEDED (2026-12-24)

Both arms sat Pending for 28 h, on top of 48 h with no GPU time at all. The
cause was not the spec and not other people's jobs in any fixable sense -- it
was that the zone pin left almost nothing to schedule onto.

Inside the pin, the nodes that can hold 4 GPUs + 110Gi + a >=24 GB card with no
NoSchedule taint are **exactly four**:

| node | card | GPUs | alloc mem | cpu |
|---|---|---|---|---|
| k8s-4090-01 | RTX-4090 | 8 | 792 GB | 28 |
| knuron | RTX-3090 | 8 | 462 GB | 20 |
| ry-gpu-08 | RTX-3090 | 8 | 528 GB | 28 |
| k8s-chase-ci-07 | RTX-3090 | 6 | 196 GB | 68 |

All four were full. Everything else in the pin is excluded: ry-gpu-01..14 bar
08 carry `nautilus.io/reservation=NoSchedule`, the eleven haosu boxes are 11 GB
2080-Ti, k8s-ravi-01 and patternlab are 12 GB TITAN-Xp, ry-gpu-15/16 are 16 GB
A4000 *and* reservation-tainted, and chase-ci-02/03/04 and k8s-gpu-01 have lost
their `nvidia.com/gpu.product` label so they fail the affinity outright. Our own
namespace held 2 GPUs cluster-wide at the time, so none of this was
self-inflicted.

### The pin was a performance choice, not a correctness one

`maad-vol` is storageClass **`rook-cephfs`** -- the cluster-wide `nautilusfs`,
`allowedTopologies` empty, ReadWriteMany, `Immediate` binding. There is no
topology restriction on it at all. The regional classes (`rook-cephfs-ucsd`,
`-east`, `-central`, `-tide` ...) are the localized ones and we are not on one.
Every PVC in `ucsd-maad` uses `rook-cephfs`, and `mlpf-ladder-vol` -- same
class -- was mounted by a running pod on `hcc-nrp-pki-c1705.unl.edu` in
Nebraska while this was being checked.

Two probes, same 4 GiB file, same `dd bs=4M count=1024`:

| from | node | throughput |
|---|---|---|
| UCSD | exp-19-11.sdsc.optiputer.net | **63.9 MB/s** |
| Nebraska | hcc-nrp-pki-c1705.unl.edu | **25.8 MB/s** |

2.5x, not the 20x that was assumed -- this CephFS is not fast anywhere. Each
rank reads 22.79 GiB once at startup: ~6 min local, ~15 min remote. After that
the three datasets are resident in RAM and training does no I/O at all (that is
the same fact that forces the 110Gi request). Checkpoints are small:
`hidden_dim` 96, a few tens of MB per epoch.

So the cost of leaving San Diego is about **nine minutes per (re)start**,
against two days of queuing.

### What changed

`topology.kubernetes.io/zone` moved from
`requiredDuringSchedulingIgnoredDuringExecution` to a **weight-100
`preferredDuringSchedulingIgnoredDuringExecution`**. San Diego still wins
whenever it has room; otherwise the job runs instead of waiting. The hard
requirement is now the card list alone, and `NVIDIA-A40`, `NVIDIA-L40` and
`NVIDIA-L40S` were added to it -- all three are >=40 GB, well clear of the
measured >12 GB floor.

Reachable pool: **4 nodes -> ~51** (47 outside UCSD, 327 GPUs): 13 x 8 A10 at
mghpcc, 18 x 8 A10 plus 4090s and 3090s at unl, 5 L40 at sdsu-rci, and
scattered 3090s at clemson, laccd, nmsu and uic.

Measured effect on the scheduler's own tally, read off the Pending pod:

```
before:  283 affinity, 217 taint, 33 unsched,  3 memory,  8 cpu,  7 gpu   (18 candidates)
after:   207 affinity, 217 taint, 33 unsched, 58 memory, 73 cpu, 83 gpu   (214 candidates)
```

The pairwise arm landed on `gpu-01.nrp.mghpcc.org` (A10) **46 seconds** after
the change and resumed from version_1/last.ckpt.

A side benefit: the A10/L40 racks are datacenter cards with ECC, which should
do better than the ~2.5 h MTBF the consumer RTX 3090s have been showing.

**Not an experimental variable.** `--gpus 4`, `--batch_size 2048`, the option
files, the dataset, memory and cpu are untouched, and both arms got the
identical change. Jet accuracy does not depend on which card runs the fp32
arithmetic; only wall-clock does.

### Accuracy banked before the move (read off the checkpoint filenames)

```
pairwise  v1  epoch 2  step  7311  val_avg_jet_acc 0.072   <- last.ckpt
          v1  epoch 1  step  4874  val_avg_jet_acc 0.065
          v1  epoch 0  step  2437  val_avg_jet_acc 0.033

vanilla   v1  epoch 4  step 12185  val_avg_jet_acc 0.070   <- last.ckpt
          v1  epoch 3  step  9748  val_avg_jet_acc 0.079
          v1  epoch 2  step  7311  val_avg_jet_acc 0.070
          v0  epoch 1  step  4874  val_avg_jet_acc 0.057
          v0  epoch 0  step  2437  val_avg_jet_acc 0.045
```

Still inside the 10-epoch LR warmup, so the 0.079 -> 0.070 dip on the vanilla
arm says nothing yet.
