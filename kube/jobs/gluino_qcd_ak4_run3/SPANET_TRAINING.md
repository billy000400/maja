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
