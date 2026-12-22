# Combined AK4 QCD + RPV-gluino Run-3 dataset (pairs-of-trijets)

The gluino counterpart of `combined_ak4_qcd_octet_run3_*`, built for SPANet
training on the pairs-of-trijets analysis (arXiv:1810.10092, CMS-EXO-17-030).

| Step | Script | Job | Output on `maad-vol` |
|---|---|---|---|
| combine + 95/5 split | `combine_split_ak4_qcd_gluino.py` | `combine_split.yaml` | `data/combined_ak4_qcd_gluino_run3_data/` |
| pre-selection | `apply_preselection_ak4_qcd_gluino.py` | `apply_preselection.yaml` | `data/combined_ak4_qcd_gluino_run3_after_pre_selection_dataset/` |

Both scripts also live next to their outputs on `maad-vol`, which is the copy the
jobs run; the ones here are the versioned source.
`PRESELECTION.md` is the authoritative description of the cuts and the measured
yields — read that before using the files.

## Inputs

- **Signal** `data/gluino_ak4_run3/gluino_mgo_*.h5` — **21 mass points,
  500–2500 GeV in 100 GeV steps**, 20,720,964 events (19,684,904 train /
  1,036,060 test). Cross sections are present as
  `nnloapprox_nnll_xsec_err_gluino_mgo_*.dat` (NNLO-approx + NNLL, decoupled
  squarks, from the LHC SUSY cross section working group). They do not affect
  this dataset — the cross section enters only at the limit stage.
- **Background** `data/qcd_ak4_run3/qcd_pthatmin_*.h5` **and**
  `qcd_1.6M_pthatmin_*.h5` — 40 files over 20 pthat bins, 23,530,443 train /
  1,238,465 test events. Same AK4 Run-3 QCD, two production runs, identical
  schema (`jets_width = 10`).

  The 20 `qcd_pthatmin_*` files alone are exactly what
  `combined_ak4_qcd_octet_run3_data` used, so results there remain comparable.
  The same folder holds ~223 M more QCD events (`qcd_2M_runs*`, 9 × 24.8 M, same
  schema) if region 4 ever turns out to be background-statistics limited.

## Target-schema unification

QCD files were made for the dijet analysis and carry `TARGETS/s1`/`s2` (two jets
per resonance); gluino files carry `TARGETS/go1`/`go2` (three). The other 46
datasets — all of `INPUTS/` plus `TARGETS/gs1`/`gs2` — are identical in shape and
dtype.

The combined files use the **gluino** schema: `go1`/`go2` are synthesised for QCD
events as unmatched (`mask=False`, `q1=q2=q3=-1`, `ms=pt=-1.0`), which is the
convention the QCD files already use for their own `s1`/`s2`; the QCD-only
`s1`/`s2` are dropped. Provenance is kept at
`CLASSIFICATIONS/EVENT/signal_category` (1 = gluino, 0 = QCD).

## Pre-selection: two modes

`apply_preselection_ak4_qcd_gluino.py --mode {trijet,dijet}`

| | `trijet` (default, what is produced) | `dijet` (reference only) |
|---|---|---|
| paper | arXiv:1810.10092 (EXO-17-030) Table 2 | arXiv:2206.09997 (EXO-21-010) |
| regions | 4, by gluino mass | 1 |
| trigger | HT > 650 GeV (R1/R2), > 900 GeV (R3/R4) | HT > 1050 GeV **or** AK8 pT > 550 GeV |
| jets | pT > 30 GeV (R1/R2), > 50 GeV (R3/R4), \|η\| < 2.4 | pT > 80 GeV, \|η\| < 2.5 |
| count | ≥ 6 | ≥ 4 |
| 6th jet pT | > 40 / 50 / 125 / 175 GeV by region | — |

`trijet` writes every event passing **region 1**, the loosest region, and stamps
four booleans `CLASSIFICATIONS/EVENT/pass_region{1..4}` so the mass-dependent
region cut can be applied downstream without re-scanning the jet arrays. Region 1
is a strict superset of regions 2–4; the script asserts this event by event.
SPANet is trained mass-agnostically, so the region cut cannot be baked in.
Full rationale and the four-region table: `PRESELECTION.md`.

`dijet` imports `preselection_masks()` from the octet script and is cross-checked
chunk by chunk against `background_validation.process_chunk`, so it is identical
to what `/maad-vol/elias/dijet_pair_analysis.py` (lines 166–175) and the Nov-21
gluino dataset applied. It exists only to compare like-for-like against Mathias'
existing gluino models; it is the **wrong** selection for a 6-jet final state,
and it is not what the shipped files use.

## Results (rebuild of 2026-12-21)

**Combine** — 19 min. 43,215,347 train (19,684,904 gluino / 23,530,443 QCD),
2,274,525 test (1,036,060 / 1,238,465). 59 datasets, 46.7 GiB + 2.46 GiB.

**Pre-selection (`trijet`)** — 6 min. Kept 21,022,261 train (48.65 %) and
1,106,266 test (48.64 %). 63 datasets, 22.8 GiB + 1.20 GiB.

| split | class | input | kept | fraction |
|---|---|---|---|---|
| train | QCD | 23,530,443 | 2,825,942 | 12.01 % |
| train | gluino | 19,684,904 | 18,196,319 | 92.44 % |
| test | QCD | 1,238,465 | 148,626 | 12.00 % |
| test | gluino | 1,036,060 | 957,640 | 92.43 % |

Region flags, train / test:

| region | mass band | train total | train QCD | test total | test QCD |
|---|---|---|---|---|---|
| 1 | 200–400 | 21,022,261 | 2,825,942 | 1,106,266 | 148,626 |
| 2 | 400–700 | 19,341,564 | 1,927,013 | 1,017,724 | 101,532 |
| 3 | 700–1200 | 10,644,707 | 229,135 | 560,892 | 12,019 |
| 4 | 1200–2000 | 6,688,853 | 74,617 | 352,745 | 3,951 |

Full cutflow, signal in its own mass band, the above-2000 GeV gap and the
statistics discussion: `PRESELECTION.md`.

**Cross-checks.** The QCD side reproduces the 2026-12-19 build exactly at every
cutflow step and in every region, despite a different shuffle over a different
total. Separately, running `--mode dijet` on the gluino files reproduces the
Nov-21 gluino-only dataset exactly (9,169,050 train / 482,270 test), so the I/O
path, chunking and mask handling are unchanged from the pipeline Mathias already
consumed; only the cut definitions differ. The 2026-12-19 manifests, cutflow and
logs are kept under `archive_500to1500/` in each output directory.

**Output verified:** 63 datasets, no `s1`/`s2` left, every dataset the same
length, QCD `go1`/`go2` all `mask=False` / `q1=-1`, gluino `go1/ms` spanning
485–2515 GeV, `pass_region1` True everywhere, strict nesting
R4 ⊆ R3 ⊆ R2 ⊆ R1, and a recomputation from the stored jet arrays giving min HT
650.0 GeV, min 6 selected jets, min 6th-jet pT 40.0 GeV.

## Known caveats

1. The region definitions come from the paper, not from Elias' own validation
   code (not on `maad-vol`). Worth one confirmation before quoting numbers.
2. **The paper's regions stop at 2000 GeV, the samples reach 2500.** 27.8 % of
   matched signal has no CMS region; `pass_region4` is kinematic and 67.4 % of
   it carries that flag anyway, so only the limit-stage region assignment is
   undefined. See `PRESELECTION.md`.
3. **Signal and background are now near parity** — 19.7 M gluino against 23.5 M
   QCD in train, where the true ratio is ~10⁻⁶. This is a flat glob over all 21
   mass points, as requested. The classification head needs per-class weights in
   the loss, or more QCD from the `qcd_2M_runs*` groups (~223 M events, same
   schema), before its output is anything but a ranking. Jet assignment is
   unaffected (only signal events carry targets).
4. **The mass prior is flat over 500–2500 GeV**, so the median training mass is
   1500 GeV. Low-mass regions have orders of magnitude more cross section and so
   more real sensitivity; if low-mass performance disappoints, reweighting the
   mass points is the first thing to try.
5. The QCD background is 2→2 Pythia, pthat-sliced — four of the six jets come
   from the parton shower, so the simulated m_jjj spectrum is harder than data.
   The team accepted this for v1 on 2026-12-17.
6. The 10-jet storage cap binds on 24–40 % of gluino events (vs 0.7–1.9 % of
   QCD), costing ~1.3–3.1 % of HT. Nothing to do about it without re-ntuplising.

## Running

```bash
kubectl apply -f jobs/gluino_qcd_ak4_run3/combine_split.yaml      # 19 min
kubectl apply -f jobs/gluino_qcd_ak4_run3/apply_preselection.yaml #  6 min
```

Both scripts glob their input directories, so new mass points or QCD productions
are picked up with no code change. The writers use `.tmp` + `os.replace`, so a
re-run overwrites cleanly; delete the old outputs first only to save disk
(peak usage is old + new during the write).

Both jobs pin `topology.kubernetes.io/zone` to the UCSD zones. This is **not**
optional: the first launch of the combine job, with only a *preferred* host
affinity, landed in Korea. See `NRP.md` §2.4.

NRP garbage-collects completed Job objects, so `kubectl get jobs` showing
nothing is not evidence of failure — check the output directory and the
`preselection_run_*.log` / `combine_run.log` next to it.
