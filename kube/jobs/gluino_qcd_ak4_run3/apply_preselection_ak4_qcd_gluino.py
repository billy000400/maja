"""
Apply the CMS pairs-of-trijets pre-selection to the combined AK4 QCD + RPV-gluino
train/test files, write the surviving events to new HDF5 files, and stamp every
surviving event with which of the four analysis regions it passes.

Selection: arXiv:1810.10092 (CMS-EXO-17-030), Table 2 -- four regions, each tied
to a gluino mass range:

  Region  mass range      jet pT    HT       6th jet pT   trigger
  1       200-400 GeV     > 30      > 650    > 40         PF Scouting
  2       400-700 GeV     > 30      > 650    > 50         PF Scouting
  3       700-1200 GeV    > 50      > 900    > 125        jets+HT
  4       1200-2000 GeV   > 50      > 900    > 175        jets+HT

plus, in every region, at least 6 jets with |eta| < 2.4 above that region's jet
pT threshold. HT is the scalar pT sum over those jets, and the "6th jet pT" is
the 6th hardest of them.

Table 2 also lists D^2[(6,3)+(3,2)], A_m, Delta and D^2[3,2] cuts. Those are the
analysis-level discriminants -- exactly what the SPANet assignment is meant to
replace -- so they are deliberately NOT applied here.

What this script writes
-----------------------
The output file is the **envelope**: region 1's cuts. Region 1 is a strict
superset of regions 2-4 (a jet passing pT > 50 also passes pT > 30, so region
1's selected-jet set contains each other region's; HT and the 6th-jet pT are
then monotonically larger, and every other threshold is looser). The script
asserts this event by event.

That is deliberate. SPANet here is mass-agnostic: at training time the gluino
mass is unknown, so a mass-dependent cut cannot be applied. Training on the
envelope and applying the region cut later, per mass point, at the limit stage
is the only consistent way to do it.

So that the later step needs no second pass, each surviving event carries

    CLASSIFICATIONS/EVENT/pass_region1 .. pass_region4   (bool)

Selecting region 3 downstream is then just a boolean mask, with no re-scan of
the jet arrays and no risk of the thresholds drifting apart between scripts.

A `dijet` mode is kept for reference only: the paired-dijet selection of
arXiv:2206.09997 that every earlier "gluino" dataset in this project actually
used (HT > 1050 or AK8 pT > 550; >= 4 jets pT > 80, |eta| < 2.5). It imports
preselection_masks() from the octet script and is cross-checked against
background_validation.process_chunk. It is the wrong phase space for a 6-jet
final state and is not what the default run produces.

Inputs:
  /maad-vol/data/combined_ak4_qcd_gluino_run3_data/unweighted_combined_{train,test}_ak4_qcd_gluino_run3.h5

Outputs (next to this script):
  combined_{train,test}_ak4_qcd_gluino_run3_after_preselection_{mode}.h5
  preselection_cutflow_{mode}.csv
  preselection_manifest_{mode}.json
"""

import argparse
import csv
import datetime
import json
import os
import sys

import h5py
import numpy as np

HHH_ANALYSIS = "/maad-vol/hhh_analysis"
if HHH_ANALYSIS not in sys.path:
    sys.path.insert(0, HHH_ANALYSIS)

INPUT_DIR = "/maad-vol/data/combined_ak4_qcd_gluino_run3_data"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

SIGNAL_LABEL_PATH = "CLASSIFICATIONS/EVENT/signal_category"
REGION_FLAG_PATH = "CLASSIFICATIONS/EVENT/pass_region{}"
CLASSES = {"background_qcd": 0, "signal_gluino": 1}
CHUNK_SIZE = 500_000

# --- the CMS regions (arXiv:1810.10092, Table 2) ------------------------------

JET_ABS_ETA_MAX = 2.4
MIN_JETS = 6

REGIONS = {
    1: {"mass_range_gev": (200, 400),   "jet_pt_min_gev": 30.0, "ht_min_gev": 650.0,
        "sixth_jet_pt_min_gev": 40.0,  "trigger": "PF Scouting"},
    2: {"mass_range_gev": (400, 700),   "jet_pt_min_gev": 30.0, "ht_min_gev": 650.0,
        "sixth_jet_pt_min_gev": 50.0,  "trigger": "PF Scouting"},
    3: {"mass_range_gev": (700, 1200),  "jet_pt_min_gev": 50.0, "ht_min_gev": 900.0,
        "sixth_jet_pt_min_gev": 125.0, "trigger": "jets+HT"},
    4: {"mass_range_gev": (1200, 2000), "jet_pt_min_gev": 50.0, "ht_min_gev": 900.0,
        "sixth_jet_pt_min_gev": 175.0, "trigger": "jets+HT"},
}
ENVELOPE_REGION = 1  # region 1 is the loosest; see the module docstring

STEPS = ("input", "ak4", "trigger", "n_jets", "sixth_jet")


def region_masks(jet_pt, jet_eta, jet_mask, cfg):
    """Per-event (trigger, trigger&n_jets, full) masks for one region.

    float64 in, as in background_validation.process_sample, so HT sums identically.
    """
    selected = (
        jet_mask
        & (jet_pt > cfg["jet_pt_min_gev"])
        & (np.abs(jet_eta) < JET_ABS_ETA_MAX)
    )
    ht = np.sum(np.where(selected, jet_pt, 0.0), axis=1)
    passes_trigger = ht > cfg["ht_min_gev"]
    enough = selected.sum(axis=1) >= MIN_JETS
    # 6th hardest of the selected jets (do not assume the input is pT-ordered)
    ordered = -np.sort(-np.where(selected, jet_pt, 0.0), axis=1)
    sixth = ordered[:, MIN_JETS - 1]
    passes_sixth = sixth > cfg["sixth_jet_pt_min_gev"]
    return passes_trigger, passes_trigger & enough, passes_trigger & enough & passes_sixth


def cut_definitions(mode):
    if mode == "dijet":
        from apply_preselection_ak4_qcd_octet import (  # noqa: F401
            OFFLINE_JET_ABS_ETA_MAX, OFFLINE_JET_PT_MIN_GEV, MIN_SELECTED_JETS)
        return {
            "ak4": "Reconstructed AK4 jets (anti-kT, R=0.4) -- removes no events",
            "trigger": "HT > 1050 GeV (jets pT > 30 GeV, |eta| < 3) OR leading AK8 fj_pt > 550 GeV",
            "jet_kinematics": "per jet: MASK and pT > 80 GeV and |eta| < 2.5",
            "n_jets": "at least 4 jets passing the per-jet requirement",
            "sixth_jet": "not applicable to the dijet selection",
        }
    cfg = REGIONS[ENVELOPE_REGION]
    return {
        "ak4": "Reconstructed AK4 jets (anti-kT, R=0.4) -- removes no events",
        "trigger": (
            f"HT > {cfg['ht_min_gev']:g} GeV, HT = sum pT of INPUTS/Jets with MASK, "
            f"pT > {cfg['jet_pt_min_gev']:g} GeV, |eta| < {JET_ABS_ETA_MAX:g} "
            f"(region {ENVELOPE_REGION} / {cfg['trigger']})"
        ),
        "jet_kinematics": (
            f"per jet: MASK and pT > {cfg['jet_pt_min_gev']:g} GeV and "
            f"|eta| < {JET_ABS_ETA_MAX:g} (jets are not removed from the arrays)"
        ),
        "n_jets": f"at least {MIN_JETS} jets passing the per-jet requirement",
        "sixth_jet": f"6th hardest selected jet pT > {cfg['sixth_jet_pt_min_gev']:g} GeV",
    }


def compute_mask(path, mode):
    """Chunked pass over one file: the keep mask, the per-event region flags and
    the cut flow per class."""
    with h5py.File(path, "r") as f:
        jets = f["INPUTS/Jets"]
        fatjets = f["INPUTS/BoostedJets"]
        labels_ds = f[SIGNAL_LABEL_PATH]
        n_events = labels_ds.shape[0]
        keep = np.zeros(n_events, dtype=bool)
        region_flags = {r: np.zeros(n_events, dtype=bool) for r in REGIONS}
        cutflow = {name: {step: 0 for step in STEPS} for name in CLASSES}

        for start in range(0, n_events, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_events)
            pt = np.asarray(jets["pt"][start:stop], dtype=np.float64)
            eta = np.asarray(jets["eta"][start:stop], dtype=np.float64)
            jet_mask = np.asarray(jets["MASK"][start:stop], dtype=bool)
            labels = np.asarray(labels_ds[start:stop])

            if mode == "dijet":
                from apply_preselection_ak4_qcd_octet import preselection_masks as dijet_masks
                from src.analysis.maad import background_validation as bv
                fj_pt = np.asarray(fatjets["fj_pt"][start:stop], dtype=np.float64)
                fj_mask = np.asarray(fatjets["MASK"][start:stop], dtype=bool)
                trig, passed = dijet_masks(pt, eta, jet_mask, fj_pt, fj_mask)
                full = passed
                phi = np.asarray(jets["phi"][start:stop], dtype=np.float64)
                mass = np.asarray(jets["mass"][start:stop], dtype=np.float64)
                ref, _, _ = bv.process_chunk(
                    pt, eta, phi, mass, jet_mask, fj_pt, fj_mask, apply_trigger=True)
                if ref["trigger"] != int(trig.sum()) or ref["at_least_four"] != int(passed.sum()):
                    raise RuntimeError(f"{path} {start}:{stop}: mismatch with process_chunk")
            else:
                for r, cfg in REGIONS.items():
                    _, _, r_full = region_masks(pt, eta, jet_mask, cfg)
                    region_flags[r][start:stop] = r_full
                trig, passed, full = region_masks(pt, eta, jet_mask, REGIONS[ENVELOPE_REGION])
                # Region 1 must contain every other region, event by event.
                for r in REGIONS:
                    if r != ENVELOPE_REGION and not np.all(full[region_flags[r][start:stop]]):
                        raise RuntimeError(
                            f"{path} {start}:{stop}: region {r} is not contained in the "
                            f"region-{ENVELOPE_REGION} envelope")

            keep[start:stop] = full

            for name, value in CLASSES.items():
                is_class = labels == value
                cutflow[name]["input"] += int(is_class.sum())
                cutflow[name]["ak4"] += int(is_class.sum())
                cutflow[name]["trigger"] += int((is_class & trig).sum())
                cutflow[name]["n_jets"] += int((is_class & passed).sum())
                cutflow[name]["sixth_jet"] += int((is_class & full).sum())
            print(f"  {os.path.basename(path)} [{mode}]: {stop}/{n_events} scanned", flush=True)

    cutflow["all"] = {step: sum(cutflow[name][step] for name in CLASSES) for step in STEPS}
    return keep, region_flags, cutflow


def region_breakdown(keep, region_flags, labels, masses):
    """Per-region survivor counts, and for signal the mass points that land in it."""
    out = {}
    for r, cfg in REGIONS.items():
        f = region_flags[r][keep]
        lab = labels[keep]
        m = masses[keep]
        sig = f & (lab == 1)
        lo, hi = cfg["mass_range_gev"]
        in_band = sig & (m >= lo) & (m < hi)
        out[f"region{r}"] = {
            "mass_range_gev": list(cfg["mass_range_gev"]),
            "n_total": int(f.sum()),
            "n_qcd": int((f & (lab == 0)).sum()),
            "n_gluino": int(sig.sum()),
            "n_gluino_in_its_mass_band": int(in_band.sum()),
        }
    return out


def dataset_paths(group, prefix=""):
    paths = []
    for key, item in group.items():
        full = f"{prefix}/{key}" if prefix else key
        if isinstance(item, h5py.Dataset):
            paths.append(full)
        else:
            paths.extend(dataset_paths(item, full))
    return paths


def copy_attrs(source, target):
    for key, value in source.attrs.items():
        target.attrs[key] = value


def write_filtered(input_path, output_path, keep, region_flags, cutflow, mode):
    tmp_path = output_path + ".tmp"
    n_keep = int(keep.sum())
    with h5py.File(input_path, "r") as f_in, h5py.File(tmp_path, "w") as f_out:
        copy_attrs(f_in, f_out)
        paths = dataset_paths(f_in)
        for path in paths:
            d_in = f_in[path]
            parent = os.path.dirname(path)
            g_out = f_out.require_group(parent) if parent else f_out
            if parent:
                copy_attrs(f_in[parent], g_out)
            arr = d_in[...][keep]
            d_out = g_out.create_dataset(
                os.path.basename(path), data=arr, chunks=d_in.chunks,
                compression=d_in.compression, compression_opts=d_in.compression_opts)
            copy_attrs(d_in, d_out)
            assert d_out.shape == (n_keep,) + d_in.shape[1:] and d_out.dtype == d_in.dtype, path
            del arr

        if mode != "dijet":
            for r in REGIONS:
                p = REGION_FLAG_PATH.format(r)
                g = f_out.require_group(os.path.dirname(p))
                g.create_dataset(os.path.basename(p), data=region_flags[r][keep])

        f_out.attrs["preselection_mode"] = mode
        f_out.attrs["preselection_paper"] = (
            "arXiv:2206.09997 (CMS-EXO-21-010)" if mode == "dijet"
            else "arXiv:1810.10092 (CMS-EXO-17-030), Table 2")
        f_out.attrs["preselection_source_file"] = input_path
        f_out.attrs["preselection_steps"] = json.dumps(cut_definitions(mode))
        if mode != "dijet":
            f_out.attrs["preselection_envelope_region"] = ENVELOPE_REGION
            f_out.attrs["preselection_regions"] = json.dumps(
                {str(r): c for r, c in REGIONS.items()})
            f_out.attrs["preselection_region_flags"] = [
                REGION_FLAG_PATH.format(r) for r in REGIONS]
        f_out.attrs["preselection_n_events_before"] = int(len(keep))
        f_out.attrs["preselection_n_events_after"] = n_keep
        f_out.attrs["preselection_cutflow"] = json.dumps(cutflow)
        f_out.attrs["preselection_created"] = datetime.datetime.now().isoformat(timespec="seconds")
        f_out.attrs["preselection_generated_by"] = os.path.abspath(__file__)
    os.replace(tmp_path, output_path)
    print(f"Wrote {output_path}: {n_keep} of {len(keep)} events, "
          f"{len(paths) + (0 if mode == 'dijet' else len(REGIONS))} datasets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=["trijet", "dijet"], default="trijet",
                        help="trijet (default): the arXiv:1810.10092 region-1 envelope; "
                             "dijet: the old arXiv:2206.09997 selection, for reference")
    parser.add_argument("--dry-run", action="store_true",
                        help="compute and print the cut flow only, write nothing")
    args = parser.parse_args()
    mode = args.mode
    if mode == "dijet":
        octet_dir = "/maad-vol/data/combined_ak4_qcd_octet_run3_after_pre_selection_dataset"
        if octet_dir not in sys.path:
            sys.path.insert(0, octet_dir)

    splits = {
        "train": (
            os.path.join(INPUT_DIR, "unweighted_combined_train_ak4_qcd_gluino_run3.h5"),
            os.path.join(OUTPUT_DIR,
                         f"combined_train_ak4_qcd_gluino_run3_after_preselection_{mode}.h5")),
        "test": (
            os.path.join(INPUT_DIR, "unweighted_combined_test_ak4_qcd_gluino_run3.h5"),
            os.path.join(OUTPUT_DIR,
                         f"combined_test_ak4_qcd_gluino_run3_after_preselection_{mode}.h5")),
    }

    print(f"Pre-selection mode: {mode}")
    if mode != "dijet":
        print(f"Envelope: region {ENVELOPE_REGION}; all four region flags are stored per event.")
        for r, c in REGIONS.items():
            print(f"  region {r}  {c['mass_range_gev'][0]:>4}-{c['mass_range_gev'][1]:<4} GeV  "
                  f"jet pT > {c['jet_pt_min_gev']:>5.0f}  HT > {c['ht_min_gev']:>5.0f}  "
                  f"6th jet pT > {c['sixth_jet_pt_min_gev']:>5.0f}   [{c['trigger']}]")
    for key, value in cut_definitions(mode).items():
        print(f"  {key:16s} {value}")

    results, breakdowns = {}, {}
    for split, (input_path, output_path) in splits.items():
        print(f"[{split}] computing pre-selection mask for {input_path}")
        keep, region_flags, cutflow = compute_mask(input_path, mode)
        results[split] = cutflow
        for name, flow in cutflow.items():
            frac = flow["sixth_jet"] / flow["input"] if flow["input"] else float("nan")
            print(f"  {name:15s} " + "  ".join(f"{s}={flow[s]}" for s in STEPS)
                  + f"  kept={frac:.4f}")
        if mode != "dijet":
            with h5py.File(input_path, "r") as f:
                labels = f[SIGNAL_LABEL_PATH][...]
                masses = f["TARGETS/go1/ms"][...]
            breakdowns[split] = region_breakdown(keep, region_flags, labels, masses)
            for r, d in breakdowns[split].items():
                print(f"  {r}: {d['n_total']} events "
                      f"({d['n_gluino']} gluino / {d['n_qcd']} QCD), "
                      f"{d['n_gluino_in_its_mass_band']} gluino inside {d['mass_range_gev']} GeV")
        if not args.dry_run:
            write_filtered(input_path, output_path, keep, region_flags, cutflow, mode)
        del keep, region_flags

    if args.dry_run:
        return

    cutflow_out = os.path.join(OUTPUT_DIR, f"preselection_cutflow_{mode}.csv")
    with open(cutflow_out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class", *STEPS, "fraction_kept"])
        for split, cutflow in results.items():
            for name, flow in cutflow.items():
                frac = flow["sixth_jet"] / flow["input"] if flow["input"] else float("nan")
                writer.writerow([split, name, *(flow[s] for s in STEPS), f"{frac:.6f}"])

    manifest_out = os.path.join(OUTPUT_DIR, f"preselection_manifest_{mode}.json")
    manifest = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "generated_by": os.path.abspath(__file__),
        "mode": mode,
        "paper": ("arXiv:2206.09997 (CMS-EXO-21-010)" if mode == "dijet"
                  else "arXiv:1810.10092 (CMS-EXO-17-030), Table 2"),
        "numpy_version": np.__version__,
        "h5py_version": h5py.__version__,
        "cuts": cut_definitions(mode),
        "jet_abs_eta_max": JET_ABS_ETA_MAX,
        "min_jets": MIN_JETS,
        "envelope_region": None if mode == "dijet" else ENVELOPE_REGION,
        "regions": None if mode == "dijet" else {str(r): c for r, c in REGIONS.items()},
        "region_flags": None if mode == "dijet" else [
            REGION_FLAG_PATH.format(r) for r in REGIONS],
        "region_breakdown": breakdowns or None,
        "not_applied": (
            "The Table 2 discriminants D^2[(6,3)+(3,2)], A_m, Delta and D^2[3,2]: "
            "these are the analysis-level cuts SPANet is meant to replace."),
        "outputs": {
            split: {"input": splits[split][0], "output": splits[split][1],
                    "cutflow": results[split]}
            for split in splits
        },
    }
    with open(manifest_out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_out} and {cutflow_out}")


if __name__ == "__main__":
    main()
