"""
Combine AK4 RPV-gluino signal and AK4 QCD background files into a single unweighted
train file and a single unweighted test file, for the pairs-of-trijets analysis.

This is the gluino counterpart of
``/maad-vol/data/combined_ak4_qcd_octet_run3_data/combine_split_ak4_qcd_octet.py``
and keeps that script's conventions (95/5 per-file split, provenance stamp, one
fixed-seed shuffle, dataset-at-a-time streaming, .tmp + rename).

Inputs:
  /maad-vol/data/gluino_ak4_run3/gluino_mgo_*.h5     (11 mass points, 500-1500 GeV)
  /maad-vol/data/qcd_ak4_run3/qcd_pthatmin_*.h5      (20 pthat bins,  4.95M events)
  /maad-vol/data/qcd_ak4_run3/qcd_1.6M_pthatmin_*.h5 (20 pthat bins, 19.81M events)

  The first QCD set is the one combined_ak4_qcd_octet_run3_data used. The second
  is added because the CMS pairs-of-trijets regions (arXiv:1810.10092, Table 2)
  are far harder on QCD than the dijet selection ever was -- region 3 keeps
  ~0.2-1% of QCD and region 4 ~0.03-0.3%, so 4.95M input events leave only
  thousands in the tight regions. The remaining ``qcd_2M_runs*`` productions
  (9 x 24.8M) are still available in the same folder if even that is too thin.

  The xsec_err_*.dat files are not used -- this combination is unweighted.

Target-schema unification (the one real difference from the octet script):
  The QCD files were produced for the dijet analysis, so they carry the octet
  targets ``TARGETS/s1``/``s2`` (two jets per resonance) and no gluino targets.
  The gluino files carry ``TARGETS/go1``/``go2`` (three jets per resonance) and no
  octet targets.  Everything else -- all 38 ``INPUTS/...`` datasets and
  ``TARGETS/gs1``/``gs2`` -- is present in both with identical shape and dtype.

  The output therefore uses the GLUINO schema:
    - the 46 common datasets are copied from whichever file an event came from;
    - ``TARGETS/go1``/``go2`` are synthesised for QCD events as "no resonance":
      mask=False, q1=q2=q3=-1, ms=pt=-1.0.  This is byte-for-byte the convention
      the QCD files already use for their own unmatched ``s1``/``s2`` targets
      (verified: mask all False, index fields all -1, ms/pt all -1.0);
    - the QCD-only ``TARGETS/s1``/``s2`` are dropped, since a dijet target is
      meaningless for trijet assignment and SPANet reads only the targets its
      event .yaml declares.

Every event is additionally stamped at CLASSIFICATIONS/EVENT/signal_category
(1 = gluino signal file, 0 = QCD file), assigned per input file before the
shuffle, since file identity is not recoverable afterwards.

Memory: one dataset path is processed at a time (read that path from every input
file, concatenate, permute, write), so peak memory is roughly twice the largest
single dataset (INPUTS/Jets/* at ~15M x 10 float32, i.e. ~0.6 GiB), well inside
the 30 GiB pod limit.
"""

import datetime
import glob
import json
import os

import h5py
import numpy as np

GLUINO_DIR = "/maad-vol/data/gluino_ak4_run3"
QCD_DIR = "/maad-vol/data/qcd_ak4_run3"
OUTPUT_DIR = "/maad-vol/data/combined_ak4_qcd_gluino_run3_data"
TRAIN_OUT = os.path.join(OUTPUT_DIR, "unweighted_combined_train_ak4_qcd_gluino_run3.h5")
TEST_OUT = os.path.join(OUTPUT_DIR, "unweighted_combined_test_ak4_qcd_gluino_run3.h5")
MANIFEST_OUT = os.path.join(OUTPUT_DIR, "combine_manifest.json")

TRAIN_FRACTION = 0.95
SHUFFLE_SEED = 20261218  # fixed for reproducibility; recorded in the outputs and manifest

SIGNAL_LABEL_PATH = "CLASSIFICATIONS/EVENT/signal_category"
SIGNAL_LABEL = 1
BACKGROUND_LABEL = 0

# Gluino resonance targets, absent from the QCD files and synthesised for them.
GLUINO_TARGETS = ("TARGETS/go1", "TARGETS/go2")
# Value written for a QCD event in each synthesised field, by leaf name.
# Matches the convention the QCD files use for their own unmatched s1/s2 targets.
UNMATCHED_FILL = {"mask": False, "q1": -1, "q2": -1, "q3": -1, "ms": -1.0, "pt": -1.0}


def path_join_h5(*parts):
    parts = [p.strip("/") for p in parts if p is not None]
    return "/".join(parts)


def discover_dataset_paths(group, path=""):
    """Recursively list every dataset path under an h5py group."""
    paths = []
    for key in group:
        item = group[key]
        full_path = path_join_h5(path, key)
        if isinstance(item, h5py.Dataset):
            paths.append(full_path)
        elif isinstance(item, h5py.Group):
            paths.extend(discover_dataset_paths(item, full_path))
    return paths


def is_synthesised(dset_path):
    """True for the gluino targets that QCD files do not have."""
    return any(dset_path.startswith(t + "/") for t in GLUINO_TARGETS)


# QCD productions to include, by filename prefix. All have the same schema.
# Available but unused: qcd_2M_runs100to199 ... qcd_2M_runs900to999 (9 x ~24.8M).
QCD_PREFIXES = ("qcd_pthatmin_", "qcd_1.6M_pthatmin_")


def collect_input_files():
    gluino_files = sorted(glob.glob(os.path.join(GLUINO_DIR, "gluino_mgo_*.h5")))
    qcd_files = []
    for prefix in QCD_PREFIXES:
        found = sorted(glob.glob(os.path.join(QCD_DIR, prefix + "*.h5")))
        if not found:
            raise RuntimeError(f"No QCD files matched prefix {prefix!r} in {QCD_DIR}")
        qcd_files.extend(found)
    return gluino_files, qcd_files


def validate_inputs(labeled_files, dataset_paths, reference_file):
    """Check every file carries the dataset paths it is expected to, with matching
    shape past axis 0 and dtype, and a consistent event count. Returns per-file
    event counts and the train split index."""
    with h5py.File(reference_file, "r") as f0:
        reference = {p: (f0[p].shape[1:], f0[p].dtype) for p in dataset_paths}

    required_common = [p for p in dataset_paths if not is_synthesised(p)]

    file_info = []
    for fname, label in labeled_files:
        # Signal files must have every output path; QCD files only the common ones.
        expected = dataset_paths if label == SIGNAL_LABEL else required_common
        with h5py.File(fname, "r") as f_in:
            found = set(discover_dataset_paths(f_in))
            missing = set(expected) - found
            if missing:
                raise RuntimeError(f"{fname} is missing expected datasets: {sorted(missing)}")
            n_events = f_in[expected[0]].shape[0]
            for p in expected:
                d = f_in[p]
                if d.shape[0] != n_events:
                    raise RuntimeError(
                        f"Leading dimension mismatch for '{p}' in {fname}: "
                        f"{d.shape[0]} vs expected {n_events}"
                    )
                if (d.shape[1:], d.dtype) != reference[p]:
                    raise RuntimeError(
                        f"Shape/dtype mismatch for '{p}' in {fname}: "
                        f"{(d.shape[1:], d.dtype)} vs {reference[p]}"
                    )
        split_idx = int(n_events * TRAIN_FRACTION)
        file_info.append({
            "file": fname,
            "signal_category": label,
            "n_events": n_events,
            "n_train": split_idx,
            "n_test": n_events - split_idx,
        })
    return file_info


def synthetic_slice(dset_path, n_rows, trailing_shape, dtype):
    """The 'no resonance' block written for QCD events of a gluino target."""
    leaf = dset_path.rsplit("/", 1)[-1]
    if leaf not in UNMATCHED_FILL:
        raise RuntimeError(f"No unmatched fill value defined for '{dset_path}'")
    return np.full((n_rows,) + tuple(trailing_shape), UNMATCHED_FILL[leaf], dtype=dtype)


def read_slices(file_info, dset_path, split, trailing_shape, dtype):
    """Read one dataset path from every input file and return the train or test
    slices, concatenated in input-file order. QCD files get a synthetic block for
    the gluino targets they do not carry."""
    key = "n_train" if split == "train" else "n_test"
    pieces = []
    for info in file_info:
        n_rows = info[key]
        if is_synthesised(dset_path) and info["signal_category"] == BACKGROUND_LABEL:
            pieces.append(synthetic_slice(dset_path, n_rows, trailing_shape, dtype))
            continue
        with h5py.File(info["file"], "r") as f_in:
            d = f_in[dset_path]
            pieces.append(d[: info["n_train"]] if split == "train" else d[info["n_train"]:])
    return np.concatenate(pieces, axis=0)


def label_slices(file_info, split):
    key = "n_train" if split == "train" else "n_test"
    return np.concatenate(
        [np.full((info[key],), info["signal_category"], dtype=np.int64) for info in file_info]
    )


def write_combined(file_info, dataset_paths, schema, split, permutation, output_filename):
    tmp_filename = output_filename + ".tmp"
    with h5py.File(tmp_filename, "w") as f_out:
        for full_path in dataset_paths + [SIGNAL_LABEL_PATH]:
            if full_path == SIGNAL_LABEL_PATH:
                arr = label_slices(file_info, split)
            else:
                trailing_shape, dtype = schema[full_path]
                arr = read_slices(file_info, full_path, split, trailing_shape, dtype)
            if arr.shape[0] != len(permutation):
                raise RuntimeError(
                    f"'{full_path}' has {arr.shape[0]} rows, expected {len(permutation)}"
                )
            arr = arr[permutation]

            parts = full_path.strip("/").split("/")
            g = f_out
            for p in parts[:-1]:
                g = g.require_group(p)
            g.create_dataset(parts[-1], data=arr)
            del arr
            print(f"  [{split}] wrote {full_path}", flush=True)

        f_out.attrs["shuffle_seed"] = SHUFFLE_SEED
        f_out.attrs["shuffle_rng"] = (
            "numpy.random.default_rng(shuffle_seed); train permutation drawn first, then test"
        )
        f_out.attrs["split"] = split
        f_out.attrs["train_fraction"] = TRAIN_FRACTION
        f_out.attrs["input_files"] = [info["file"] for info in file_info]
        f_out.attrs["input_signal_category"] = [info["signal_category"] for info in file_info]
        f_out.attrs["input_n_events"] = [
            info["n_train" if split == "train" else "n_test"] for info in file_info
        ]
        f_out.attrs["target_schema"] = "gluino (TARGETS/go1, go2); QCD events filled unmatched"
        f_out.attrs["synthesised_for_qcd"] = list(GLUINO_TARGETS)
        f_out.attrs["dropped_from_qcd"] = ["TARGETS/s1", "TARGETS/s2"]
        f_out.attrs["created"] = datetime.datetime.now().isoformat(timespec="seconds")
        f_out.attrs["generated_by"] = os.path.abspath(__file__)

    os.replace(tmp_filename, output_filename)
    print(f"Wrote {output_filename}: {len(permutation)} events, {len(dataset_paths) + 1} datasets.")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    gluino_files, qcd_files = collect_input_files()
    if not gluino_files or not qcd_files:
        raise RuntimeError(
            f"Expected both signal and background inputs, found {len(gluino_files)} gluino "
            f"and {len(qcd_files)} QCD files."
        )
    labeled_files = (
        [(f, SIGNAL_LABEL) for f in gluino_files]
        + [(f, BACKGROUND_LABEL) for f in qcd_files]
    )

    print(f"Found {len(gluino_files)} gluino signal files and {len(qcd_files)} QCD files.")
    print(f"Shuffle seed: {SHUFFLE_SEED}")

    # The output schema is the gluino one.
    with h5py.File(gluino_files[0], "r") as f0:
        dataset_paths = discover_dataset_paths(f0)
        schema = {p: (f0[p].shape[1:], f0[p].dtype) for p in dataset_paths}
    if SIGNAL_LABEL_PATH in dataset_paths:
        raise RuntimeError(f"Input files already contain {SIGNAL_LABEL_PATH}; refusing to overwrite it.")

    n_synth = sum(1 for p in dataset_paths if is_synthesised(p))
    print(f"Output schema: {len(dataset_paths)} datasets "
          f"({n_synth} synthesised for QCD events), plus {SIGNAL_LABEL_PATH}.")

    file_info = validate_inputs(labeled_files, dataset_paths, gluino_files[0])
    for info in file_info:
        print(f" - {info['file']}: {info['n_events']} events "
              f"({info['n_train']} train / {info['n_test']} test), "
              f"signal_category={info['signal_category']}")

    n_train = sum(info["n_train"] for info in file_info)
    n_test = sum(info["n_test"] for info in file_info)
    n_train_sig = sum(i["n_train"] for i in file_info if i["signal_category"] == SIGNAL_LABEL)
    n_train_bkg = n_train - n_train_sig
    print(f"train: {n_train} events ({n_train_sig} gluino / {n_train_bkg} QCD)")
    print(f"test : {n_test} events")

    rng = np.random.default_rng(SHUFFLE_SEED)
    train_permutation = rng.permutation(n_train)
    test_permutation = rng.permutation(n_test)

    write_combined(file_info, dataset_paths, schema, "train", train_permutation, TRAIN_OUT)
    write_combined(file_info, dataset_paths, schema, "test", test_permutation, TEST_OUT)

    manifest = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "generated_by": os.path.abspath(__file__),
        "shuffle_seed": SHUFFLE_SEED,
        "shuffle_rng": "numpy.random.default_rng(shuffle_seed); train permutation drawn first, then test",
        "numpy_version": np.__version__,
        "h5py_version": h5py.__version__,
        "train_fraction": TRAIN_FRACTION,
        "split_rule": "per input file: first floor(n * train_fraction) events -> train, remainder -> test",
        "signal_label_path": SIGNAL_LABEL_PATH,
        "target_schema": "gluino (TARGETS/go1, go2)",
        "synthesised_for_qcd": {t: UNMATCHED_FILL for t in GLUINO_TARGETS},
        "dropped_from_qcd": ["TARGETS/s1", "TARGETS/s2"],
        "qcd_selection": {"prefixes": list(QCD_PREFIXES), "n_files": len(
            [i for i in file_info if i["signal_category"] == BACKGROUND_LABEL])},
        "outputs": {
            "train": {"file": TRAIN_OUT, "n_events": n_train,
                      "n_gluino": n_train_sig, "n_qcd": n_train_bkg},
            "test": {"file": TEST_OUT, "n_events": n_test},
        },
        "inputs": file_info,
    }
    with open(MANIFEST_OUT, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
