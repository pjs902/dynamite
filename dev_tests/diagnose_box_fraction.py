#!/usr/bin/env python
"""Diagnose box-orbit fraction differences between IC generators.

Uses dynamite's LegacyOrbitLibrary API to read orbit properties and
classifications directly from the integration outputs.

For each of the three output directories:
  dev_tests/NGC6278_output/          (grid generator)
  dev_tests/NGC6278_output_random_ic/ (random_ic, kappa=0.6)
  dev_tests/NGC6278_output_jeans/     (random_jeans, 5 regimes)

Uses dynamite's classify_orbits() which buckets each orbit into:
  - box: L**2 < lthresh
  - xtish: Lx dominant
  - ytish: Ly dominant
  - ztish: Lz dominant
  - other: chaotic-looking / no dominant component

Prints TOTAL counts and a radial-bin table comparing box fractions.
"""

import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message="Vorbis")

import dynamite as dyn
import numpy as np
from dynamite import model as dyn_model

# ── configs ─────────────────────────────────────────────────────────────
CONFIGS = {
    "grid": "user_test_config_ml.yaml",
    "random_ic": "user_test_config_ml_random_ic.yaml",
    "jeans": "user_test_config_ml_random_ic_jeans.yaml",
}

# Radial bins matching dynamite's internal units (same as logrmin/logrmax in configs)
LOGRMIN = -0.101275
LOGRMAX = 1.99123
NBINS = 5


def _register_model(c, model):
    """Register a model row in all_models if not already present."""
    all_models = c.all_models
    par_names = c.parspace.par_names
    parset_vals = tuple(float(v) for v in model.parset[par_names])
    for row in all_models.table[par_names]:
        if np.allclose(tuple(row), parset_vals):
            return
    output_directory = c.settings.io_settings["output_directory"]
    prefix = output_directory + "models/"
    directory_suffix = model.directory[len(prefix) :]
    row = list(parset_vals)
    for col in all_models.table.colnames[len(par_names) :]:
        if col == "time_modified":
            row.append(str(np.datetime64("now", "s")))
        elif col == "which_iter":
            row.append(0)
        elif col == "directory":
            row.append(directory_suffix)
        elif col in ("orblib_done", "weights_done", "all_done"):
            row.append(False)
        else:
            row.append(np.nan)
    all_models.table.add_row(row)


def load_orbit_data(config_file):
    """Load orbit properties and classification from dynamite API."""
    c = dyn.config_reader.Configuration(config_file, reset_existing_output=False)
    parset = c.parspace.get_parset()
    model = dyn_model.Model(config=c, parset=parset)
    _register_model(c, model)
    orblib = model.get_orblib()
    orblib.read_orbit_property_file()
    orblib.classify_orbits()

    props = orblib.orb_properties
    r = np.asarray(props["r"].value).ravel()
    Lx = np.asarray(props["Lx"].value).ravel()
    Ly = np.asarray(props["Ly"].value).ravel()
    Lz = np.asarray(props["Lz"].value).ravel()
    classifications = orblib.orb_classification
    n_total = len(r)

    return {
        "config": c,
        "r": r,
        "Lx": Lx,
        "Ly": Ly,
        "Lz": Lz,
        "class_box": classifications["bool_box"],
        "class_xtish": classifications["bool_xtish"],
        "class_ytish": classifications["bool_ytish"],
        "class_ztish": classifications["bool_ztish"],
        "class_other": classifications["bool_other"],
        "n_total": n_total,
        "n_tube": n_total - int(classifications["bool_box"].sum()),
    }


def make_bin_mask(arr, bin_idx, n_bins, lo, hi):
    if bin_idx < n_bins - 1:
        return (arr >= lo) & (arr < hi)
    else:
        return (arr >= lo) & (arr <= hi)


def main():
    print("=" * 88)
    print("BOX ORBIT DIAGNOSIS BY RADIAL BIN")
    print("Source: dynamite LegacyOrbitLibrary orbit properties + classification")
    print("=" * 88)
    print("Radial range (config logrmin/logrmax): logr [{:.5f}, {:.5f}]".format(LOGRMIN, LOGRMAX))
    print()

    all_data = {}
    for label, cfg_file in CONFIGS.items():
        print("--- {} ---".format(label.upper()))
        data = load_orbit_data(cfg_file)
        n = data["n_total"]
        n_box = int(data["class_box"].sum())
        n_xtish = int(data["class_xtish"].sum())
        n_ytish = int(data["class_ytish"].sum())
        n_ztish = int(data["class_ztish"].sum())
        n_other = int(data["class_other"].sum())
        box_frac = n_box / n if n > 0 else 0

        print("  n_total = {} (tube + box)".format(n))
        r_nonzero = data["r"][data["r"] > 0]
        if len(r_nonzero) > 0:
            print(
                "  r (integration): [{:.4f}, {:.4f}]  logr: [{:.3f}, {:.3f}]".format(
                    r_nonzero.min(), data["r"].max(), np.log10(r_nonzero.min()), np.log10(data["r"].max())
                )
            )
        print(
            "  Classification: box={}, xtish={}, ytish={}, ztish={}, other={}".format(
                n_box, n_xtish, n_ytish, n_ztish, n_other
            )
        )
        print("  TOTAL box fraction: {:.4f} ({}/{})".format(box_frac, n_box, n))

        all_data[label] = data
        print()

    # ── Step 1: Radial-bin breakdown per generator ──────────────────────
    print("=" * 88)
    print("STEP 1: RADIAL-BIN BREAKDOWN (per generator)")
    print("=" * 88)

    log_edges = np.linspace(LOGRMIN, LOGRMAX, NBINS + 1)
    bin_labels = []
    for i in range(NBINS):
        lo, hi = log_edges[i], log_edges[i + 1]
        suffix = "]" if i == NBINS - 1 else ")"
        bin_labels.append("[{:.2f}, {:.2f}{}".format(lo, hi, suffix))

    for label in all_data:
        d = all_data[label]
        r = d["r"]
        n_total = d["n_total"]
        print("\n--- {} (n_total={}) ---".format(label, n_total))
        print("  {:<22s} {:>7s} {:>7s} {:>10s}".format("bin (r)", "n_total", "n_box", "box_frac"))
        print("  {:<22s} {:>7s} {:>7s} {:>10s}".format("-" * 22, "-" * 7, "-" * 7, "-" * 10))
        for i in range(NBINS):
            r_lo = 10 ** log_edges[i]
            r_hi = 10 ** log_edges[i + 1]
            mask = make_bin_mask(r, i, NBINS, r_lo, r_hi)
            n_bin = int(mask.sum())
            n_box_bin = int(d["class_box"][mask].sum())
            frac = n_box_bin / n_bin if n_bin > 0 else 0
            print("  {:<22s} {:>7d} {:>7d} {:>10.4f}".format(bin_labels[i], n_bin, n_box_bin, frac))

    # ── Step 2: Side-by-side comparison ────────────────────────────────
    print("\n")
    print("=" * 88)
    print("STEP 2: SIDE-BY-SIDE RADIAL-BIN COMPARISON")
    print("=" * 88)

    header = "BIN (r)             |"
    for label in all_data:
        header += " {:>10s} n | {:>10s} frac |".format(label, label)
    print("\n{}".format(header))
    print("-" * len(header))

    for i in range(NBINS):
        r_lo = 10 ** log_edges[i]
        r_hi = 10 ** log_edges[i + 1]
        line = "r=[{:.2f}-{:.2f}]     |".format(r_lo, r_hi)
        for label in all_data:
            d = all_data[label]
            m = make_bin_mask(d["r"], i, NBINS, r_lo, r_hi)
            n_bin = int(m.sum())
            n_box_bin = int(d["class_box"][m].sum())
            frac = n_box_bin / n_bin if n_bin > 0 else 0
            line += " {:>10d} | {:>10.4f} |".format(n_bin, frac)
        print(line)

    # ── Step 3: Total summary ──────────────────────────────────────────
    print("\n")
    print("=" * 88)
    print("STEP 3: TOTAL SUMMARY")
    print("=" * 88)
    print(
        "\n  {:<12s} {:>8s} {:>8s} {:>10s} | {:>8s} {:>8s} {:>8s} {:>10s}".format(
            "label", "n_total", "n_box", "box_frac", "xtish", "ytish", "ztish", "other"
        )
    )
    print(
        "  {:<12s} {:>8s} {:>8s} {:>10s} | {:>8s} {:>8s} {:>8s} {:>10s}".format(
            "-" * 12, "-" * 8, "-" * 8, "-" * 10, "-" * 8, "-" * 8, "-" * 8, "-" * 10
        )
    )
    for label in all_data:
        d = all_data[label]
        print(
            "  {:<12s} {:>8d} {:>8d} {:>10.4f} | {:>8d} {:>8d} {:>8d} {:>10d}".format(
                label,
                d["n_total"],
                int(d["class_box"].sum()),
                d["class_box"].sum() / d["n_total"] if d["n_total"] > 0 else 0,
                int(d["class_xtish"].sum()),
                int(d["class_ytish"].sum()),
                int(d["class_ztish"].sum()),
                int(d["class_other"].sum()),
            )
        )

    # ── Step 4: Orbclass.out file comparison (from file contents) ────────
    print("\n")
    print("=" * 88)
    print("STEP 4: BEGIN.DAT POSITION RADIAL DISTRIBUTION")
    print("=" * 88)
    print("\n  begin.dat r-coordinates are in km (Fortran output units).")
    print("  Converting to dynamite units via dynamite's API.\n")

    for label in CONFIGS:
        c = all_data[label]["config"]
        orblib_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            c.settings.io_settings["output_directory"],
            "models",
            "orblib_000_000",
            "datfil",
        )
        begin_path = os.path.join(orblib_dir, "begin.dat")
        beginbox_path = os.path.join(orblib_dir, "beginbox.dat")

        nE = c.settings.orblib_settings["nE"]
        logrmin_cfg = c.settings.orblib_settings["logrmin"]
        logrmax_cfg = c.settings.orblib_settings["logrmax"]

        print("--- {} (nE={}, logrmin={}, logrmax={}) ---".format(label, nE, logrmin_cfg, logrmax_cfg))

        # Count lines in begin.dat and beginbox.dat
        if os.path.exists(begin_path):
            with open(begin_path) as f:
                n_tube_lines = sum(1 for l in f if len(l) >= 200)
            print("  begin.dat: {} tube orbits".format(n_tube_lines))
        if os.path.exists(beginbox_path):
            with open(beginbox_path) as f:
                n_box_lines = sum(1 for l in f if len(l) >= 200)
            print("  beginbox.dat: {} box orbits".format(n_box_lines))

        # Read actual orbital radii from orbclass file via dynamite (already done above)
        d = all_data[label]
        r = d["r"]
        r_nonzero = r[r > 0]
        if len(r_nonzero) > 0:
            actual_logr_range = [np.log10(r_nonzero.min()), np.log10(r_nonzero.max())]
        else:
            actual_logr_range = [0, 0]
        print(
            "  Actual logr range of integrated orbits: [{:.3f}, {:.3f}]".format(
                actual_logr_range[0], actual_logr_range[1]
            )
        )
        print("  Note: Config wants logr=[{:.3f}, {:.3f}]".format(logrmin_cfg, logrmax_cfg))
        print()


if __name__ == "__main__":
    main()
