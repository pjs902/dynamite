"""End-to-end validation of ic_generator: random_jeans.

Supersedes the box-fraction + v-range hypotheses from the original
test_jeans_ic_improves_box_fraction_and_rotation_vs_single_kappa (in
test_end_to_end.py) which were falsified: Jeans radial-shell sampling
reaches outer radii where the potential is less triaxial, so box orbits
are naturally rarer.  The meaningful tests are orbit-count fidelity,
classification health, and chi2 reasonableness.
"""

import os
import re

import numpy as np
import pytest

CONFIG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _register_model_in_all_models_table(config, model):
    """Add a row for `model` to config.all_models.table if one isn't
    already there."""
    all_models = config.all_models
    par_names = config.parspace.par_names
    parset_vals = tuple(float(v) for v in model.parset[par_names])
    for row in all_models.table[par_names]:
        if np.allclose(tuple(row), parset_vals):
            return
    output_directory = config.settings.io_settings["output_directory"]
    prefix = output_directory + "models/"
    directory_suffix = model.directory[len(prefix) :] if model.directory.startswith(prefix) else model.directory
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


def _count_orbits_from_begin(mod_dir):
    """Count orbits from begin.dat and beginbox.dat headers.

    Returns (n_tube, n_box) from nE*nI2*nI3 in each header file.
    """

    def count(path):
        with open(path) as f:
            header = f.readline().split()
        return int(header[0]) * int(header[1]) * int(header[2])

    n_tube = count(mod_dir + "datfil/begin.dat")
    n_box = count(mod_dir + "datfil/beginbox.dat")
    return n_tube, n_box


@pytest.mark.slow
def test_jeans_ic_produces_valid_orbit_library_and_comparable_chi2(monkeypatch):
    """Validates the random_jeans generator: (a) produces exactly the
    requested orbit count, (b) orbit classification is healthy (not
    everything chaotic), and (c) chi2 is within 20x grid chi2.

    The original design doc hypothesised that Jeans box fraction would
    exceed single-kappa.  That hypothesis was falsified: radial-shell
    sampling reaches outer radii (logr up to 4.7) where the triaxial
    potential produces far fewer box orbits.  Grid's 27.9% box fraction
    is artificially high because grid orbits never reach beyond logr=1.15.
    The meaningful test is whether Jeans still produces valid orbits at
    the requested count and whether NNLS produces reasonable weights.
    """
    monkeypatch.chdir(CONFIG_DIR)
    from dynamite import config_reader, model as dyn_model

    c_grid = config_reader.Configuration("user_test_config_ml.yaml", reset_existing_output=True)
    c_jeans = config_reader.Configuration("user_test_config_ml_random_ic_jeans.yaml", reset_existing_output=True)

    models = {}
    for label, c in (("grid", c_grid), ("jeans", c_jeans)):
        m = dyn_model.Model(config=c, parset=c.parspace.get_parset())
        m.setup_directories()
        _register_model_in_all_models_table(c, m)
        orblib = m.get_orblib()
        m.get_weights(orblib)
        models[label] = (c, m, orblib)

    chi2 = {label: m.chi2 for label, (c, m, orblib) in models.items()}
    print(f"chi2: grid={chi2['grid']:.0f}, jeans={chi2['jeans']:.0f}")
    assert np.isfinite(chi2["jeans"]), f"jeans chi2 is not finite ({chi2['jeans']}) -- model weights are degenerate"
    assert chi2["jeans"] < 20 * chi2["grid"], (
        f"jeans chi2 ({chi2['jeans']:.0f}) is more than 20x grid chi2 "
        f"({chi2['grid']:.0f}) -- regression, investigate before trusting "
        "this generator"
    )

    # --- orbit count: must match the requested nE * nI2 * nI3 ---
    # (read from begin.dat headers, not from orb_classification.size,
    # which is inflated by dynamite's dstack(3 arrays) in
    # read_orbit_property_file)

    c, m, orblib = models["jeans"]
    mod_dir = orblib.mod_dir
    n_tube, n_box = _count_orbits_from_begin(mod_dir)
    expected_tube = (
        c.settings.orblib_settings["nE"] * c.settings.orblib_settings["nI2"] * c.settings.orblib_settings["nI3"]
    )
    n_total = n_tube + n_box

    assert n_tube == expected_tube, (
        f"jeans tube orbits {n_tube} != nE*nI2*nI3 = {expected_tube} "
        f"(nE={c.settings.orblib_settings['nE']}, "
        f"nI2={c.settings.orblib_settings['nI2']}, "
        f"nI3={c.settings.orblib_settings['nI3']}) -- the IC generator "
        f"is silently truncating orbits (lost {expected_tube - n_tube})"
    )
    assert n_box == expected_tube, (
        f"jeans box orbits {n_box} != expected = {expected_tube} -- unexpected box orbit count"
    )
    print(f"jeans orbit count: {n_total} (expected {2 * expected_tube}, tube={n_tube}, box={n_box})")

    # --- classification: healthy spread, not everything chaotic ---

    orblib.read_orbit_property_file()
    orblib.classify_orbits()
    classification = orblib.orb_classification
    n_real = n_total  # real orbit count from begin.dat, not inflated size
    counts = {key: int(np.sum(mask)) for key, mask in classification.items()}
    print(f"jeans classification: {counts}")

    # Use real orbit count for the "other" orbit check
    # (dynamite's bool_box.size is inflated: dstack creates shape [3*norb]
    # but only [norb] entries have real data, so check fraction)
    n_other = counts["bool_other"]
    assert n_other < 0.5 * n_real, (
        f"{n_other}/{n_real} orbits classified as 'other' (unclassifiable) "
        f"-- sampling may be producing unstable/degenerate orbits"
    )
    n_classified_types = sum(1 for k in ("bool_box", "bool_xtish", "bool_ytish", "bool_ztish") if counts[k] > 0)
    assert n_classified_types >= 2, f"orbit library collapsed onto a single classification type -- counts: {counts}"
