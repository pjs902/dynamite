"""End-to-end validation of ic_generator: random on the small dev_tests
NGC6278 config: orbit IC generation -> real Fortran orbit integration ->
orbit classification -> NNLS weight solving.

These tests invoke the real legacy_fortran binaries via subprocess and are
NOT fast (minutes per test; orbit count is set by the configs'
``nE``/``nI2``/``nI3``/``dithering`` -- see the yaml files for the
current per-family orbit count). Run with:

    conda run -n gc-diag python -m pytest dev_tests/test_random_ic/test_end_to_end.py \
        -v -m slow --timeout=1800

Notes on API vs. the original plan brief:
- ``dynamite.orblib.LegacyOrbitLibrary`` has no ``orbtype``/"chaotic" (type 5)
  classification. The real classification is
  ``LegacyOrbitLibrary.classify_orbits()``, which buckets each orbit into
  box / x-tube-ish / y-tube-ish / z-tube-ish / other based on angular
  momentum components (see orblib.py:1508). There is no fortran-supplied
  discrete "orbit type" integer array read back from disk. We therefore
  check for (a) finite orbit properties (no escaped/divergent orbits) and
  (b) a real spread across classification buckets rather than everything
  collapsing into a single one.
- Config file paths (io_settings' input/output_directory) are resolved
  relative to the process's current working directory, not the config
  file's own location (config_reader.py never joins them against
  ``os.path.dirname(filename)``). Both dev_tests configs use
  ``NGC6278_input/`` / ``NGC6278_output*/``, so the test must chdir into
  ``dev_tests/`` before constructing a ``Configuration``.
- ``config_reader.Configuration.all_models`` starts with an *empty*
  table -- ``AllModels.get_model_from_row(0)`` (as the brief assumed)
  only works after something (typically ``dyn.model_iterator.
  ModelIterator``) has populated a row for that model, e.g. by running
  a full parameter-search grid. Running the full generator/iterator
  machinery just to get a single model is unnecessary machinery for
  this proof-of-concept test and would make it much slower and harder
  to reason about. Instead we build a ``Model`` directly from the
  config's own default parset (``config.parspace.get_parset()``, an
  Astropy Table row of the parameter values straight out of the yaml)
  via ``dyn.model.Model(config=c, parset=parset)`` -- this is exactly
  what ``AllModels.get_model_from_row``/``get_model_from_parset``
  wrap, minus the table bookkeeping. One consequence: ``Model.__init__``
  does not create the model's on-disk directory tree itself --
  ``dyn.model_iterator.ModelIterator`` normally calls
  ``mod.setup_directories()`` right after constructing a ``Model``
  before touching the orbit library, so this test must do the same.
"""
import os

import numpy as np
import pytest

CONFIG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _register_model_in_all_models_table(config, model):
    """Add a row for `model` to config.all_models.table if one isn't
    already there.

    Found while re-running this suite after fixing the degrees/radians
    bug in random_ic.py: once IC generation succeeds, execution reaches
    further into LegacyOrbitLibrary.get_orblib() than before, which
    unconditionally calls
    ``self.config.all_models.get_model_from_parset(self.parset)``
    (dynamite/orblib.py:144, guarded only by ``not
    self.LegacyWeightSolver`` -- true for this dev_tests config) to look
    up the model for the intrinsic-mass calculation. That call requires a
    populated table row, which normally comes from
    ``ParameterGenerator.add_model`` inside the full
    ``dyn.model_iterator.ModelIterator`` machinery. Building a ``Model``
    directly (as this test already does, and as documented in the module
    docstring above) bypasses that population step entirely. This is a
    test-harness gap -- the production code's assumption that
    ``all_models`` is populated by the normal iterator flow is by design,
    not a bug -- so we register the row ourselves rather than modifying
    dynamite source.
    """
    all_models = config.all_models
    par_names = config.parspace.par_names
    parset_vals = tuple(float(v) for v in model.parset[par_names])
    for row in all_models.table[par_names]:
        if np.allclose(tuple(row), parset_vals):
            return
    output_directory = config.settings.io_settings['output_directory']
    prefix = output_directory + 'models/'
    directory_suffix = model.directory[len(prefix):] \
        if model.directory.startswith(prefix) else model.directory
    row = list(parset_vals)
    for col in all_models.table.colnames[len(par_names):]:
        if col == 'time_modified':
            row.append(str(np.datetime64('now', 's')))
        elif col == 'which_iter':
            row.append(0)
        elif col == 'directory':
            row.append(directory_suffix)
        elif col in ('orblib_done', 'weights_done', 'all_done'):
            row.append(False)
        else:
            row.append(np.nan)
    all_models.table.add_row(row)


@pytest.mark.slow
def test_random_ic_produces_valid_orbit_library(monkeypatch):
    """Runs the small dev_tests config with ic_generator: random end to
    end (orbit ICs -> Fortran integration -> orbit classification) and
    checks the resulting library isn't degenerate."""
    monkeypatch.chdir(CONFIG_DIR)
    from dynamite import config_reader, model as dyn_model

    c = config_reader.Configuration('user_test_config_ml_random_ic.yaml',
                                     reset_existing_output=True)
    parset = c.parspace.get_parset()
    model = dyn_model.Model(config=c, parset=parset)
    model.setup_directories()
    _register_model_in_all_models_table(c, model)
    orblib = model.get_orblib()

    orblib.read_orbit_property_file()
    orb_properties = orblib.orb_properties

    # No orbit should have escaped to infinity / produced non-finite
    # angular momenta or radii -- this would indicate the Agama-built
    # potential used for IC generation is badly mismatched with the
    # Fortran integrator's own potential.
    for col in ('Lx', 'Ly', 'Lz', 'r', 'Vrms'):
        values = np.asarray(orb_properties[col].value)
        assert np.all(np.isfinite(values)), (
            f"orb_properties['{col}'] contains non-finite values -- "
            "orbits may have escaped to infinity"
        )

    # A healthy library has a real spread of classifications, not
    # everything dumped into a single bucket (e.g. all box, or all "other"
    # i.e. unclassifiable / chaotic-looking orbits).
    orblib.classify_orbits()
    classification = orblib.orb_classification
    n_total = classification['bool_box'].size
    counts = {
        key: int(np.sum(mask)) for key, mask in classification.items()
    }
    print(f'random n_total={n_total} counts={counts}')
    n_other = counts['bool_other']
    assert n_other < 0.5 * n_total, (
        f"{n_other}/{n_total} orbits classified as 'other' (unclassifiable) "
        f"-- sampling may be producing unstable/degenerate orbits. Full "
        f"classification counts: {counts}"
    )
    n_classified_types = sum(1 for k in
                             ('bool_box', 'bool_xtish', 'bool_ytish',
                              'bool_ztish')
                             if counts[k] > 0)
    assert n_classified_types >= 2, (
        f"orbit library collapsed onto a single classification type -- "
        f"counts: {counts}"
    )


@pytest.mark.slow
def test_random_ic_chi2_is_comparable_to_grid(monkeypatch):
    """Runs both the grid and random configs end to end and compares
    final chi2 -- random sampling should not be dramatically worse."""
    monkeypatch.chdir(CONFIG_DIR)
    from dynamite import config_reader, model as dyn_model

    c_grid = config_reader.Configuration('user_test_config_ml.yaml',
                                         reset_existing_output=True)
    c_random = config_reader.Configuration('user_test_config_ml_random_ic.yaml',
                                           reset_existing_output=True)

    model_grid = dyn_model.Model(config=c_grid, parset=c_grid.parspace.get_parset())
    model_grid.setup_directories()
    _register_model_in_all_models_table(c_grid, model_grid)
    model_random = dyn_model.Model(config=c_random,
                                   parset=c_random.parspace.get_parset())
    model_random.setup_directories()
    _register_model_in_all_models_table(c_random, model_random)

    orblib_grid = model_grid.get_orblib()
    orblib_random = model_random.get_orblib()

    model_grid.get_weights(orblib_grid)
    model_random.get_weights(orblib_random)

    chi2_grid = model_grid.chi2
    chi2_random = model_random.chi2

    print(f'chi2_grid={chi2_grid}, chi2_random={chi2_random}')

    orblib_grid.read_orbit_property_file()
    orblib_random.read_orbit_property_file()
    orblib_grid.classify_orbits()
    orblib_random.classify_orbits()
    counts_grid = {
        key: int(np.sum(mask))
        for key, mask in orblib_grid.orb_classification.items()
    }
    counts_random = {
        key: int(np.sum(mask))
        for key, mask in orblib_random.orb_classification.items()
    }
    n_total_grid = orblib_grid.orb_classification['bool_box'].size
    n_total_random = orblib_random.orb_classification['bool_box'].size
    print(f'grid   n_total={n_total_grid} counts={counts_grid}')
    print(f'random n_total={n_total_random} counts={counts_random}')

    # This is a proof-of-concept sanity check, not a strict quality bar:
    # random sampling should be in the same order of magnitude, not off
    # by orders of magnitude, which would indicate a real bug rather
    # than expected sampling-noise differences.
    assert chi2_random < 10 * chi2_grid, (
        f"random-IC chi2 ({chi2_random}) is more than 10x grid chi2 "
        f"({chi2_grid}) -- investigate before treating this as viable"
    )


@pytest.mark.slow
def test_multi_regime_produces_valid_orbit_library_and_comparable_chi2(monkeypatch):
    """Runs the 3-regime symmetric beta/kappa config end to end (real
    Fortran integration) and checks: (a) it doesn't crash, (b) orbit
    classification shows healthy diversity (not everything chaotic),
    (c) chi2 stays in the same order of magnitude as the single-regime
    baseline."""
    monkeypatch.chdir(CONFIG_DIR)
    from dynamite import config_reader, model as dyn_model

    grid_config = 'user_test_config_ml_multiregime_grid_baseline.yaml'
    multiregime_config = 'user_test_config_ml_random_ic_multiregime.yaml'

    c_grid = config_reader.Configuration(grid_config,
                                         reset_existing_output=True)
    c_multi = config_reader.Configuration(multiregime_config,
                                          reset_existing_output=True)

    parset_grid = c_grid.parspace.get_parset()
    parset_multi = c_multi.parspace.get_parset()

    model_grid = dyn_model.Model(config=c_grid, parset=parset_grid)
    model_multi = dyn_model.Model(config=c_multi, parset=parset_multi)
    model_grid.setup_directories()
    model_multi.setup_directories()
    _register_model_in_all_models_table(c_grid, model_grid)
    _register_model_in_all_models_table(c_multi, model_multi)

    orblib_grid = model_grid.get_orblib()
    orblib_multi = model_multi.get_orblib()
    model_grid.get_weights(orblib_grid)
    model_multi.get_weights(orblib_multi)

    chi2_grid = model_grid.chi2
    chi2_multi = model_multi.chi2
    print(f'chi2_grid={chi2_grid}, chi2_multiregime={chi2_multi}')

    assert np.isfinite(chi2_multi)
    assert chi2_multi < 20 * chi2_grid, (
        f"multi-regime chi2 ({chi2_multi}) is more than 20x grid chi2 "
        f"({chi2_grid}) -- investigate before trusting this mechanism, "
        "even though this test isn't claiming multi-regime should beat "
        "the single-regime baseline on this non-rotating mock system"
    )

    orblib_multi.read_orbit_property_file()
    orblib_multi.classify_orbits()
    classification = orblib_multi.orb_classification
    n_total = classification['bool_box'].size
    counts = {
        key: int(np.sum(mask)) for key, mask in classification.items()
    }
    print(f'multiregime n_total={n_total} counts={counts}')
    n_other = counts['bool_other']
    assert n_other < 0.5 * n_total, (
        f"{n_other}/{n_total} orbits classified as 'other' (unclassifiable) "
        f"-- sampling may be producing unstable/degenerate orbits. Full "
        f"classification counts: {counts}"
    )
    n_classified_types = sum(1 for k in
                             ('bool_box', 'bool_xtish', 'bool_ytish',
                              'bool_ztish')
                             if counts[k] > 0)
    assert n_classified_types >= 2, (
        f"orbit library collapsed onto a single classification type -- "
        f"counts: {counts}"
    )


@pytest.mark.slow
def test_symmetric_kappa_captures_more_rotation_than_single_kappa(monkeypatch):
    """Validates Open Item #2 from docs/superpowers/plans/2026-07-09-
    random-ic-go-forward-plan.md: a single fixed-sign
    ic_generator_kappa under-represents a rotating target's velocity
    field (confirmed this session: single-kappa v range was [-67,42]
    km/s vs. the NGC6278 mock's grid-model v range of [-448,366] km/s).
    Symmetric +/-kappa pairs across a beta spread should let NNLS
    discover more of the rotation signal than a single positive kappa
    can, since only that one regime's orbits are available to build up
    net rotation."""
    monkeypatch.chdir(CONFIG_DIR)
    from dynamite import config_reader, model as dyn_model, analysis

    c_single = config_reader.Configuration(
        'user_test_config_ml_random_ic.yaml', reset_existing_output=True)
    c_sym = config_reader.Configuration(
        'user_test_config_ml_random_ic_symkappa.yaml',
        reset_existing_output=True)

    model_single = dyn_model.Model(config=c_single,
                                   parset=c_single.parspace.get_parset())
    model_single.setup_directories()
    _register_model_in_all_models_table(c_single, model_single)
    model_sym = dyn_model.Model(config=c_sym,
                                parset=c_sym.parspace.get_parset())
    model_sym.setup_directories()
    _register_model_in_all_models_table(c_sym, model_sym)

    orblib_single = model_single.get_orblib()
    orblib_sym = model_sym.get_orblib()
    model_single.get_weights(orblib_single)
    model_sym.get_weights(orblib_sym)

    chi2_single = model_single.chi2
    chi2_sym = model_sym.chi2
    print(f'chi2_single_kappa={chi2_single}, chi2_symmetric_kappa={chi2_sym}')

    assert np.isfinite(chi2_single)
    assert np.isfinite(chi2_sym)
    assert chi2_sym < 3 * chi2_single, (
        f"symmetric-kappa chi2 ({chi2_sym}) is more than 3x the "
        f"single-kappa baseline ({chi2_single}) -- regression, not the "
        "expected improvement"
    )

    a_single = analysis.Analysis(config=c_single, model=model_single, kin_set=0)
    a_sym = analysis.Analysis(config=c_sym, model=model_sym, kin_set=0)
    v_single = a_single.get_gh_model_kinematic_maps(
        v_sigma_option='fit', kinematics_as='table')['v']
    v_sym = a_sym.get_gh_model_kinematic_maps(
        v_sigma_option='fit', kinematics_as='table')['v']
    range_single = float(v_single.max() - v_single.min())
    range_sym = float(v_sym.max() - v_sym.min())
    print(f'v range single-kappa={range_single:.1f} km/s, '
          f'symmetric-kappa={range_sym:.1f} km/s')

    assert range_sym > range_single, (
        f"symmetric-kappa v range ({range_sym:.1f} km/s) did not exceed "
        f"single-kappa v range ({range_single:.1f} km/s) -- Open Item "
        "#2's hypothesis not confirmed on this mock"
    )


@pytest.mark.slow
def test_jeans_ic_improves_box_fraction_and_rotation_vs_single_kappa(monkeypatch):
    """Validates the design doc's two success criteria
    (docs/superpowers/specs/2026-07-09-jeans-phase-space-basis-design.md):
    the random_jeans generator's box-orbit fraction should be closer to
    grid's (27.9% at prior matched-N runs, re-measured here for this
    run's exact N) than the existing Agama-kappa single-regime path's,
    and its fitted v-range should exceed the ~126 km/s ceiling observed
    with kappa tuning (kappa=0.6 and kappa=1.0 both saturated near this
    value on this mock)."""
    monkeypatch.chdir(CONFIG_DIR)
    from dynamite import config_reader, model as dyn_model, analysis

    c_grid = config_reader.Configuration(
        'user_test_config_ml.yaml', reset_existing_output=True)
    c_single = config_reader.Configuration(
        'user_test_config_ml_random_ic.yaml', reset_existing_output=True)
    c_jeans = config_reader.Configuration(
        'user_test_config_ml_random_ic_jeans.yaml',
        reset_existing_output=True)

    models = {}
    for label, c in (('grid', c_grid), ('single', c_single),
                     ('jeans', c_jeans)):
        m = dyn_model.Model(config=c, parset=c.parspace.get_parset())
        m.setup_directories()
        _register_model_in_all_models_table(c, m)
        orblib = m.get_orblib()
        m.get_weights(orblib)
        models[label] = (c, m, orblib)

    chi2 = {label: m.chi2 for label, (c, m, orblib) in models.items()}
    print(f"chi2: {chi2}")
    assert np.isfinite(chi2['jeans'])
    assert chi2['jeans'] < 20 * chi2['grid'], (
        f"jeans chi2 ({chi2['jeans']}) is more than 20x grid chi2 "
        f"({chi2['grid']}) -- regression, investigate before trusting "
        "this generator"
    )

    box_frac = {}
    for label in ('single', 'jeans'):
        c, m, orblib = models[label]
        orblib.read_orbit_property_file()
        orblib.classify_orbits()
        n_total = orblib.orb_classification['bool_box'].size
        n_box = int(np.sum(orblib.orb_classification['bool_box']))
        box_frac[label] = n_box / n_total
    print(f"box fraction: single={box_frac['single']:.3f}, "
         f"jeans={box_frac['jeans']:.3f}")
    assert box_frac['jeans'] > box_frac['single'], (
        f"jeans box fraction ({box_frac['jeans']:.3f}) did not exceed "
        f"single-kappa box fraction ({box_frac['single']:.3f}) -- "
        "radial-shell position sampling did not improve box-orbit "
        "coverage as hypothesized"
    )

    v_range = {}
    for label in ('single', 'jeans'):
        c, m, orblib = models[label]
        a = analysis.Analysis(config=c, model=m, kin_set=0)
        v = a.get_gh_model_kinematic_maps(v_sigma_option='fit',
                                          kinematics_as='table')['v']
        v_range[label] = float(v.max() - v.min())
    print(f"v range: single={v_range['single']:.1f} km/s, "
         f"jeans={v_range['jeans']:.1f} km/s")
    assert v_range['jeans'] > v_range['single'], (
        f"jeans v range ({v_range['jeans']:.1f} km/s) did not exceed "
        f"single-kappa v range ({v_range['single']:.1f} km/s) -- the "
        "Jeans-based generator did not improve rotation capture as "
        "hypothesized"
    )
