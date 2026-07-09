import os

import pytest


CONFIG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_symkappa_config_orbit_count_divisible_by_regime_count(monkeypatch):
    """The symmetric-kappa validation config's nE*nI2*nI3 must divide
    evenly by len(ic_generator_regimes), or sample_multi_regime_seeds
    silently truncates the orbit pool (see its docstring) -- lock this
    down as a config regression test rather than relying on someone
    noticing a quietly smaller orbit library after an edit."""
    monkeypatch.chdir(CONFIG_DIR)
    from dynamite import config_reader
    c = config_reader.Configuration(
        'user_test_config_ml_random_ic_symkappa.yaml',
        reset_existing_output=False)
    s = c.settings.orblib_settings
    regimes = s['ic_generator_regimes']
    n_bundles = (s['nE'] * s['nI2'] * s['nI3']) // (s['dithering'] ** 3)
    assert n_bundles % len(regimes) == 0, (
        f"n_bundles={n_bundles} not divisible by {len(regimes)} regimes "
        "-- sample_multi_regime_seeds will silently truncate the pool"
    )
    assert regimes == [[-0.4, 0.6], [-0.4, -0.6], [0.2, 0.6], [0.2, -0.6],
                       [0.8, 0.6], [0.8, -0.6]]
    # symmetric coverage: every beta value appears with both a positive
    # and a negative kappa
    betas = {beta for beta, kappa in regimes}
    for beta in betas:
        kappas_for_beta = {kappa for b, kappa in regimes if b == beta}
        assert kappas_for_beta == {0.6, -0.6}, (
            f"beta={beta} does not have a symmetric +/-kappa pair: "
            f"{kappas_for_beta}"
        )


def test_ic_generator_defaults_to_grid():
    from dynamite.config_reader import Settings
    settings = Settings()
    settings.add('orblib_settings', {
        'nE': 6, 'logrmin': -1.0, 'logrmax': 2.0, 'nI2': 5, 'nI3': 4,
        'dithering': 1,
    })
    settings.add('parameter_space_settings', {
        'generator_type': 'GridWalk',
        'which_chi2': 'kinchi2'
    })
    settings.add('io_settings', {'output_directory': '/tmp/test/'})
    settings.add('weight_solver_settings', {'type': 'NNLS', 'nnls_solver': 'scipy'})
    settings.add('multiprocessing_settings', {'n_jobs': 1})
    settings.validate()
    assert settings.orblib_settings['ic_generator'] == 'grid'


def test_ic_generator_rejects_invalid_value():
    from dynamite.config_reader import Settings
    settings = Settings()
    settings.add('orblib_settings', {
        'nE': 6, 'logrmin': -1.0, 'logrmax': 2.0, 'nI2': 5, 'nI3': 4,
        'dithering': 1, 'ic_generator': 'nonsense',
    })
    settings.add('parameter_space_settings', {
        'generator_type': 'GridWalk',
        'which_chi2': 'kinchi2'
    })
    settings.add('io_settings', {'output_directory': '/tmp/test/'})
    settings.add('weight_solver_settings', {'type': 'NNLS', 'nnls_solver': 'scipy'})
    settings.add('multiprocessing_settings', {'n_jobs': 1})
    with pytest.raises(ValueError):
        settings.validate()


def test_ic_generator_accepts_random():
    from dynamite.config_reader import Settings
    settings = Settings()
    settings.add('orblib_settings', {
        'nE': 6, 'logrmin': -1.0, 'logrmax': 2.0, 'nI2': 5, 'nI3': 4,
        'dithering': 1, 'ic_generator': 'random',
    })
    settings.add('parameter_space_settings', {
        'generator_type': 'GridWalk',
        'which_chi2': 'kinchi2'
    })
    settings.add('io_settings', {'output_directory': '/tmp/test/'})
    settings.add('weight_solver_settings', {'type': 'NNLS', 'nnls_solver': 'scipy'})
    settings.add('multiprocessing_settings', {'n_jobs': 1})
    settings.validate()
    assert settings.orblib_settings['ic_generator'] == 'random'


def test_ic_generator_accepts_random_jeans():
    from dynamite.config_reader import Settings
    settings = Settings()
    settings.add('orblib_settings', {
        'nE': 6, 'logrmin': -1.0, 'logrmax': 2.0, 'nI2': 5, 'nI3': 4,
        'dithering': 1, 'ic_generator': 'random_jeans',
    })
    settings.add('parameter_space_settings', {
        'generator_type': 'GridWalk',
        'which_chi2': 'kinchi2'
    })
    settings.add('io_settings', {'output_directory': '/tmp/test/'})
    settings.add('weight_solver_settings', {'type': 'NNLS', 'nnls_solver': 'scipy'})
    settings.add('multiprocessing_settings', {'n_jobs': 1})
    settings.validate()
    assert settings.orblib_settings['ic_generator'] == 'random_jeans'
