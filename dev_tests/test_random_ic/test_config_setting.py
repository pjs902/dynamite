import pytest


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
