from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def test_get_orbit_ics_calls_random_ic_when_configured():
    """When ic_generator == 'random', get_orbit_ics must call
    dynamite.random_ic.generate_ic_files instead of shelling out to the
    orbitstart Fortran binary."""
    from dynamite import orblib

    fake_self = MagicMock()
    fake_self.settings = {'ic_generator': 'random', 'nE': 6, 'nI2': 5,
                          'nI3': 4, 'dithering': 1, 'random_seed': 42}
    fake_self.mod_dir = '/tmp/fake_model/'

    with patch('dynamite.random_ic.generate_ic_files') as mock_generate:
        with patch('subprocess.run') as mock_subprocess:
            orblib.LegacyOrbitLibrary.get_orbit_ics(fake_self)
            mock_generate.assert_called_once()
            mock_subprocess.assert_not_called()


def test_generate_ic_files_raises_on_dithering_gt_1():
    """dithering > 1 must fail fast with a clear error, not silently
    produce a file the Fortran integrator would divide-by-zero on."""
    from dynamite.random_ic import generate_ic_files

    fake_orblib = MagicMock()
    fake_orblib.settings = {'dithering': 2, 'nE': 6, 'nI2': 5, 'nI3': 4,
                            'random_seed': 42}

    with pytest.raises(NotImplementedError, match='dithering=1'):
        generate_ic_files(fake_orblib)


def test_get_orbit_ics_calls_fortran_when_grid():
    """When ic_generator == 'grid' (the default), get_orbit_ics must
    keep calling the existing Fortran subprocess path unchanged."""
    from dynamite import orblib
    import os

    fake_self = MagicMock()
    fake_self.settings = {'ic_generator': 'grid'}
    fake_self.mod_dir = '/tmp/fake_model/'
    fake_self.legacy_directory = '/fake/legacy/dir'
    fake_self.system.is_bar_disk_system.return_value = False
    fake_p = MagicMock()
    fake_p.stdout.decode.return_value = ''
    fake_p.returncode = 0

    with patch('dynamite.random_ic.generate_ic_files') as mock_generate:
        with patch('subprocess.run', return_value=fake_p) as mock_subprocess:
            with patch('os.chdir'):
                orblib.LegacyOrbitLibrary.get_orbit_ics(fake_self)
                mock_subprocess.assert_called_once()
                mock_generate.assert_not_called()


def test_generate_ic_files_default_regime_matches_single_call():
    """Without ic_generator_regimes set, generate_ic_files must call
    sample_seed_points directly (NOT sample_multi_regime_seeds) with
    beta=0.0 -- proves the default path is unchanged from the validated
    baseline."""
    from dynamite.random_ic import generate_ic_files

    calls = {'single': 0, 'multi': 0}

    def fake_single(*a, **kw):
        calls['single'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    def fake_multi(*a, **kw):
        calls['multi'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    fake_bh = MagicMock()
    fake_bh.name = 'bh'

    fake_stars = MagicMock()
    fake_stars.name = 'stars'
    fake_stars.mge_pot = MagicMock()
    fake_stars.triax_pqu2tpp.return_value = (0.0, 0.0, 0.0)

    fake_system = MagicMock()
    fake_system.get_component_from_class.return_value = fake_bh
    fake_system.get_all_dark_non_plummer_components.return_value = []

    fake_orblib = MagicMock()
    fake_orblib.stars = fake_stars
    fake_orblib.system = fake_system
    fake_orblib.parset = {'q-stars': 0.8, 'p-stars': 0.5, 'u-stars': 0.0,
                          'ml': 0.0, 'm-bh': 1.0, 'a-bh': 0.001}
    fake_orblib.settings = {
        'dithering': 1, 'nE': 1, 'nI2': 1, 'nI3': 2,
        'random_seed': 42,
    }
    fake_orblib.mod_dir = '/tmp/fake/'

    def make_box_seeds_fake(seeds, pot):
        r = {k: v for k, v in seeds.items()}
        r['is_box'] = np.zeros(2, dtype=bool)
        return r

    with patch('dynamite.random_ic.sample_seed_points', side_effect=fake_single):
        with patch('dynamite.random_ic.sample_multi_regime_seeds',
                   side_effect=fake_multi):
            with patch('dynamite.random_ic.mge_to_agama_density'):
                with patch('dynamite.random_ic.build_agama_potential'):
                    with patch('dynamite.random_ic.write_ic_file'):
                        with patch('dynamite.random_ic.make_box_seeds',
                                   side_effect=make_box_seeds_fake):
                            generate_ic_files(fake_orblib)
    assert calls['single'] >= 1
    assert calls['multi'] == 0


def test_generate_ic_files_with_regimes_calls_multi_regime():
    """With ic_generator_regimes set, generate_ic_files must call
    sample_multi_regime_seeds instead of sample_seed_points directly."""
    from dynamite.random_ic import generate_ic_files

    calls = {'single': 0, 'multi': 0}

    def fake_single(*a, **kw):
        calls['single'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    def fake_multi(*a, **kw):
        calls['multi'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    fake_bh = MagicMock()
    fake_bh.name = 'bh'

    fake_stars = MagicMock()
    fake_stars.name = 'stars'
    fake_stars.mge_pot = MagicMock()
    fake_stars.triax_pqu2tpp.return_value = (0.0, 0.0, 0.0)

    fake_system = MagicMock()
    fake_system.get_component_from_class.return_value = fake_bh
    fake_system.get_all_dark_non_plummer_components.return_value = []

    fake_orblib = MagicMock()
    fake_orblib.stars = fake_stars
    fake_orblib.system = fake_system
    fake_orblib.parset = {'q-stars': 0.8, 'p-stars': 0.5, 'u-stars': 0.0,
                          'ml': 0.0, 'm-bh': 1.0, 'a-bh': 0.001}
    fake_orblib.settings = {
        'dithering': 1, 'nE': 1, 'nI2': 1, 'nI3': 2,
        'random_seed': 42,
        'ic_generator_regimes': [[0.0, None], [0.3, 0.6], [0.3, -0.6]],
    }
    fake_orblib.mod_dir = '/tmp/fake/'

    def make_box_seeds_fake(seeds, pot):
        r = {k: v for k, v in seeds.items()}
        r['is_box'] = np.zeros(2, dtype=bool)
        return r

    with patch('dynamite.random_ic.sample_seed_points', side_effect=fake_single):
        with patch('dynamite.random_ic.sample_multi_regime_seeds',
                   side_effect=fake_multi):
            with patch('dynamite.random_ic.mge_to_agama_density'):
                with patch('dynamite.random_ic.build_agama_potential'):
                    with patch('dynamite.random_ic.write_ic_file'):
                        with patch('dynamite.random_ic.make_box_seeds',
                                   side_effect=make_box_seeds_fake):
                            generate_ic_files(fake_orblib)
    assert calls['multi'] >= 1
    assert calls['single'] == 0


def test_get_orbit_ics_calls_random_ic_when_random_jeans():
    """ic_generator == 'random_jeans' must also dispatch to
    dynamite.random_ic.generate_ic_files (same as 'random'), not the
    Fortran subprocess path."""
    from dynamite import orblib

    fake_self = MagicMock()
    fake_self.settings = {'ic_generator': 'random_jeans', 'nE': 6,
                          'nI2': 5, 'nI3': 4, 'dithering': 1,
                          'random_seed': 42}
    fake_self.mod_dir = '/tmp/fake_model/'

    with patch('dynamite.random_ic.generate_ic_files') as mock_generate:
        with patch('subprocess.run') as mock_subprocess:
            orblib.LegacyOrbitLibrary.get_orbit_ics(fake_self)
            mock_generate.assert_called_once()
            mock_subprocess.assert_not_called()


def test_generate_ic_files_random_jeans_calls_sample_jeans_regimes():
    """With ic_generator == 'random_jeans', generate_ic_files must call
    random_ic_jeans.sample_jeans_regimes, NOT sample_seed_points or
    sample_multi_regime_seeds."""
    from dynamite.random_ic import generate_ic_files

    calls = {'single': 0, 'multi': 0, 'jeans': 0}

    def fake_single(*a, **kw):
        calls['single'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    def fake_multi(*a, **kw):
        calls['multi'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    def fake_jeans(*a, **kw):
        calls['jeans'] += 1
        return {k: np.zeros(2) for k in ('x', 'y', 'z', 'vx', 'vy', 'vz')}

    fake_bh = MagicMock()
    fake_bh.name = 'bh'

    fake_stars = MagicMock()
    fake_stars.name = 'stars'
    fake_stars.mge_pot = MagicMock()
    fake_stars.triax_pqu2tpp.return_value = (0.0, 0.0, 0.0)

    fake_system = MagicMock()
    fake_system.get_component_from_class.return_value = fake_bh
    fake_system.get_all_dark_non_plummer_components.return_value = []

    fake_orblib = MagicMock()
    fake_orblib.stars = fake_stars
    fake_orblib.system = fake_system
    fake_orblib.parset = {'q-stars': 0.8, 'p-stars': 0.5, 'u-stars': 0.0,
                          'ml': 0.0, 'm-bh': 1.0, 'a-bh': 0.001}
    fake_orblib.settings = {
        'dithering': 1, 'nE': 1, 'nI2': 1, 'nI3': 2,
        'random_seed': 42, 'ic_generator': 'random_jeans',
        'logrmin': -1.0, 'logrmax': 1.0,
    }
    fake_orblib.mod_dir = '/tmp/fake/'

    def make_box_seeds_fake(seeds, pot):
        r = {k: v for k, v in seeds.items()}
        r['is_box'] = np.zeros(2, dtype=bool)
        return r

    with patch('dynamite.random_ic.sample_seed_points', side_effect=fake_single):
        with patch('dynamite.random_ic.sample_multi_regime_seeds',
                   side_effect=fake_multi):
            with patch('dynamite.random_ic_jeans.sample_jeans_regimes',
                       side_effect=fake_jeans):
                with patch('dynamite.random_ic.mge_to_agama_density'):
                    with patch('dynamite.random_ic.build_agama_potential'):
                        with patch('dynamite.random_ic.write_ic_file'):
                            with patch('dynamite.random_ic.make_box_seeds',
                                      side_effect=make_box_seeds_fake):
                                generate_ic_files(fake_orblib)
    assert calls['jeans'] >= 1
    assert calls['single'] == 0
    assert calls['multi'] == 0
