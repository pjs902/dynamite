from unittest.mock import MagicMock, patch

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
