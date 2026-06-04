# dev_tests/test_jax_orblib/test_io.py
import numpy as np
import tempfile, os
from dynamite.jax_orblib.io import read_ic_file

def _write_sample_ic_file(path):
    """Write a minimal valid IC file with 2 orbits."""
    with open(path, 'w') as f:
        f.write("  2  3  4\n")
        # orbit 1: iE=1 iI2=1 iI3=1, pos=(1,0,0), vel=(0,1,0), rcirc=1, tcirc=6.28, vcirc=1, noreg=0
        f.write(
            f"{'1':>5}{'1':>5}{'1':>5}"
            f"{'1.0e+00':>30}{'0.0e+00':>30}{'0.0e+00':>30}"
            f"{'0.0e+00':>30}{'1.0e+00':>30}{'0.0e+00':>30}"
            f"{'1.0e+00':>30}{'6.28e+00':>30}{'1.0e+00':>30}"
            f"{'0':>4}\n"
        )
        # orbit 2: iE=1 iI2=1 iI3=2
        f.write(
            f"{'1':>5}{'1':>5}{'2':>5}"
            f"{'2.0e+00':>30}{'0.0e+00':>30}{'0.0e+00':>30}"
            f"{'0.0e+00':>30}{'2.0e+00':>30}{'0.0e+00':>30}"
            f"{'2.0e+00':>30}{'3.14e+00':>30}{'2.0e+00':>30}"
            f"{'0':>4}\n"
        )

def test_read_ic_file_shape():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.dat', delete=False) as f:
        path = f.name
    try:
        _write_sample_ic_file(path)
        result = read_ic_file(path)
        assert result['nE'] == 2
        assert result['nI2'] == 3
        assert result['nI3'] == 4
        assert result['x'].shape == (2,)
        assert result['tcirc'].shape == (2,)
    finally:
        os.unlink(path)

def test_read_ic_file_values():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.dat', delete=False) as f:
        path = f.name
    try:
        _write_sample_ic_file(path)
        result = read_ic_file(path)
        np.testing.assert_allclose(result['x'], [1.0, 2.0])
        np.testing.assert_allclose(result['vy'], [1.0, 2.0])
        np.testing.assert_allclose(result['tcirc'], [6.28, 3.14])
        assert list(result['noreg']) == [0, 0]
    finally:
        os.unlink(path)


import tempfile, bz2
import numpy as np
from scipy.io import FortranFile
from dynamite.jax_orblib.io import write_qgrid_file, write_losvd_hist_file, bzip2_file


def test_qgrid_round_trip():
    """Write a minimal qgrid file, read it back with FortranFile, verify data."""
    nr, nth, nph, n_dith = 6, 4, 4, 1
    n_orbits = 3
    rng = np.random.default_rng(0)

    r_edges  = np.geomspace(0.1, 1e4, nr + 1)
    th_edges = np.linspace(0, np.pi / 2, nth + 1)
    ph_edges = np.linspace(0, np.pi / 2, nph + 1)

    orbits_data = []
    for i in range(n_orbits):
        orbtypes = rng.integers(0, 3, size=n_dith**3, dtype=np.int32)
        qgrid    = rng.random((16, nph, nth, nr))
        orbits_data.append({
            'iE': 1, 'iI2': 1, 'iI3': i + 1, 'noreg': 0,
            'orbtypes': orbtypes,
            'qgrid': qgrid,
        })

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, 'orblib_qgrid.dat')
        write_qgrid_file(out_path, n_orbits, nr, nth, nph, n_dith,
                         r_edges, th_edges, ph_edges, orbits_data)

        ff = FortranFile(out_path, 'r')
        norb_r, nE_r, nI2_r, nI3_r, ndith_r = ff.read_ints(np.int32)
        assert norb_r == n_orbits
        assert ndith_r == n_dith
        dims = ff.read_ints(np.int32)
        assert list(dims) == [16, nph, nth, nr]
        r_e_r  = ff.read_reals(float)
        th_e_r = ff.read_reals(float)
        ph_e_r = ff.read_reals(float)
        np.testing.assert_allclose(r_e_r, r_edges, rtol=1e-12)

        for expected in orbits_data:
            hdr = ff.read_ints(np.int32)
            orbt = ff.read_ints(np.int32)
            ql_flat = ff.read_reals(float)
            # Fortran writes (nr, nth, nph, 16) col-major → read back same way
            ql = ql_flat.reshape(nr, nth, nph, 16)
            expected_ql = np.asarray(expected['qgrid']).transpose(3, 2, 1, 0)
            np.testing.assert_allclose(ql, expected_ql, rtol=1e-12)
            np.testing.assert_array_equal(orbt, expected['orbtypes'])
        ff.close()


def test_bzip2_file():
    """bzip2_file should create a .bz2 file and remove the original."""
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, 'test.dat')
        with open(src, 'wb') as f:
            f.write(b'hello world')
        bz2_path = bzip2_file(src)
        assert bz2_path == src + '.bz2'
        assert os.path.isfile(bz2_path)
        assert not os.path.isfile(src)
        with bz2.open(bz2_path, 'rb') as f:
            assert f.read() == b'hello world'


import pytest

@pytest.mark.skip(reason="requires real model directory and orbitstart output; run manually")
def test_jax_orbit_library_smoke():
    """Smoke test: JAXOrbitLibrary completes on the test model without exception."""
    import dynamite as dyn
    from dynamite.jax_orblib.library import JAXOrbitLibrary
    import os
    c = dyn.config_reader.Configuration(
        '../dev_tests/user_test_config.yaml',
        reset_logging=False,
    )
    model = c.all_models.get_model_from_row(0)
    lib = JAXOrbitLibrary(config=c, model=model, n_periods=10, n_steps=200, batch_size=10)
    lib.run()
    datfil = model.directory_noml + 'datfil/'
    assert os.path.isfile(datfil + 'orblib_qgrid.dat.bz2')
    assert os.path.isfile(datfil + 'orblib_losvd_hist.dat.bz2')
