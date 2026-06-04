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
