import numpy as np
import agama
import tempfile
import os


def _test_potential():
    agama.setUnits(length=1, velocity=1, mass=1)
    return agama.Potential(type='Plummer', mass=1.0, scaleRadius=1.0)


def test_dither_seeds_expands_shape():
    from dynamite.random_ic import dither_seeds
    seeds = {
        'x': np.array([1.0, 2.0]), 'y': np.array([0.0, 0.0]),
        'z': np.array([0.0, 0.0]), 'vx': np.array([0.1, 0.2]),
        'vy': np.array([0.1, 0.0]), 'vz': np.array([0.0, 0.0]),
        'is_box': np.array([False, True]),
    }
    dithered = dither_seeds(seeds, dithering=2, random_seed=1)
    for key in ('x', 'y', 'z', 'vx', 'vy', 'vz', 'is_box'):
        assert dithered[key].shape == (2 * 8,)  # 2 seeds * 2**3 dithers


def test_dither_preserves_box_vy_zero():
    from dynamite.random_ic import dither_seeds
    seeds = {
        'x': np.array([1.0]), 'y': np.array([0.0]), 'z': np.array([0.0]),
        'vx': np.array([0.1]), 'vy': np.array([0.0]), 'vz': np.array([0.0]),
        'is_box': np.array([True]),
    }
    dithered = dither_seeds(seeds, dithering=3, random_seed=1)
    assert np.all(dithered['vy'] == 0.0)


def test_write_ic_file_produces_correct_line_count_and_header():
    from dynamite.random_ic import dither_seeds, write_ic_file
    pot = _test_potential()
    seeds = {
        'x': np.array([1.0, 2.0]), 'y': np.array([0.0, 0.0]),
        'z': np.array([0.0, 0.0]), 'vx': np.array([0.1, 0.2]),
        'vy': np.array([0.1, 0.0]), 'vz': np.array([0.0, 0.0]),
        'is_box': np.array([False, False]),
    }
    dithered = dither_seeds(seeds, dithering=2, random_seed=1)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'begin.dat')
        write_ic_file(path, dithered, pot, nE=2, nI2=2, nI3=4)
        with open(path) as f:
            lines = f.readlines()
    header = lines[0].split()
    assert int(header[0]) * int(header[1]) * int(header[2]) == 16  # 2*8
    assert len(lines) == 1 + 16


def test_write_ic_file_lines_are_parseable():
    from dynamite.random_ic import (dither_seeds, write_ic_file,
                                    parse_ic_line)
    pot = _test_potential()
    seeds = {
        'x': np.array([1.0]), 'y': np.array([0.0]), 'z': np.array([0.0]),
        'vx': np.array([0.1]), 'vy': np.array([0.1]), 'vz': np.array([0.0]),
        'is_box': np.array([False]),
    }
    dithered = dither_seeds(seeds, dithering=1, random_seed=1)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'begin.dat')
        write_ic_file(path, dithered, pot, nE=1, nI2=1, nI3=1)
        with open(path) as f:
            f.readline()
            data_line = f.readline()
    parsed = parse_ic_line(data_line)
    assert abs(parsed['x'] - 1.0) / 1.0 < 1e-9
    assert parsed['noreg'] == 0
