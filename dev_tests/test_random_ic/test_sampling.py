import numpy as np
import agama


def _test_density_and_potential():
    agama.setUnits(length=1, velocity=1, mass=1)
    density = agama.Density(type='Plummer', mass=1.0, scaleRadius=1.0)
    potential = agama.Potential(type='Multipole', density=density,
                                lmax=0, mmax=0, gridSizeR=20)
    return density, potential


def test_sample_seed_points_shapes():
    from dynamite.random_ic import sample_seed_points
    density, potential = _test_density_and_potential()
    seeds = sample_seed_points(density, potential, n_bundles=50,
                               box_fraction=0.2, beta=0.0, random_seed=42)
    for key in ('x', 'y', 'z', 'vx', 'vy', 'vz', 'is_box'):
        assert seeds[key].shape == (50,)
    assert np.all(np.isfinite(seeds['x']))
    assert np.all(np.isfinite(seeds['vx']))


def test_box_family_has_zero_vy():
    from dynamite.random_ic import sample_seed_points
    density, potential = _test_density_and_potential()
    seeds = sample_seed_points(density, potential, n_bundles=50,
                               box_fraction=0.2, beta=0.0, random_seed=42)
    assert np.all(seeds['vy'][seeds['is_box']] == 0.0)
    assert np.any(seeds['vy'][~seeds['is_box']] != 0.0)


def test_box_fraction_is_approximately_respected():
    from dynamite.random_ic import sample_seed_points
    density, potential = _test_density_and_potential()
    seeds = sample_seed_points(density, potential, n_bundles=1000,
                               box_fraction=0.2, beta=0.0, random_seed=42)
    observed_fraction = np.mean(seeds['is_box'])
    assert abs(observed_fraction - 0.2) < 0.05


def test_reproducible_with_same_seed():
    from dynamite.random_ic import sample_seed_points
    density, potential = _test_density_and_potential()
    seeds1 = sample_seed_points(density, potential, n_bundles=50,
                                box_fraction=0.2, beta=0.0, random_seed=7)
    seeds2 = sample_seed_points(density, potential, n_bundles=50,
                                box_fraction=0.2, beta=0.0, random_seed=7)
    np.testing.assert_array_equal(seeds1['x'], seeds2['x'])
