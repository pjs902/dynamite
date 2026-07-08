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


class _SampleSpy:
    """Thin proxy around a real agama.Density that records the kwargs
    passed to .sample(...) and otherwise delegates to the real object.

    agama.Density is an immutable C-extension type, so neither its
    instances nor its class support monkeypatch.setattr('sample', ...)
    directly (both raise AttributeError/TypeError as read-only/immutable)
    -- this proxy achieves the same spying behaviour the plan's tests
    call for without mutating the C type.
    """

    def __init__(self, real_density):
        self._real_density = real_density
        self.captured_kwargs = {}

    def sample(self, n, **kwargs):
        self.captured_kwargs.update(kwargs)
        return self._real_density.sample(n, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real_density, name)


def test_kappa_is_passed_to_agama_sample(monkeypatch):
    """kappa must reach density.sample(...) as a real kwarg when set --
    this is the regression test for the non-rotating-assumption bug."""
    import dynamite.random_ic as random_ic
    density, potential = _test_density_and_potential()
    spy = _SampleSpy(density)
    random_ic.sample_seed_points(spy, potential, n_bundles=10,
                                 box_fraction=0.0, beta=0.3,
                                 random_seed=1, kappa=1.0)
    assert spy.captured_kwargs.get('kappa') == 1.0


def test_kappa_none_omits_kappa_kwarg(monkeypatch):
    """kappa=None (the default) must NOT pass kappa=None through to
    Agama -- Agama's spherical-sampling code path is selected by kappa's
    absence, not by an explicit None value."""
    import dynamite.random_ic as random_ic
    density, potential = _test_density_and_potential()
    spy = _SampleSpy(density)
    random_ic.sample_seed_points(spy, potential, n_bundles=10,
                                 box_fraction=0.0, beta=0.0,
                                 random_seed=1)
    assert 'kappa' not in spy.captured_kwargs


def test_make_box_seeds_zero_velocity_same_direction_matching_energy():
    """Regression test for the box-orbit seeding fix (Task 8 real
    end-to-end validation found box_fraction=1.0 forcing vy=0 does NOT
    guarantee L=0, and produced zero actually-box-classified orbits
    after real Fortran integration). The correct recipe launches each
    box orbit from rest at the turning point of its paired tube orbit's
    energy, along the tube orbit's own direction -- this test checks all
    three properties directly against a real agama.Potential."""
    from dynamite.random_ic import (sample_seed_points, make_box_seeds,
                                    compute_orbit_energy)
    density, potential = _test_density_and_potential()
    tube_seeds = sample_seed_points(density, potential, n_bundles=50,
                                    box_fraction=0.0, beta=0.0,
                                    random_seed=42)
    box_seeds = make_box_seeds(tube_seeds, potential)

    # (a) velocities are exactly zero
    for key in ('vx', 'vy', 'vz'):
        assert np.all(box_seeds[key] == 0.0)
    assert np.all(box_seeds['is_box'])

    # (b) box positions lie along the same direction as the tube seeds
    tube_pos = np.stack([tube_seeds['x'], tube_seeds['y'],
                         tube_seeds['z']], axis=1)
    box_pos = np.stack([box_seeds['x'], box_seeds['y'],
                        box_seeds['z']], axis=1)
    tube_dir = tube_pos / np.linalg.norm(tube_pos, axis=1, keepdims=True)
    box_dir = box_pos / np.linalg.norm(box_pos, axis=1, keepdims=True)
    np.testing.assert_allclose(box_dir, tube_dir, atol=1e-8)

    # (c) potential energy at the box position (v=0) equals the tube
    # seed's total energy (position + kinetic), to reasonable precision
    tube_energy = np.array([
        compute_orbit_energy(potential, tube_seeds['x'][i],
                             tube_seeds['y'][i], tube_seeds['z'][i],
                             tube_seeds['vx'][i], tube_seeds['vy'][i],
                             tube_seeds['vz'][i])
        for i in range(len(tube_seeds['x']))
    ])
    box_energy = np.array([
        potential.potential(box_seeds['x'][i], box_seeds['y'][i],
                            box_seeds['z'][i])
        for i in range(len(box_seeds['x']))
    ])
    np.testing.assert_allclose(box_energy, tube_energy, rtol=1e-6,
                               atol=1e-10)
