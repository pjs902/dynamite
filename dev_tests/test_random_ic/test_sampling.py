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
