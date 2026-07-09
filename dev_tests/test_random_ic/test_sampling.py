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
                               beta=0.0, random_seed=42)
    for key in ('x', 'y', 'z', 'vx', 'vy', 'vz'):
        assert seeds[key].shape == (50,)
    assert np.all(np.isfinite(seeds['x']))
    assert np.all(np.isfinite(seeds['vx']))


def test_reproducible_with_same_seed():
    from dynamite.random_ic import sample_seed_points
    density, potential = _test_density_and_potential()
    seeds1 = sample_seed_points(density, potential, n_bundles=50,
                                beta=0.0, random_seed=7)
    seeds2 = sample_seed_points(density, potential, n_bundles=50,
                                beta=0.0, random_seed=7)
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
                                 beta=0.3, random_seed=1, kappa=1.0)
    assert spy.captured_kwargs.get('kappa') == 1.0


def test_kappa_none_omits_kappa_kwarg(monkeypatch):
    """kappa=None (the default) must NOT pass kappa=None through to
    Agama -- Agama's spherical-sampling code path is selected by kappa's
    absence, not by an explicit None value."""
    import dynamite.random_ic as random_ic
    density, potential = _test_density_and_potential()
    spy = _SampleSpy(density)
    random_ic.sample_seed_points(spy, potential, n_bundles=10,
                                 beta=0.0, random_seed=1)
    assert 'kappa' not in spy.captured_kwargs


def test_make_box_seeds_zero_velocity_same_direction_matching_energy():
    """Regression test for the box-orbit seeding fix (Task 8 real
    end-to-end validation found box_fraction=1.0 forcing vy=0 does NOT
    guarantee L=0, and produced zero actually-box-classified orbits
    after real Fortran integration). The correct recipe launches each
    box orbit from rest AT THE TUBE SEED'S OWN POSITION -- this test
    checks all properties directly against a real agama.Potential.

    CORRECTION (2026-07-09): assertion (c) used to check that the box
    orbit's potential energy (at rest) equalled the paired tube orbit's
    TOTAL energy (potential + kinetic), found via a turning-point
    root-find along the tube orbit's direction. A real diagnostic on an
    integrated random-IC orbit library found that recipe pushes box
    seed radii systematically outward of the tube seed's own radius
    (100% of a real sampled population had r_turn > r_seed, mean ratio
    2.23x) -- outer box seeds are more exposed to triaxial-torque
    angular-momentum growth during integration, which was root-caused
    as the reason random-IC box classification (5.0%) fell far short of
    the grid method's (27.9%) at matched orbit counts. The fix seeds
    box orbits at rest at the tube seed's OWN position (no kinetic-
    energy term added, matching legacy_fortran/orbitstart_f.f90's own
    convention: Epot(i) = ip_potent(rcirc(i)) is potential-only). This
    still guarantees L=0 trivially (v=0 at any position has L = r x v =
    0 regardless of energy), so assertion (a) is unaffected; assertions
    (b)/(c) are simplified below since there's no root-find any more --
    the box position IS the tube seed's position by construction, not
    merely same-direction/same-energy."""
    from dynamite.random_ic import sample_seed_points, make_box_seeds
    density, potential = _test_density_and_potential()
    tube_seeds = sample_seed_points(density, potential, n_bundles=50,
                                    beta=0.0, random_seed=42)
    box_seeds = make_box_seeds(tube_seeds, potential)

    # (a) velocities are exactly zero -- L = r x v = 0 trivially
    for key in ('vx', 'vy', 'vz'):
        assert np.all(box_seeds[key] == 0.0)
    assert np.all(box_seeds['is_box'])

    # (b)/(c) box position is now IDENTICAL to the paired tube seed's
    # position -- exact by construction, no root-find/energy comparison
    # needed any more.
    for key in ('x', 'y', 'z'):
        np.testing.assert_array_equal(box_seeds[key], tube_seeds[key])


def test_sample_multi_regime_seeds_equal_shares():
    """n_bundles must be split into EQUAL shares across regimes -- this
    is the core unbiasedness requirement, not a style choice."""
    from dynamite.random_ic import sample_multi_regime_seeds
    density, potential = _test_density_and_potential()
    regimes = [(0.0, None), (0.3, 0.6), (0.3, -0.6)]
    seeds = sample_multi_regime_seeds(density, potential, n_bundles=99,
                                      regimes=regimes, random_seed=42)
    for key in ('x', 'y', 'z', 'vx', 'vy', 'vz'):
        assert seeds[key].shape == (99,)
    assert np.all(np.isfinite(seeds['x']))
    assert np.all(np.isfinite(seeds['vx']))


def test_sample_multi_regime_seeds_uses_each_regime(monkeypatch):
    """Every (beta, kappa) pair in regimes must actually reach
    sample_seed_points -- regression test against a silent no-op regime
    list (e.g. always using regimes[0])."""
    import dynamite.random_ic as random_ic
    density, potential = _test_density_and_potential()
    calls = []
    original = random_ic.sample_seed_points

    def spy(density_arg, potential_arg, n_bundles, beta, random_seed,
            kappa=None):
        calls.append((beta, kappa, n_bundles))
        return original(density_arg, potential_arg, n_bundles, beta,
                        random_seed, kappa=kappa)

    monkeypatch.setattr(random_ic, 'sample_seed_points', spy)
    regimes = [(0.0, None), (0.3, 0.6), (0.3, -0.6)]
    random_ic.sample_multi_regime_seeds(density, potential, n_bundles=90,
                                        regimes=regimes, random_seed=42)
    assert len(calls) == 3
    seen_regimes = [(c[0], c[1]) for c in calls]
    assert seen_regimes == regimes


def test_sample_multi_regime_seeds_equal_share_counts(monkeypatch):
    """Each regime's n_bundles argument must be equal (not weighted)."""
    import dynamite.random_ic as random_ic
    density, potential = _test_density_and_potential()
    calls = []
    original = random_ic.sample_seed_points

    def spy(density_arg, potential_arg, n_bundles, beta, random_seed,
            kappa=None):
        calls.append(n_bundles)
        return original(density_arg, potential_arg, n_bundles, beta,
                        random_seed, kappa=kappa)

    monkeypatch.setattr(random_ic, 'sample_seed_points', spy)
    regimes = [(0.0, None), (0.3, 0.6), (0.3, -0.6)]
    random_ic.sample_multi_regime_seeds(density, potential, n_bundles=90,
                                        regimes=regimes, random_seed=42)
    assert calls == [30, 30, 30]


def test_sample_multi_regime_seeds_single_regime_matches_direct_call():
    """A single-element regime list must reproduce sample_seed_points's
    own output exactly (same seed) -- proves the multi-regime function
    is a strict superset of the existing validated behavior, not a
    different code path that happens to agree."""
    from dynamite.random_ic import sample_seed_points, sample_multi_regime_seeds
    density, potential = _test_density_and_potential()
    direct = sample_seed_points(density, potential, n_bundles=50,
                                beta=0.0, random_seed=42, kappa=None)
    via_multi = sample_multi_regime_seeds(density, potential, n_bundles=50,
                                          regimes=[(0.0, None)],
                                          random_seed=42)
    np.testing.assert_array_equal(direct['x'], via_multi['x'])
    np.testing.assert_array_equal(direct['vx'], via_multi['vx'])


def test_symmetric_kappa_regimes_produce_opposite_rotation_sense():
    """Physical characterization test for Open Item #2 (docs/superpowers/
    plans/2026-07-09-random-ic-go-forward-plan.md): a regimes list
    containing a +kappa/-kappa pair must produce two seed populations
    rotating in OPPOSITE senses (net specific angular momentum Lz flips
    sign), not merely receive a kappa kwarg of the right sign. This is
    the physical assumption the symmetric-kappa fix for the random-IC
    rotation-capture gap depends on."""
    import numpy as np
    from dynamite.random_ic import sample_multi_regime_seeds
    density, potential = _test_density_and_potential()
    n_bundles = 6000
    seeds = sample_multi_regime_seeds(
        density, potential, n_bundles,
        regimes=[(0.0, 0.6), (0.0, -0.6)], random_seed=99,
    )
    share = n_bundles // 2
    x_pro, y_pro = seeds['x'][:share], seeds['y'][:share]
    vx_pro, vy_pro = seeds['vx'][:share], seeds['vy'][:share]
    x_retro, y_retro = seeds['x'][share:], seeds['y'][share:]
    vx_retro, vy_retro = seeds['vx'][share:], seeds['vy'][share:]

    Lz_pro = x_pro * vy_pro - y_pro * vx_pro
    Lz_retro = x_retro * vy_retro - y_retro * vx_retro

    mean_pro, mean_retro = Lz_pro.mean(), Lz_retro.mean()
    se_pro = Lz_pro.std() / np.sqrt(share)
    se_retro = Lz_retro.std() / np.sqrt(share)

    assert abs(mean_pro) > 5 * se_pro, (
        f"+kappa regime's mean Lz ({mean_pro:.4g}) is not significantly "
        f"nonzero (SE={se_pro:.4g}) -- no detectable net rotation"
    )
    assert abs(mean_retro) > 5 * se_retro, (
        f"-kappa regime's mean Lz ({mean_retro:.4g}) is not significantly "
        f"nonzero (SE={se_retro:.4g}) -- no detectable net rotation"
    )
    assert np.sign(mean_pro) != np.sign(mean_retro), (
        f"+kappa regime mean Lz ({mean_pro:.4g}) and -kappa regime mean "
        f"Lz ({mean_retro:.4g}) do not have opposite signs -- symmetric "
        "kappa pairs are not producing opposite rotation senses"
    )
