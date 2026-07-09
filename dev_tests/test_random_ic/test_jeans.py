import numpy as np


def test_sample_shell_positions_shapes_and_radial_bounds():
    from dynamite.random_ic_jeans import sample_shell_positions
    nE = 5
    share = 20
    seeds = sample_shell_positions(p=0.8, q=0.6, n_bundles=nE * share,
                                   nE=nE, logrmin=-1.0, logrmax=1.0,
                                   random_seed=42)
    for key in ('x', 'y', 'z', 'r'):
        assert seeds[key].shape == (nE * share,)
    assert np.all(np.isfinite(seeds['x']))

    log_edges = np.linspace(-1.0, 1.0, nE + 1)
    for i in range(nE):
        r_shell = seeds['r'][i * share:(i + 1) * share]
        assert np.all(r_shell >= 10 ** log_edges[i] - 1e-9)
        assert np.all(r_shell <= 10 ** log_edges[i + 1] + 1e-9)


def test_sample_shell_positions_equal_shell_counts():
    from dynamite.random_ic_jeans import sample_shell_positions
    nE = 4
    share = 15
    seeds = sample_shell_positions(p=0.8, q=0.6, n_bundles=nE * share,
                                   nE=nE, logrmin=-0.5, logrmax=1.5,
                                   random_seed=7)
    log_edges = np.linspace(-0.5, 1.5, nE + 1)
    for i in range(nE):
        r_shell = seeds['r'][i * share:(i + 1) * share]
        assert r_shell.shape == (share,)
        assert np.all((r_shell >= 10 ** log_edges[i])
                     & (r_shell <= 10 ** log_edges[i + 1]))


def test_sample_shell_positions_respects_intrinsic_axis_ratios():
    """The empirical spread of sampled positions along y and z should
    scale with p and q respectively relative to x, for a large enough
    sample -- proves the ellipsoidal angle mapping actually uses (p, q),
    not a sphere."""
    from dynamite.random_ic_jeans import sample_shell_positions
    p, q = 0.5, 0.3
    seeds = sample_shell_positions(p=p, q=q, n_bundles=1, nE=1,
                                   logrmin=0.0, logrmax=0.0,
                                   random_seed=1)
    # single shell at r=1.0 (logrmin==logrmax==0) with many points:
    seeds = sample_shell_positions(p=p, q=q, n_bundles=20000, nE=1,
                                   logrmin=0.0, logrmax=0.0,
                                   random_seed=1)
    std_x, std_y, std_z = (seeds['x'].std(), seeds['y'].std(),
                           seeds['z'].std())
    assert abs(std_y / std_x - p) < 0.05
    assert abs(std_z / std_x - q) < 0.05


def test_sample_shell_positions_reproducible_with_same_seed():
    from dynamite.random_ic_jeans import sample_shell_positions
    seeds1 = sample_shell_positions(p=0.8, q=0.6, n_bundles=50, nE=5,
                                    logrmin=-1.0, logrmax=1.0,
                                    random_seed=99)
    seeds2 = sample_shell_positions(p=0.8, q=0.6, n_bundles=50, nE=5,
                                    logrmin=-1.0, logrmax=1.0,
                                    random_seed=99)
    np.testing.assert_array_equal(seeds1['x'], seeds2['x'])
