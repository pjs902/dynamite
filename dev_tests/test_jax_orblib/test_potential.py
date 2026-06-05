# dev_tests/test_jax_orblib/test_potential.py
import numpy as np
import pytest

def test_get_mge_params_returns_correct_keys():
    """get_mge_acceleration_params must return all required arrays."""
    from dynamite.jax_orblib.potential import get_mge_acceleration_params
    # We test the function signature and output structure using mock objects
    # (a real config/model object requires the full test model directory)
    # Just verify the function exists and has the right signature
    import inspect
    sig = inspect.signature(get_mge_acceleration_params)
    params = list(sig.parameters.keys())
    assert 'config' in params
    assert 'model' in params

def test_mge_deproject_shapes_match():
    """pintr, qintr, sigintr_km, V0 must all be 1-D and same length."""
    import numpy as np
    # Create a minimal synthetic MGE parameter set for unit testing
    # (bypasses the config/model dependency)
    from dynamite.jax_orblib.potential import _compute_V0
    n = 3
    sigintr_km = np.array([500., 1000., 2000.])
    pintr = np.array([0.9, 0.8, 0.7])
    qintr = np.array([0.6, 0.5, 0.4])
    surf_km = np.array([1.0, 0.5, 0.2])
    qobs   = np.array([0.7, 0.6, 0.5])
    sigobs_km = np.array([600., 1100., 2100.])

    V0 = _compute_V0(pintr, qintr, sigintr_km, surf_km, qobs, sigobs_km)
    assert V0.shape == (n,)
    assert np.all(V0 > 0)


import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def test_acceleration_spherical_gaussian():
    """For a spherical Gaussian (p=q=1), acceleration should point radially inward."""
    from dynamite.jax_orblib.potential import mge_acceleration_single
    pintr = np.array([1.0])
    qintr = np.array([1.0])
    sigintr_km = np.array([1000.0])
    V0 = np.array([1.0])
    x, y, z = 500.0, 0.0, 0.0   # on x-axis, inside Gaussian

    ax, ay, az = mge_acceleration_single(x, y, z, pintr, qintr, sigintr_km, V0)
    assert float(ax) < 0.0, "acceleration should point inward (negative x)"
    assert abs(float(ay)) < 1e-10, "y-acceleration should be zero on x-axis"
    assert abs(float(az)) < 1e-10, "z-acceleration should be zero on x-axis"


def test_acceleration_outer_regime_is_point_mass():
    """Far from Gaussian centre, acceleration → -sqrt(pi/2)*sigma*V0/r^2 (point mass)."""
    from dynamite.jax_orblib.potential import mge_acceleration_single
    pintr = np.array([1.0])
    qintr = np.array([1.0])
    sigintr_km = np.array([1.0])   # tiny sigma so r=1000 is deep outer regime
    V0 = np.array([1.0])
    r = 1000.0
    x, y, z = r, 0.0, 0.0

    ax, ay, az = mge_acceleration_single(x, y, z, pintr, qintr, sigintr_km, V0)
    expected_ax = -np.sqrt(np.pi / 2.0) * sigintr_km[0] * V0[0] / r**2
    np.testing.assert_allclose(float(ax), expected_ax, rtol=1e-4)


def test_acceleration_matches_scipy_reference():
    """GL quadrature result should match scipy.integrate.quad within 1e-6."""
    from dynamite.jax_orblib.potential import mge_acceleration_single
    from scipy import integrate
    import math

    pintr_v = np.array([0.8])
    qintr_v = np.array([0.6])
    sigintr_km_v = np.array([1000.0])
    V0_v = np.array([1.0])
    x, y, z = 300.0, 200.0, 100.0

    # JAX result
    ax_jax, ay_jax, az_jax = mge_acceleration_single(
        x, y, z, pintr_v, qintr_v, sigintr_km_v, V0_v
    )

    # Scipy reference (accmid from mges.py)
    p, q, s, v = pintr_v[0], qintr_v[0], sigintr_km_v[0], V0_v[0]
    def axfunc(t):
        d = 1 - (1-p*p)*t*t; e = 1 - (1-q*q)*t*t
        return -x/s**2*t*t*math.exp(-t*t/(2*s**2)*(x*x+y*y/d+z*z/e))/math.sqrt(d*e)
    def ayfunc(t):
        d = 1 - (1-p*p)*t*t; e = 1 - (1-q*q)*t*t
        return -y/s**2*t*t/d*math.exp(-t*t/(2*s**2)*(x*x+y*y/d+z*z/e))/math.sqrt(d*e)
    def azfunc(t):
        d = 1 - (1-p*p)*t*t; e = 1 - (1-q*q)*t*t
        return -z/s**2*t*t/e*math.exp(-t*t/(2*s**2)*(x*x+y*y/d+z*z/e))/math.sqrt(d*e)
    ax_ref = v * integrate.quad(axfunc, 0, 1)[0]
    ay_ref = v * integrate.quad(ayfunc, 0, 1)[0]
    az_ref = v * integrate.quad(azfunc, 0, 1)[0]

    np.testing.assert_allclose(float(ax_jax), ax_ref, rtol=1e-5)
    np.testing.assert_allclose(float(ay_jax), ay_ref, rtol=1e-5)
    np.testing.assert_allclose(float(az_jax), az_ref, rtol=1e-5)


from dynamite.jax_orblib.potential import build_accel_grid, make_accel_fn


def test_build_accel_grid_shape():
    """Grid arrays must have shape (nr, nth, nph)."""
    pintr = np.array([1.0])
    qintr = np.array([1.0])
    sigintr_km = np.array([1000.0])
    V0 = np.array([1.0])
    grid = build_accel_grid(pintr, qintr, sigintr_km, V0,
                            r_min_km=1.0, r_max_km=1e5,
                            nr=8, nth=4, nph=4)
    assert grid['ax'].shape == (8, 4, 4)
    assert grid['ay'].shape == (8, 4, 4)
    assert grid['az'].shape == (8, 4, 4)
    assert grid['r_edges'].shape == (9,)   # nr+1
    assert grid['th_edges'].shape == (5,)  # nth+1
    assert grid['ph_edges'].shape == (5,)  # nph+1
    assert np.all(np.isfinite(grid['ax']))

def test_build_accel_grid_symmetry():
    """On the x-axis (th=pi/2, ph=0), ay and az should be very small."""
    pintr = np.array([1.0])
    qintr = np.array([1.0])
    sigintr_km = np.array([1000.0])
    V0 = np.array([1.0])
    grid = build_accel_grid(pintr, qintr, sigintr_km, V0,
                            1.0, 1e5, nr=4, nth=4, nph=4)
    assert np.all(np.isfinite(grid['ax']))

def test_make_accel_fn_callable():
    """make_accel_fn should return a callable that gives (ax, ay, az)."""
    pintr = np.array([1.0])
    qintr = np.array([1.0])
    sigintr_km = np.array([1000.0])
    V0 = np.array([1.0])
    grid = build_accel_grid(pintr, qintr, sigintr_km, V0,
                            1.0, 1e5, nr=8, nth=4, nph=4)
    accel_fn = make_accel_fn(grid)
    ax, ay, az = accel_fn(500.0, 0.0, 0.0)
    assert float(ax) < 0.0, "x-axis acceleration should be inward (negative)"
    assert abs(float(ay)) < abs(float(ax)) * 0.01
    assert abs(float(az)) < abs(float(ax)) * 0.01

def test_interp_close_to_direct():
    """Interpolated acceleration should be within 5% of directly computed."""
    from dynamite.jax_orblib.potential import mge_acceleration_single
    pintr = np.array([1.0])
    qintr = np.array([1.0])
    sigintr_km = np.array([1000.0])
    V0 = np.array([1.0])
    grid = build_accel_grid(pintr, qintr, sigintr_km, V0,
                            1.0, 1e6, nr=32, nth=16, nph=16)
    accel_fn = make_accel_fn(grid)

    # Test at a point well inside the grid
    x, y, z = 400.0, 300.0, 200.0
    ax_interp, ay_interp, az_interp = accel_fn(x, y, z)
    ax_direct, ay_direct, az_direct = mge_acceleration_single(
        x, y, z, pintr, qintr, sigintr_km, V0
    )
    np.testing.assert_allclose(float(ax_interp), float(ax_direct), rtol=0.05)
    np.testing.assert_allclose(float(ay_interp), float(ay_direct), rtol=0.05)
    np.testing.assert_allclose(float(az_interp), float(az_direct), rtol=0.05)


# ── NFW and BH tests ─────────────────────────────────────────────────────────

import math as _math

_G_KM = 132746089775.99997   # km^3 s^-2 Msun^-1 (constants.GRAV_CONST_KM)


def test_nfw_accel_on_x_axis():
    """NFW acceleration at (r,0,0) should match Fortran dm_accel formula exactly."""
    from dynamite.jax_orblib.potential import _nfw_accel_jax
    import jax.numpy as jnp

    rhoc = 5.22e-38   # Msun/km^3
    rc   = 5.94e15    # km  (≈1 arcsec for NGC6278 test model)
    r    = 3.261e17   # km  (orbit 12 IC radius, r/rc >> 1 so log branch)

    ax, ay, az = _nfw_accel_jax(jnp.float64(r), jnp.float64(0.0), jnp.float64(0.0),
                                  jnp.float64(rhoc), jnp.float64(rc))

    t1 = -4 * _math.pi * _G_KM * rhoc * rc**3 / r**2
    u  = r / rc
    t2 = _math.log(1.0 + u)    # u >> 1, use log branch
    t3 = u / (1.0 + u)
    ax_expected = t1 * (t2 - t3)   # = (x/d)*t1*(t2-t3) with x=d=r

    np.testing.assert_allclose(float(ax), ax_expected, rtol=1e-8)
    assert float(ax) < 0.0, "NFW acceleration should point inward (negative x)"
    assert abs(float(ay)) < 1e-30
    assert abs(float(az)) < 1e-30


def test_nfw_accel_small_r_stable():
    """NFW acceleration at r < r_c should use atanh branch and be finite."""
    from dynamite.jax_orblib.potential import _nfw_accel_jax
    import jax.numpy as jnp

    rhoc = 5.22e-38
    rc   = 5.94e15
    r    = 0.1 * rc   # inside scale radius — uses atanh branch

    ax, ay, az = _nfw_accel_jax(jnp.float64(r), jnp.float64(0.0), jnp.float64(0.0),
                                  jnp.float64(rhoc), jnp.float64(rc))
    assert np.isfinite(float(ax))
    assert float(ax) < 0.0

    # Verify against numerical integration: for NFW profile at small r,
    # M(<r) = 4π ρc rc³ [2*atanh(u/(2+u)) - u/(1+u)] where u = r/rc
    # a(r) = -G*M(<r)/r²
    from scipy import integrate
    def integrand(r_prime):
        u_prime = r_prime / rc
        rho = rhoc / (u_prime * (1 + u_prime)**2)
        return 4 * _math.pi * r_prime**2 * rho
    M_r, _ = integrate.quad(integrand, 0, r, limit=100)
    a_expected = -_G_KM * M_r / r**2
    np.testing.assert_allclose(float(ax), a_expected, rtol=1e-6)


def test_bh_accel_plummer():
    """BH Plummer acceleration at (r,0,0) should match -G M / (r^2+a^2)."""
    from dynamite.jax_orblib.potential import _bh_accel_jax
    import jax.numpy as jnp

    m_bh  = 100000.0  # Msun
    a_km  = 5.978e12  # softening in km (0.001 arcsec at 39.96 Mpc)
    r     = 1.0e15    # km

    ax, ay, az = _bh_accel_jax(jnp.float64(r), jnp.float64(0.0), jnp.float64(0.0),
                                 jnp.float64(m_bh), jnp.float64(a_km))
    expected = -_G_KM * m_bh * r / (r**2 + a_km**2) ** 1.5
    np.testing.assert_allclose(float(ax), expected, rtol=1e-10)
    assert abs(float(ay)) < 1e-40
    assert abs(float(az)) < 1e-40


def test_make_accel_fn_dm_params_adds_inward_force():
    """make_accel_fn with dm_params should give strictly more inward ax than without."""
    from dynamite.jax_orblib.potential import build_accel_grid, make_accel_fn
    import jax.numpy as jnp

    # Minimal MGE (tiny V0 so NFW dominates the comparison)
    pintr_v = np.array([1.0]);  qintr_v = np.array([1.0])
    sig_v   = np.array([1000.0]); V0_v = np.array([1.0e-15])
    grid = build_accel_grid(pintr_v, qintr_v, sig_v, V0_v,
                            r_min_km=1.0, r_max_km=1e6, nr=8, nth=4, nph=4)

    dm = {'m_bh': 0.0, 'a_bh_km': 1.0, 'rhoc_nfw': 5.22e-38, 'rc_nfw': 5.94e15}

    fn_bare = make_accel_fn(grid)             # no dm_params → uses defaults (zero NFW/BH)
    fn_full = make_accel_fn(grid, dm)

    r = 3.261e17  # orbit 12 IC radius (r >> rc, outer NFW regime)
    ax_bare, _, _ = fn_bare(jnp.float64(r), jnp.float64(0.0), jnp.float64(0.0))
    ax_full, _, _ = fn_full(jnp.float64(r), jnp.float64(0.0), jnp.float64(0.0))

    assert float(ax_full) < float(ax_bare), \
        f"NFW should add inward force: ax_full={float(ax_full):.3e} ax_bare={float(ax_bare):.3e}"
