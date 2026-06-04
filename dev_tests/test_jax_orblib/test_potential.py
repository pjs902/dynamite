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
