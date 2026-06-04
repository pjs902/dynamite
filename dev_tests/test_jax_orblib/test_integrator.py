# dev_tests/test_jax_orblib/test_integrator.py
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from dynamite.jax_orblib.integrator import yoshida4_scan, integrate_orbit_batch


def _harmonic_accel(x, y, z):
    """3D harmonic oscillator: a = -x (unit frequency per dimension)."""
    return -x, -y, -z


def test_energy_conservation():
    """Energy of harmonic oscillator must be conserved to < 1e-8 relative drift."""
    q0 = jnp.array([1.0, 0.0, 0.5], dtype=jnp.float64)
    p0 = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)
    n_steps = 10_000
    dt = 2.0 * jnp.pi / n_steps  # one full period

    positions, momenta = yoshida4_scan(q0, p0, dt, n_steps, _harmonic_accel)

    E0 = 0.5 * (jnp.sum(p0**2) + jnp.sum(q0**2))
    Ef = 0.5 * (jnp.sum(momenta[-1]**2) + jnp.sum(positions[-1]**2))
    drift = abs(float(Ef) - float(E0)) / float(E0)
    assert drift < 1e-8, f"Energy drift too large: {drift:.2e}"


def test_output_shape():
    q0 = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
    p0 = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)
    positions, momenta = yoshida4_scan(q0, p0, 0.01, 500, _harmonic_accel)
    assert positions.shape == (500, 3)
    assert momenta.shape == (500, 3)


def test_orbit_closure():
    """After one full period, the harmonic oscillator should return to IC."""
    q0 = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
    p0 = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)
    n_steps = 50_000
    dt = 2.0 * jnp.pi / n_steps

    positions, momenta = yoshida4_scan(q0, p0, dt, n_steps, _harmonic_accel)
    np.testing.assert_allclose(np.array(positions[-1]), np.array(q0), atol=1e-6,
                               err_msg="Orbit did not close after one period")


def test_batch_integration_shape():
    n_orbits, n_steps = 5, 200
    q0s = jnp.ones((n_orbits, 3), dtype=jnp.float64)
    p0s = jnp.zeros((n_orbits, 3), dtype=jnp.float64).at[:, 1].set(1.0)
    tcirc = jnp.full((n_orbits,), 2.0 * jnp.pi, dtype=jnp.float64)

    positions, momenta = integrate_orbit_batch(
        q0s, p0s, tcirc, n_periods=2, n_steps=n_steps,
        accel_fn=_harmonic_accel
    )
    assert positions.shape == (n_orbits, n_steps, 3)
    assert momenta.shape == (n_orbits, n_steps, 3)
