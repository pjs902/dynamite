# dynamite/jax_orblib/integrator.py
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

# Yoshida 4th-order symplectic composition coefficients (Yoshida 1990)
_GAMMA = 2.0 ** (1.0 / 3.0)
_W1   = 1.0 / (2.0 - _GAMMA)
_W0   = -_GAMMA / (2.0 - _GAMMA)

_C = jnp.array([_W1 / 2.0,
                (_W0 + _W1) / 2.0,
                (_W0 + _W1) / 2.0,
                _W1 / 2.0], dtype=jnp.float64)

_D = jnp.array([_W1, _W0, _W1], dtype=jnp.float64)


def _yoshida4_step(q, p, dt, accel_fn):
    """One Yoshida 4th-order symplectic step (3 leapfrog sub-stages)."""
    q = q + _C[0] * dt * p
    a = jnp.array(accel_fn(q[0], q[1], q[2]), dtype=jnp.float64)
    p = p + _D[0] * dt * a

    q = q + _C[1] * dt * p
    a = jnp.array(accel_fn(q[0], q[1], q[2]), dtype=jnp.float64)
    p = p + _D[1] * dt * a

    q = q + _C[2] * dt * p
    a = jnp.array(accel_fn(q[0], q[1], q[2]), dtype=jnp.float64)
    p = p + _D[2] * dt * a

    q = q + _C[3] * dt * p
    return q, p


def yoshida4_scan(q0, p0, dt, n_steps, accel_fn):
    """Integrate n_steps steps and return all (position, momentum) snapshots.

    Parameters
    ----------
    q0 : (3,) float64 — initial position
    p0 : (3,) float64 — initial momentum (= velocity for unit mass)
    dt : float — fixed time step
    n_steps : int — number of steps to take
    accel_fn : callable(x, y, z) → (ax, ay, az)

    Returns
    -------
    positions : (n_steps, 3) float64
    momenta   : (n_steps, 3) float64
    """
    def step(carry, _):
        q, p = carry
        q, p = _yoshida4_step(q, p, dt, accel_fn)
        return (q, p), (q, p)

    _, (positions, momenta) = lax.scan(step, (q0, p0), None, length=n_steps)
    return positions, momenta


def integrate_orbit_batch(q0s, p0s, tcirc, n_periods, n_steps, accel_fn):
    """Integrate a batch of orbits in parallel via vmap.

    Each orbit's time step is dt = tcirc * n_periods / n_steps, so all orbits
    run the same number of steps regardless of their period (uniform vmap).

    Parameters
    ----------
    q0s : (n_orbits, 3) float64 — initial positions
    p0s : (n_orbits, 3) float64 — initial momenta
    tcirc : (n_orbits,) float64 — circular period per orbit (physical units)
    n_periods : int — number of orbital periods to integrate
    n_steps : int — total fixed step count per orbit
    accel_fn : callable(x, y, z) → (ax, ay, az)

    Returns
    -------
    positions : (n_orbits, n_steps, 3) float64
    momenta   : (n_orbits, n_steps, 3) float64
    """
    def one_orbit(q0, p0, tc):
        dt = tc * n_periods / n_steps
        return yoshida4_scan(q0, p0, dt, n_steps, accel_fn)

    positions, momenta = jax.vmap(one_orbit)(q0s, p0s, tcirc)
    return positions, momenta
