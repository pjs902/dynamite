# dynamite/jax_orblib/integrator.py
import jax
import jax.numpy as jnp
from jax import lax
import diffrax
from dynamite.jax_orblib.dop853 import DOP853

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


def integrate_orbit_adaptive(q0, p0, tcirc, n_periods, n_steps, accel_fn,
                              rtol=1e-8, atol=1e-10, max_steps=512 * 1024,
                              use_dop853=True):
    """Integrate one orbit using an adaptive Runge-Kutta solver.

    By default uses DOP853 (Hairer's 8th-order 13-stage method), which produces
    the same step sequence as the Fortran reference implementation.  Pass
    use_dop853=False to fall back to diffrax Dopri8 (Prince-Dormand 8/7).

    Saves n_steps uniformly-spaced snapshots over n_periods*tcirc.

    This function is vmappable: tcirc may be a JAX traced scalar (no float()
    conversion), so jax.vmap(integrate_orbit_adaptive) works directly.

    Parameters
    ----------
    q0 : (3,) float64 — initial position
    p0 : (3,) float64 — initial momentum (= velocity for unit mass)
    tcirc : float or JAX scalar — circular period of the orbit
    n_periods : int — number of orbital periods to integrate
    n_steps : int — number of uniformly-spaced output snapshots
    accel_fn : callable(x, y, z) → (ax, ay, az)
    rtol, atol : float — relative/absolute tolerances for the adaptive controller
    max_steps : int — upper bound on internal adaptive steps (budget per orbit)
    use_dop853 : bool — if True use DOP853 (matches Fortran); if False use Dopri8

    Returns
    -------
    positions : (n_steps, 3) float64
    momenta   : (n_steps, 3) float64
    """
    # Keep tcirc as a JAX value (no float() conversion) so this function is
    # safe to call under jax.vmap with per-orbit tcirc arrays.
    t_end = tcirc * n_periods

    # Uniformly-spaced save times; skip t=0 to match Fortran SOLOUT offset.
    ts = jnp.linspace(jnp.float64(0.0), t_end, n_steps + 1)[1:]  # (n_steps,)

    def ode_rhs(t, y, args):
        q, p = y[:3], y[3:]
        a = jnp.array(accel_fn(q[0], q[1], q[2]), dtype=jnp.float64)
        return jnp.concatenate([p, a])

    y0 = jnp.concatenate([q0, p0])
    dt0 = t_end / (n_steps * 10)  # conservative initial step
    solver = DOP853() if use_dop853 else diffrax.Dopri8()

    # diffrax default PIDController (pcoeff=0, icoeff=1) gives effective
    # exponent = 1/error_order = 1/8, which matches Fortran DOP853's EXPO1=1/8.
    controller = diffrax.PIDController(rtol=rtol, atol=atol)

    sol = diffrax.diffeqsolve(
        terms=diffrax.ODETerm(ode_rhs),
        solver=solver,
        t0=jnp.float64(0.0),
        t1=t_end,
        dt0=dt0,
        y0=y0,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=controller,
        max_steps=max_steps,
    )
    ys = sol.ys          # (n_steps, 6)
    return ys[:, :3], ys[:, 3:]


def integrate_orbit_batch_adaptive(q0s, p0s, tcirc, n_periods, n_steps, accel_fn,
                                   rtol=1e-8, atol=1e-10, max_steps=512 * 1024,
                                   use_dop853=True):
    """Integrate a batch of orbits in parallel via vmap over an adaptive integrator.

    By default uses DOP853 (Hairer's exact algorithm, matching the Fortran reference)
    vmapped across all orbits simultaneously.  Each orbit's internal step size is
    chosen automatically to satisfy (rtol, atol), so highly eccentric orbits that
    pass close to the galactic centre are integrated correctly.

    This is the correct path for box orbits, which start at rest (v=0) and fall
    through pericentre.  Fixed-step Yoshida4 cannot resolve pericentre for outer
    energy shells (tcirc >> pericentre-crossing-time), but the adaptive integrator
    adjusts step size automatically.

    Parameters
    ----------
    q0s : (n_orbits, 3) float64 — initial positions
    p0s : (n_orbits, 3) float64 — initial momenta
    tcirc : (n_orbits,) float64 — circular period per orbit (physical units)
    n_periods : int — number of orbital periods to integrate
    n_steps : int — number of uniformly-spaced output snapshots per orbit
    accel_fn : callable(x, y, z) → (ax, ay, az)
    rtol, atol : float — relative/absolute tolerances
    max_steps : int — upper bound on internal adaptive steps (budget per orbit);
        set conservatively — when one orbit in the batch needs more steps than
        max_steps the integration will fail silently (diffrax masks out overrun
        steps).  512K covers NGC5139-scale box orbits with DOP853 at rtol=1e-8.
    use_dop853 : bool — if True use DOP853 (matches Fortran); if False use Dopri8

    Returns
    -------
    positions : (n_orbits, n_steps, 3) float64
    momenta   : (n_orbits, n_steps, 3) float64
    """
    def one_orbit(q0, p0, tc):
        return integrate_orbit_adaptive(
            q0, p0, tc, n_periods, n_steps, accel_fn, rtol, atol, max_steps,
            use_dop853=use_dop853
        )

    positions, momenta = jax.vmap(one_orbit)(q0s, p0s, tcirc)
    return positions, momenta


def integrate_orbit_batch(q0s, p0s, tcirc, n_periods, n_steps, accel_fn):
    """Integrate a batch of orbits in parallel via vmap over Yoshida4.

    Uses the symplectic Yoshida4 fixed-step integrator vmapped across all orbits
    in the batch.  Each orbit's time step is dt = tcirc * n_periods / n_steps so
    every orbit takes exactly n_steps steps regardless of period (uniform vmap).

    This is the fast path for library integration.  It requires the BH Plummer
    softening radius to be large enough that pericentre passages are resolved by
    the fixed step — with a_bh >= 0.05 arcsec and n_steps=50000 this is satisfied
    for the NGC6278/NGC5139 orbit grids.  For diagnostic single-orbit work with
    very tight tolerances, use integrate_orbit_adaptive instead.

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
