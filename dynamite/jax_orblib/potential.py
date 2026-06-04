# dynamite/jax_orblib/potential.py
"""
MGE potential acceleration parameters for JAX orbit integration.

Extracts per-Gaussian intrinsic parameters (pintr, qintr, sigintr_km, V0)
from the galaxy configuration using the same deprojection logic as mges.py.
"""
import math
import numpy as np
import jax.numpy as jnp
import jax

# Gravitational constant in km^3 s^-2 M_sun^-1
# Matches dynamite/constants.py: GRAV_CONST_KM = 6.67428e-11 * 1.98892e30 / 1e9
_GRAV_CONST_KM = 6.67428e-11 * 1.98892e30 / 1e9

# 32-point Gauss-Legendre nodes and weights mapped to [0, 1]
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)
_GL_T = jnp.array((_GL_NODES + 1.0) / 2.0, dtype=jnp.float64)
_GL_W = jnp.array(_GL_WEIGHTS / 2.0,        dtype=jnp.float64)

_INNER_FRAC = 0.0001
_OUTER_FRAC = 300.0


def _compute_V0(pintr, qintr, sigintr_km, surf_km, qobs, sigobs_km):
    """Compute V0 per Gaussian from intrinsic and observed MGE params.

    Matches mges.py lines 655-659 exactly.

    Parameters
    ----------
    pintr, qintr : array_like, shape (ngauss,)
        Intrinsic middle/minor axis ratios.
    sigintr_km : array_like, shape (ngauss,)
        Intrinsic Gaussian sigma in km.
    surf_km, qobs, sigobs_km : array_like, shape (ngauss,)
        Observed MGE surface brightness, axis ratio, and sigma.

    Returns
    -------
    V0 : ndarray, shape (ngauss,)
        Potential normalization constant per Gaussian.
    """
    pintr = np.asarray(pintr)
    qintr = np.asarray(qintr)
    sigintr_km = np.asarray(sigintr_km)
    surf_km = np.asarray(surf_km)
    qobs = np.asarray(qobs)
    sigobs_km = np.asarray(sigobs_km)

    dens = (surf_km * qobs * sigobs_km**2 /
            (math.sqrt(math.tau) * pintr * qintr * sigintr_km**3))
    V0 = (4.0 * math.pi * _GRAV_CONST_KM
          * sigintr_km**2 * pintr * qintr * dens)
    return V0


def get_mge_acceleration_params(config, model):
    """Extract per-Gaussian intrinsic MGE parameters needed for acceleration.

    Uses the existing mges.MGE._get_intrinsic() method and the V0 formula
    from get_intrinsic_masses(), so the deprojection is identical to the
    Fortran (verified in mges.py).

    Parameters
    ----------
    config : dynamite.config_reader.Configuration
    model  : dynamite.model.Model

    Returns
    -------
    dict with keys:
        pintr      : (ngauss,) float64 -- intrinsic middle/major axis ratio
        qintr      : (ngauss,) float64 -- intrinsic minor/major axis ratio
        sigintr_km : (ngauss,) float64 -- intrinsic Gaussian sigma in km
        V0         : (ngauss,) float64 -- potential normalization constant
    """
    stars = config.system.get_unique_triaxial_visible_component()
    mge   = stars.mge_pot

    intr_props = mge._get_intrinsic(model, mge.data)
    pintr, qintr, sigintr_km, surf_km, qobs, sigobs_km = intr_props

    V0 = _compute_V0(pintr, qintr, sigintr_km, surf_km, qobs, sigobs_km)

    return {
        'pintr':      np.array(pintr,      dtype=np.float64),
        'qintr':      np.array(qintr,      dtype=np.float64),
        'sigintr_km': np.array(sigintr_km, dtype=np.float64),
        'V0':         np.array(V0,         dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# MGE acceleration via 32-pt Gauss-Legendre quadrature
# ---------------------------------------------------------------------------

def _accel_integrand(t, x, y, z, p, q, sigma):
    """Return (ax_integrand, ay_integrand, az_integrand) at parameter t ∈ [0,1].
    Direct translation of axfunc/ayfunc/azfunc from mges.py accmid().
    """
    d = 1.0 - (1.0 - p * p) * t * t
    e = 1.0 - (1.0 - q * q) * t * t
    core = jnp.exp(-t * t / (2.0 * sigma * sigma) *
                   (x * x + y * y / d + z * z / e)) / jnp.sqrt(d * e)
    return (-x / sigma**2 * t**2 * core,
            -y / sigma**2 * t**2 / d * core,
            -z / sigma**2 * t**2 / e * core)


def _accel_mid_one(x, y, z, p, q, sigma, V0):
    """GL quadrature acceleration for one Gaussian (middle regime)."""
    # vmap _accel_integrand over the 32 GL nodes
    vals = jax.vmap(lambda t: jnp.array(_accel_integrand(t, x, y, z, p, q, sigma)))(_GL_T)
    # vals shape: (32, 3)
    ax = V0 * jnp.dot(_GL_W, vals[:, 0])
    ay = V0 * jnp.dot(_GL_W, vals[:, 1])
    az = V0 * jnp.dot(_GL_W, vals[:, 2])
    return ax, ay, az


def _accel_outer_one(x, y, z, sigma, V0):
    """Point-mass approximation for one Gaussian (outer regime, r > 300*sigma)."""
    d2 = x * x + y * y + z * z
    t = -jnp.sqrt(jnp.pi / 2.0) * sigma * V0 * d2**(-1.5)
    return t * x, t * y, t * z


def _accel_one_gaussian(x, y, z, p, q, sigma, V0):
    """Select regime and compute acceleration for one Gaussian component."""
    d2 = x * x + y * y + z * z
    outer_r2 = (_OUTER_FRAC * sigma) ** 2

    ax_mid, ay_mid, az_mid = _accel_mid_one(x, y, z, p, q, sigma, V0)
    ax_out, ay_out, az_out = _accel_outer_one(x, y, z, sigma, V0)

    ax = jnp.where(d2 >= outer_r2, ax_out, ax_mid)
    ay = jnp.where(d2 >= outer_r2, ay_out, ay_mid)
    az = jnp.where(d2 >= outer_r2, az_out, az_mid)
    return ax, ay, az


def mge_acceleration_single(x, y, z, pintr, qintr, sigintr_km, V0):
    """Total acceleration at (x,y,z) summed over all Gaussian components.

    Parameters
    ----------
    x, y, z : float — position in km
    pintr, qintr, sigintr_km, V0 : (ngauss,) arrays

    Returns
    -------
    ax, ay, az : scalar floats
    """
    pintr_j   = jnp.array(pintr,      dtype=jnp.float64)
    qintr_j   = jnp.array(qintr,      dtype=jnp.float64)
    sigintr_j = jnp.array(sigintr_km, dtype=jnp.float64)
    V0_j      = jnp.array(V0,         dtype=jnp.float64)

    def one_gauss(p, q, s, v):
        return jnp.array(_accel_one_gaussian(
            jnp.float64(x), jnp.float64(y), jnp.float64(z), p, q, s, v
        ))

    # vmap over Gaussians
    accels = jax.vmap(one_gauss)(pintr_j, qintr_j, sigintr_j, V0_j)
    # accels: (ngauss, 3)
    total = accels.sum(axis=0)
    return total[0], total[1], total[2]
