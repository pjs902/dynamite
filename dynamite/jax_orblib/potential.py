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

    # Fortran applies ml to surf_km before computing V0 (iniparam_f.f90 line 176:
    # "surf_km = surf_km * upsilon"). Python's _get_intrinsic() deliberately omits ml
    # (comment: "we don't multiply by ml here"), so we apply it here explicitly.
    ml = float(model.parset['ml'])
    V0 = V0 * ml

    return {
        'pintr':      np.array(pintr,      dtype=np.float64),
        'qintr':      np.array(qintr,      dtype=np.float64),
        'sigintr_km': np.array(sigintr_km, dtype=np.float64),
        'V0':         np.array(V0,         dtype=np.float64),
    }


def get_dm_bh_params(config, model):
    """Extract NFW dark halo and Plummer BH parameters for JAX acceleration.

    Mirrors Fortran dmpotent.f90 dm_setup() for NFW (legacy_code=1) and
    iniparam_f.f90 for the BH softening length conversion.

    Only the standard NFW halo (physys.NFW, legacy_code=1) is supported.
    NFW_m200_c and other DH types raise NotImplementedError.

    Parameters
    ----------
    config : dynamite.config_reader.Configuration
    model  : dynamite.model.Model

    Returns
    -------
    dict with keys:
        m_bh      : float — BH mass in Msun (0.0 if no BH)
        a_bh_km   : float — BH Plummer softening in km
        rhoc_nfw  : float — NFW central density in Msun/km^3 (0.0 if no NFW)
        rc_nfw    : float — NFW scale radius in km (1.0 dummy if no NFW)
    """
    import dynamite.physical_system as physys
    from dynamite import constants

    G            = _GRAV_CONST_KM
    arcsec_to_km = constants.ARC_KM(config.system.distMPc)

    # ── Black hole (Plummer) ──────────────────────────────────────────────────
    bh_comp = config.system.get_component_from_class(physys.Plummer)
    if bh_comp is not None:
        m_bh    = float(model.parset[f'm-{bh_comp.name}'])
        a_bh_km = float(model.parset[f'a-{bh_comp.name}']) * arcsec_to_km
    else:
        m_bh    = 0.0
        a_bh_km = 1.0   # dummy; unused when m_bh=0

    # ── NFW dark halo ─────────────────────────────────────────────────────────
    rhoc_nfw = 0.0
    rc_nfw   = 1.0   # dummy; unused when rhoc_nfw=0

    dh_list = config.system.get_all_dark_non_plummer_components()
    if len(dh_list) > 0:
        dh = dh_list[0]
        if not isinstance(dh, physys.NFW):
            raise NotImplementedError(
                f'JAX potential only supports physys.NFW dark halo (legacy_code=1). '
                f'Got {type(dh).__name__}. Implement additional DH types or fall back '
                f'to Fortran orbit integration.'
            )

        dh_name = dh.name
        c_nfw   = float(model.parset[f'c-{dh_name}'])   # concentration R200/r_s
        f_dm    = float(model.parset[f'f-{dh_name}'])   # M200 / M_stars

        # ρ_crit from H (same formula as config_reader.py line 459)
        H_km_s_Mpc = config.system.H                     # e.g. 70.0 km/s/Mpc
        rho_crit = (3.0 * (H_km_s_Mpc * 1e-6 / constants.PARSEC_KM) ** 2 /
                    (8.0 * math.pi * G))

        # Stellar mass (with ml) = Fortran's `totalmass` after surf_km *= upsilon
        stars = config.system.get_unique_triaxial_visible_component()
        mge   = stars.mge_pot
        _, _, _, surf_km, qobs, sigobs_km = mge._get_intrinsic(model, mge.data)
        ml      = float(model.parset['ml'])
        M_stars = 2.0 * math.pi * np.sum(surf_km * ml * qobs * sigobs_km ** 2)

        # NFW ρ_c and r_c (Fortran dmpotent.f90 dm_setup case 1)
        rhoc_nfw = ((200.0 / 3.0) * rho_crit * c_nfw ** 3 /
                    (math.log(1.0 + c_nfw) - c_nfw / (1.0 + c_nfw)))
        rc_nfw   = (3.0 * f_dm * M_stars /
                    (800.0 * math.pi * rho_crit * c_nfw ** 3)) ** (1.0 / 3.0)

    return {
        'm_bh':     m_bh,
        'a_bh_km':  a_bh_km,
        'rhoc_nfw': rhoc_nfw,
        'rc_nfw':   rc_nfw,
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


def _nfw_accel_jax(x, y, z, rhoc, rc):
    """NFW dark halo acceleration. Matches Fortran dmpotent.f90 dm_accel case(1).

    Uses the identity log(1+u) = 2*atanh(u/(2+u)) for the u < 1 branch
    to keep JAX-traceable via jnp.where (both branches evaluated symbolically).
    """
    d2 = x * x + y * y + z * z
    d  = jnp.sqrt(d2 + 1e-60)          # 1e-60 guards against d=0 in symbolic eval
    t1 = -4.0 * jnp.pi * _GRAV_CONST_KM * rhoc * rc ** 3 / (d2 + 1e-60)
    u  = d / rc
    t2 = jnp.where(
        u >= 1.0,
        jnp.log(1.0 + u),
        2.0 * jnp.arctanh(u / (2.0 + u)),   # numerically stable for u << 1
    )
    t3 = u / (1.0 + u)
    # Direction: (x/d, y/d, z/d), magnitude: t1*(t2-t3)
    ar_over_d = t1 * (t2 - t3) / (d + 1e-60)
    return (ar_over_d * x), (ar_over_d * y), (ar_over_d * z)


def _bh_accel_jax(x, y, z, m_bh, a_km):
    """Plummer black hole acceleration. Matches Fortran dmpotent.f90 dm_accel."""
    d2 = x * x + y * y + z * z
    t  = -_GRAV_CONST_KM * m_bh * (d2 + a_km * a_km) ** (-1.5)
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


# ---------------------------------------------------------------------------
# Precomputed spherical-polar acceleration grid (Tasks 5-6)
# ---------------------------------------------------------------------------

def build_accel_grid(pintr, qintr, sigintr_km, V0,
                     r_min_km, r_max_km,
                     nr=120, nth=24, nph=24, chunk_size=4096):
    """Precompute acceleration at spherical-polar grid nodes via vmap.

    Grid covers [r_min, r_max] log-spaced in r, [0, pi/2] in theta and phi
    (positive octant only; 8-fold symmetry exploited at lookup time).

    Processes grid points in chunks to avoid OOM from large intermediate arrays
    (MGE acceleration involves 32-point GL quadrature per Gaussian, so
    vmap over millions of points simultaneously would require gigabytes of
    intermediate memory).

    Parameters
    ----------
    pintr, qintr, sigintr_km, V0 : (ngauss,) arrays from get_mge_acceleration_params
    r_min_km, r_max_km : float — radial grid extent in km
    nr, nth, nph : int — grid resolution
    chunk_size : int — number of grid points per vmap batch

    Returns
    -------
    dict with ax, ay, az (shape [nr, nth, nph]) and r_edges, th_edges, ph_edges
    """
    r_edges  = np.geomspace(r_min_km, r_max_km, nr + 1)
    th_edges = np.linspace(0.0, np.pi / 2.0, nth + 1)
    ph_edges = np.linspace(0.0, np.pi / 2.0, nph + 1)

    # Cell-centre coordinates (geometric mean for r, arithmetic for angles)
    r_c  = np.sqrt(r_edges[:-1] * r_edges[1:])
    th_c = (th_edges[:-1] + th_edges[1:]) / 2.0
    ph_c = (ph_edges[:-1] + ph_edges[1:]) / 2.0

    # Build flat (N, 3) Cartesian coordinate array for all grid nodes
    R, TH, PH = np.meshgrid(r_c, th_c, ph_c, indexing='ij')
    xs = (R * np.sin(TH) * np.cos(PH)).ravel()
    ys = (R * np.sin(TH) * np.sin(PH)).ravel()
    zs = (R * np.cos(TH)).ravel()
    coords = np.stack([xs, ys, zs], axis=1)   # (nr*nth*nph, 3) numpy array

    # Convert MGE params to JAX arrays once
    p_j = jnp.array(pintr,      dtype=jnp.float64)
    q_j = jnp.array(qintr,      dtype=jnp.float64)
    s_j = jnp.array(sigintr_km, dtype=jnp.float64)
    v_j = jnp.array(V0,         dtype=jnp.float64)

    @jax.jit
    def accel_chunk(xyz_chunk):
        def accel_at_xyz(xyz):
            ax, ay, az = mge_acceleration_single(
                xyz[0], xyz[1], xyz[2], p_j, q_j, s_j, v_j
            )
            return jnp.array([ax, ay, az])
        return jax.vmap(accel_at_xyz)(xyz_chunk)

    # Process grid in chunks to limit peak memory usage
    n_total = len(coords)
    chunks = [
        np.array(accel_chunk(jnp.array(coords[i:i + chunk_size], dtype=jnp.float64)))
        for i in range(0, n_total, chunk_size)
    ]
    all_accels = np.concatenate(chunks, axis=0)   # (nr*nth*nph, 3)

    shape = (nr, nth, nph)
    return {
        'ax':       all_accels[:, 0].reshape(shape),
        'ay':       all_accels[:, 1].reshape(shape),
        'az':       all_accels[:, 2].reshape(shape),
        'r_edges':  r_edges,
        'th_edges': th_edges,
        'ph_edges': ph_edges,
        'r_min':    r_min_km,
        'r_max':    r_max_km,
    }


def make_accel_fn(grid, dm_params=None):
    """Return a JIT-compiled acceleration function: MGE grid + NFW + BH Plummer.

    Exploits 8-fold symmetry for the MGE grid lookup. NFW and BH are analytic
    and spherically symmetric — no grid needed for them.

    Parameters
    ----------
    grid : dict from build_accel_grid
    dm_params : dict from get_dm_bh_params, or None (→ zero BH and NFW)

    Returns
    -------
    accel_fn(x, y, z) → (ax, ay, az)  — jit-compilable, vmappable
    """
    from jax.scipy.ndimage import map_coordinates

    ax_g = jnp.array(grid['ax'], dtype=jnp.float64)
    ay_g = jnp.array(grid['ay'], dtype=jnp.float64)
    az_g = jnp.array(grid['az'], dtype=jnp.float64)

    log_r_min = float(np.log(grid['r_min']))
    log_r_max = float(np.log(grid['r_max']))
    nr, nth, nph = ax_g.shape

    # DM/BH params as Python scalars → become compile-time constants in the closure
    if dm_params is None:
        dm_params = {'m_bh': 0.0, 'a_bh_km': 1.0, 'rhoc_nfw': 0.0, 'rc_nfw': 1.0}
    m_bh    = jnp.float64(dm_params['m_bh'])
    a_bh_km = jnp.float64(dm_params['a_bh_km'])
    rhoc    = jnp.float64(dm_params['rhoc_nfw'])
    rc      = jnp.float64(dm_params['rc_nfw'])

    @jax.jit
    def accel_fn(x, y, z):
        # ── MGE: fold into positive octant, look up grid, restore signs ───────
        sx = jnp.sign(x); absx = jnp.abs(x)
        sy = jnp.sign(y); absy = jnp.abs(y)
        sz = jnp.sign(z); absz = jnp.abs(z)

        r  = jnp.sqrt(absx ** 2 + absy ** 2 + absz ** 2)
        th = jnp.arccos(jnp.clip(absz / (r + 1e-30), 0.0, 1.0))
        ph = jnp.arctan2(absy, absx + 1e-30)

        i_r  = (jnp.log(r + 1e-30) - log_r_min) / (log_r_max - log_r_min) * nr - 0.5
        i_th = th / (jnp.pi / 2.0) * nth - 0.5
        i_ph = ph / (jnp.pi / 2.0) * nph - 0.5

        coords = jnp.array([[i_r], [i_th], [i_ph]])
        ax_mge = sx * map_coordinates(ax_g, coords, order=1, mode='nearest')[0]
        ay_mge = sy * map_coordinates(ay_g, coords, order=1, mode='nearest')[0]
        az_mge = sz * map_coordinates(az_g, coords, order=1, mode='nearest')[0]

        # ── NFW dark halo (analytic, spherically symmetric) ───────────────────
        ax_nfw, ay_nfw, az_nfw = _nfw_accel_jax(x, y, z, rhoc, rc)

        # ── Black hole (Plummer softened, spherically symmetric) ──────────────
        ax_bh, ay_bh, az_bh = _bh_accel_jax(x, y, z, m_bh, a_bh_km)

        return (ax_mge + ax_nfw + ax_bh,
                ay_mge + ay_nfw + ay_bh,
                az_mge + az_nfw + az_bh)

    return accel_fn
