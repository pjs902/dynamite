"""Jeans-based orbit initial-condition sampling: a radial-shell position
sampler plus an asymmetric-drift Jeans-moment velocity solver, combined
into a self-consistent center regime and a set of perturbation regimes.

See docs/superpowers/specs/2026-07-09-jeans-phase-space-basis-design.md
for the full design rationale, and ~/research/SchwarMax/jeans.py for the
reference implementation this module's Jeans solve is adapted from
(reimplemented in numpy/scipy against Agama's potential/density objects,
using Agama's analytic potential.force() instead of a finite-differenced
potential).
"""
import numpy as np


def sample_shell_positions(p, q, n_bundles, nE, logrmin, logrmax,
                           random_seed):
    """Sample orbit seed POSITIONS stratified by log-uniform radial
    shell, with continuous random angles on the system's intrinsic
    (p, q) ellipsoidal shape within each shell.

    Unlike Agama's density-weighted Density.sample() (used by
    random_ic.sample_seed_points), which is free to under-populate
    low-density outer radii -- the hypothesized cause of the random-IC
    box-orbit-fraction gap, see docs/superpowers/plans/2026-07-09-
    random-ic-go-forward-plan.md Open Item #1 -- this sampler guarantees
    the SAME log-uniform radial coverage the classic grid scheme uses
    (logrmin/logrmax/nE), with n_bundles split evenly across shells.

    Angles are drawn isotropically in (cos(theta), phi) on a unit
    sphere, then mapped onto the (1, p, q)-scaled ellipsoid -- an
    approximation (not exact area-uniform sampling on the true ellipsoid
    surface), but consistent with how dynamite already treats intrinsic
    shape as a single global (p, q) pair elsewhere (e.g.
    TriaxialVisibleComponent.triax_pqu2tpp), not a per-MGE-Gaussian
    shape.

    Parameters
    ----------
    p, q : float -- intrinsic axis ratios (B/A, C/A), same convention as
        parset['p-<stars>'], parset['q-<stars>']
    n_bundles : int -- total seeds; split evenly across nE shells. If
        n_bundles is not evenly divisible by nE, the total returned
        count is (n_bundles // nE) * nE, silently smaller than
        n_bundles -- same convention as sample_multi_regime_seeds.
    nE, logrmin, logrmax : from orblib_settings, same meaning as the
        grid scheme's own radial grid
    random_seed : int

    Returns
    -------
    dict with keys x, y, z, r (each shape ((n_bundles // nE) * nE,)) --
    r is the radius each point was drawn at (for reuse by the Jeans
    solver, which needs cylindrical R, not spherical r, computed by the
    caller from x, y).
    """
    rng = np.random.default_rng(random_seed)
    share = n_bundles // nE
    log_edges = np.linspace(logrmin, logrmax, nE + 1)

    shell_idx = np.repeat(np.arange(nE), share)
    log_r = rng.uniform(log_edges[shell_idx], log_edges[shell_idx + 1])
    r = 10.0 ** log_r

    cos_theta = rng.uniform(-1.0, 1.0, size=r.shape)
    theta = np.arccos(cos_theta)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=r.shape)

    x = r * np.sin(theta) * np.cos(phi)
    y = r * p * np.sin(theta) * np.sin(phi)
    z = r * q * np.cos(theta)
    return {'x': x, 'y': y, 'z': z, 'r': r}


def jeans_moments_batch(R, z, potential, density, anisotropy_b=1.0,
                        z_integ_factor=10.0, n_integ=200, dR=1e-3):
    """Solve the axisymmetric asymmetric-drift Jeans equations for a
    batch of (R, z) positions, following SchwarMax's decomposition
    (~/research/SchwarMax/jeans.py's get_jeans_moments), reimplemented
    in numpy against Agama potential/density objects. Uses Agama's
    analytic potential.force() for the potential-gradient terms (more
    accurate than SchwarMax's own finite-differenced potential); only
    the vertical pressure integral's OWN radial derivative (term2 below)
    still needs finite differencing, since there is no closed form for
    that integral as a function of R.

    Evaluated at phi=0 (i.e. treats the potential/density as
    axisymmetric for this velocity solve) -- a deliberate simplification
    matching SchwarMax's own approach, consistent with this plan's
    Global Constraints (anisotropy_b is one global scalar, not a full
    general solve).

    Parameters
    ----------
    R, z : ndarray, shape (n,) -- cylindrical positions (phi=0 WLOG)
    potential, density : agama.Potential, agama.Density
    anisotropy_b : float -- sigma_R^2 / sigma_z^2
    z_integ_factor : float -- vertical integral upper limit is
        z_integ_factor * max(R, |z|, 1.0) per point (scales the
        integration bound to the system's physical scale, unlike
        SchwarMax's fixed 10.0 upper bound which assumes unit-scale
        SchwarMax internal units)
    n_integ : int -- number of trapezoidal quadrature points for the
        vertical integral
    dR : float -- finite-difference step for the pressure integral's
        own radial derivative (term2)

    Returns
    -------
    dict with keys v_streaming, sigma_R, sigma_z, sigma_phi (each shape
    matching R)
    """
    R = np.asarray(R, dtype=float)
    z = np.asarray(z, dtype=float)
    n = R.shape[0]
    z_max = z_integ_factor * np.maximum(np.maximum(R, np.abs(z)), 1.0)

    def vertical_pressure_integral(R_eval):
        t = np.linspace(0.0, 1.0, n_integ)[None, :]
        z_lo = np.abs(z)[:, None]
        zp = z_lo + t * (z_max[:, None] - z_lo)
        Rp = np.broadcast_to(R_eval[:, None], zp.shape)
        pts = np.stack([Rp.ravel(), np.zeros(Rp.size), zp.ravel()],
                       axis=1)
        nu = density.density(pts).reshape(zp.shape)
        force = potential.force(pts).reshape(zp.shape + (3,))
        dPhi_dz = -force[..., 2]
        return np.trapz(nu * dPhi_dz, zp, axis=1)

    Pzz = vertical_pressure_integral(R)
    pts0 = np.stack([R, np.zeros(n), z], axis=1)
    nu0 = density.density(pts0)
    sigma_z2 = np.maximum(Pzz / nu0, 0.0)
    sigma_z = np.sqrt(sigma_z2)

    sigma_R2 = anisotropy_b * sigma_z2
    sigma_R = np.sqrt(sigma_R2)

    Pzz_plus = vertical_pressure_integral(R + dR)
    Pzz_minus = vertical_pressure_integral(R - dR)
    d_nu_sigR2_dR = anisotropy_b * (Pzz_plus - Pzz_minus) / (2 * dR)

    force0 = potential.force(pts0)
    dPhi_dR = -force0[:, 0]

    term1 = sigma_R2
    term2 = (R / nu0) * d_nu_sigR2_dR
    term3 = R * dPhi_dR
    vphi_total2 = term1 + term2 + term3

    sigma_phi2 = sigma_R2  # SchwarMax's simplifying sigma_phi = sigma_R
    v_streaming2 = np.maximum(vphi_total2 - sigma_phi2, 0.0)
    v_streaming = np.sqrt(v_streaming2)

    return {'v_streaming': v_streaming, 'sigma_R': sigma_R,
            'sigma_z': sigma_z, 'sigma_phi': np.sqrt(sigma_phi2)}
