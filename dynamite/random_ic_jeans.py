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
