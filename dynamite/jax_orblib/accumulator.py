# dynamite/jax_orblib/accumulator.py
"""
Orbit accumulator functions for the JAX orbit integration pipeline.

After orbit integration, these functions:
  - project_trajectory  : rotate trajectory to sky coordinates for all 8 symmetry folds
  - find_apertures_box  : find which box aperture each sky point falls in
  - accumulate_losvd    : scatter-add LOS velocities into per-aperture velocity histogram
  - accumulate_qgrid    : bin orbit trajectory into 16-channel spherical-polar density grid
"""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# All 8 sign combinations for triaxial symmetry (x, y, z)
_SYMMETRY_SIGNS = jnp.array(
    [[sx, sy, sz] for sx in [1, -1] for sy in [1, -1] for sz in [1, -1]],
    dtype=jnp.float64,
)  # shape (8, 3)


def _rotation_matrix(theta, phi, psi):
    """3×3 rotation matrix from viewing angles (ZXZ Euler convention).

    Maps intrinsic (x,y,z) → sky: row 0 = x_sky, row 1 = y_sky, row 2 = z_los.
    Matches the Fortran 'project' subroutine convention.
    """
    ct, st = jnp.cos(theta), jnp.sin(theta)
    cp, sp = jnp.cos(phi),   jnp.sin(phi)
    cw, sw = jnp.cos(psi),   jnp.sin(psi)

    return jnp.array([
        [ cw*cp - sw*ct*sp,  cw*sp + sw*ct*cp,  sw*st],
        [-sw*cp - cw*ct*sp, -sw*sp + cw*ct*cp,  cw*st],
        [         st*sp,            -st*cp,         ct],
    ], dtype=jnp.float64)


def project_trajectory(positions, velocities, theta, phi, psi):
    """Project one orbit trajectory to sky coordinates for all 8 symmetry folds.

    Parameters
    ----------
    positions  : (n_steps, 3) float64
    velocities : (n_steps, 3) float64
    theta, phi, psi : scalar float64 — viewing angles in radians

    Returns
    -------
    sky_xy  : (8*n_steps, 2) float64 — sky-plane (x', y') coordinates
    los_vel : (8*n_steps,) float64   — line-of-sight velocity (z' component)
    """
    R = _rotation_matrix(theta, phi, psi)

    def project_one_fold(signs):
        pos_fold = positions * signs[None, :]   # (n_steps, 3)
        vel_fold = velocities * signs[None, :]
        sky_pos = jnp.einsum('ij,nj->ni', R, pos_fold)   # (n_steps, 3)
        sky_vel = jnp.einsum('ij,nj->ni', R, vel_fold)
        return sky_pos[:, :2], sky_vel[:, 2]

    all_sky, all_los = jax.vmap(project_one_fold)(_SYMMETRY_SIGNS)
    # all_sky: (8, n_steps, 2), all_los: (8, n_steps)
    return all_sky.reshape(-1, 2), all_los.reshape(-1)


def find_apertures_box(sky_xy, centres, half_widths, position_angles):
    """Find which box aperture each sky point falls in.

    Parameters
    ----------
    sky_xy          : (n_points, 2) float64
    centres         : (n_ap, 2) float64 — aperture centres
    half_widths     : (n_ap, 2) float64 — half-widths in (x', y') after PA rotation
    position_angles : (n_ap,) float64   — position angle of each aperture (radians)

    Returns
    -------
    indices : (n_points,) int32 — aperture index per point, -1 if outside all
    """
    def point_in_ap(xy, centre, hw, pa):
        dx = xy[0] - centre[0]
        dy = xy[1] - centre[1]
        cp, sp = jnp.cos(pa), jnp.sin(pa)
        dx_rot =  cp * dx + sp * dy
        dy_rot = -sp * dx + cp * dy
        return (jnp.abs(dx_rot) <= hw[0]) & (jnp.abs(dy_rot) <= hw[1])

    def find_for_one_point(xy):
        in_ap = jax.vmap(lambda c, hw, pa: point_in_ap(xy, c, hw, pa))(
            centres, half_widths, position_angles
        )  # (n_ap,) bool
        first_idx = jnp.argmax(in_ap)
        return jnp.where(in_ap[first_idx], first_idx, jnp.int32(-1))

    return jax.vmap(find_for_one_point)(sky_xy).astype(jnp.int32)


def accumulate_losvd(ap_indices, los_vels, v_edges, n_ap):
    """Scatter-add LOS velocities into per-aperture velocity histogram.

    Parameters
    ----------
    ap_indices : (n_points,) int32 — aperture index per point, -1 = outside
    los_vels   : (n_points,) float64
    v_edges    : (n_vbins+1,) float64 — velocity bin edges
    n_ap       : int — number of apertures

    Returns
    -------
    losvd : (n_ap, n_vbins) float64 — raw counts (unnormalised)
    """
    n_vbins = len(v_edges) - 1
    v_min, v_max = v_edges[0], v_edges[-1]

    vbin = jnp.floor(
        (los_vels - v_min) / (v_max - v_min) * n_vbins
    ).astype(jnp.int32)
    vbin = jnp.clip(vbin, 0, n_vbins - 1)

    valid = ap_indices >= 0
    # Points outside all apertures scatter into a throwaway slot at index n_ap*n_vbins
    flat_idx = jnp.where(valid, ap_indices * n_vbins + vbin, n_ap * n_vbins)

    losvd_flat = jnp.zeros(n_ap * n_vbins + 1, dtype=jnp.float64)
    losvd_flat = losvd_flat.at[flat_idx].add(1.0)
    return losvd_flat[:n_ap * n_vbins].reshape(n_ap, n_vbins)


def accumulate_qgrid(positions, velocities, r_edges, th_edges, ph_edges):
    """Accumulate orbit trajectory points into a 16-channel intrinsic qgrid.

    Channel 0 = density (counts). Channels 1-15 are zeroed (intrinsic velocity
    moments — not needed by the weight solver, only by analysis.py).

    Uses 8-fold symmetry: all points folded into positive octant before binning.

    Parameters
    ----------
    positions  : (n_steps, 3) float64
    velocities : (n_steps, 3) float64  (unused for channel 0; reserved for channels 1-15)
    r_edges    : (nr+1,) float64
    th_edges   : (nth+1,) float64
    ph_edges   : (nph+1,) float64

    Returns
    -------
    qgrid : (16, nph, nth, nr) float64
    """
    nr  = len(r_edges)  - 1
    nth = len(th_edges) - 1
    nph = len(ph_edges) - 1

    x = jnp.abs(positions[:, 0])
    y = jnp.abs(positions[:, 1])
    z = jnp.abs(positions[:, 2])

    r  = jnp.sqrt(x**2 + y**2 + z**2)
    th = jnp.arccos(jnp.clip(z / (r + 1e-30), 0.0, 1.0))
    ph = jnp.arctan2(y, x + 1e-30)

    ir  = jnp.clip(jnp.searchsorted(r_edges,  r,  side='right') - 1, 0, nr  - 1)
    ith = jnp.clip(jnp.searchsorted(th_edges, th, side='right') - 1, 0, nth - 1)
    iph = jnp.clip(jnp.searchsorted(ph_edges, ph, side='right') - 1, 0, nph - 1)

    flat_idx = iph * (nth * nr) + ith * nr + ir

    counts_flat = jnp.zeros(nph * nth * nr, dtype=jnp.float64)
    counts_flat = counts_flat.at[flat_idx].add(1.0)

    qgrid = jnp.zeros((16, nph, nth, nr), dtype=jnp.float64)
    qgrid = qgrid.at[0].set(counts_flat.reshape(nph, nth, nr))
    return qgrid
