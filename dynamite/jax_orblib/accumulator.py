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
# Order: [(sx,sy,sz) for sx in [1,-1] for sy in [1,-1] for sz in [1,-1]]
_SYMMETRY_SIGNS = jnp.array(
    [[sx, sy, sz] for sx in [1, -1] for sy in [1, -1] for sz in [1, -1]],
    dtype=jnp.float64,
)  # shape (8, 3)

# --------------------------------------------------------------------------
# Fortran velocity-sign correction factors per orbit type per projection.
#
# In Fortran orblib_f.f90, the 8 projections apply psgn to positions but
# a type-dependent vsgn to velocities. For Box/Stochastic (types 4,5) vsgn
# equals psgn; for tube orbits (types 1-3) some projections have vsgn=-psgn.
#
# The mapping from JAX sign index (0-7, ordered as above) to Fortran
# projection number (1-8) is:
#   JAX[0]=(+,+,+) → Fortran proj 1   JAX[1]=(+,+,−) → proj 5
#   JAX[2]=(+,−,+) → Fortran proj 4   JAX[3]=(+,−,−) → proj 8
#   JAX[4]=(−,+,+) → Fortran proj 2   JAX[5]=(−,+,−) → proj 6
#   JAX[6]=(−,−,+) → Fortran proj 3   JAX[7]=(−,−,−) → proj 7
#
# For each orbit type the velocity sign factor (+1 or -1) applied to the
# LOS component is determined from the Fortran vsgn tables.  The scalar
# factor is: sign(dot(R_LOS, vsgn)) / sign(dot(R_LOS, psgn)) evaluated
# symbolically; because R_LOS = (st*sp, -st*cp, ct) the effect is simply
# whether vsgn matches psgn or is inverted.
#
# Summary per orbit type (LOS velocity sign relative to psgn convention):
#   Type 1 (X-tube): proj 3,4,5,6 → flip  ≡ JAX indices 1,2,5,6 → flip
#   Type 2 (Y-tube): proj 2,4,5,7 → flip  ≡ JAX indices 1,2,4,6 → flip
#   Type 3 (Z-tube): proj 2,4,6,8 → flip  ≡ JAX indices 2,3,4,5 → flip
#   Type 4 (Box)   : no flip (vsgn == psgn for all projections)
#   Type 5 (Stoch) : same as Box, no flip
#
# _VEL_SIGN_CORRECTION[orbit_type][jax_idx] = +1 or -1
# orbit_type 0 = unknown/unclassified → treated as Box (no flip)
_VEL_SIGN_CORRECTION = {
    0: jnp.array([+1, +1, +1, +1, +1, +1, +1, +1], dtype=jnp.float64),
    1: jnp.array([+1, -1, -1, +1, +1, -1, -1, +1], dtype=jnp.float64),  # X-tube
    2: jnp.array([+1, -1, +1, -1, -1, +1, -1, +1], dtype=jnp.float64),  # Y-tube
    3: jnp.array([+1, +1, -1, -1, -1, -1, +1, +1], dtype=jnp.float64),  # Z-tube
    4: jnp.array([+1, +1, +1, +1, +1, +1, +1, +1], dtype=jnp.float64),  # Box
    5: jnp.array([+1, +1, +1, +1, +1, +1, +1, +1], dtype=jnp.float64),  # Stochastic
}


def classify_orbit_type(positions, velocities):
    """Classify orbit as X-tube (1), Y-tube (2), Z-tube (3), Box (4), or Stochastic (5).

    Uses the same angular-momentum criterion as Fortran integrator_find_orbtype:
      Lx = y*vz - z*vy,  lxc = max(Lx)*min(Lx)
      Ly = z*vx - x*vz,  lyc = max(Ly)*min(Ly)
      Lz = x*vy - y*vx,  lzc = max(Lz)*min(Lz)
      X-tube: lxc > 0, lyc < 0, lzc < 0
      Y-tube: lxc < 0, lyc > 0, lzc < 0
      Z-tube: lxc < 0, lyc < 0, lzc > 0
      Box   : lxc < 0, lyc < 0, lzc < 0
      else  : Stochastic (5)

    Parameters
    ----------
    positions  : (n_steps, 3) numpy float64
    velocities : (n_steps, 3) numpy float64

    Returns
    -------
    orbit_type : int  1-5
    """
    import numpy as _np
    pos = _np.asarray(positions)
    vel = _np.asarray(velocities)
    Lx = pos[:, 1] * vel[:, 2] - pos[:, 2] * vel[:, 1]
    Ly = pos[:, 2] * vel[:, 0] - pos[:, 0] * vel[:, 2]
    Lz = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
    lxc = float(Lx.max()) * float(Lx.min())
    lyc = float(Ly.max()) * float(Ly.min())
    lzc = float(Lz.max()) * float(Lz.min())
    # Fortran convention: > 0 means L never changes sign (tube)
    if lxc > 0 and lyc <= 0 and lzc <= 0:
        return 1  # X-tube
    if lxc <= 0 and lyc > 0 and lzc <= 0:
        return 2  # Y-tube
    if lxc <= 0 and lyc <= 0 and lzc > 0:
        return 3  # Z-tube
    if lxc <= 0 and lyc <= 0 and lzc <= 0:
        return 4  # Box
    return 5  # Stochastic


def _rotation_matrix(theta, phi):
    """3×3 rotation matrix from viewing angles — matches Fortran project_n.

    Fortran orblib_f_new_mirror.f90 uses only theta and phi (no psi) for the
    intrinsic-to-sky projection.  The projection formulas are:
        x'   = -sin(phi)*x   + cos(phi)*y
        y'   = -cos(theta)*cos(phi)*x  -cos(theta)*sin(phi)*y  +sin(theta)*z
        z_los=  sin(theta)*cos(phi)*x  +sin(theta)*sin(phi)*y  +cos(theta)*z

    psi is used separately for rotating the aperture coordinate system (see
    _get_aperture_params in library.py) but does NOT appear in the position/
    velocity projection itself.

    Maps intrinsic (x,y,z) → sky: row 0 = x_sky, row 1 = y_sky, row 2 = z_los.
    """
    ct, st = jnp.cos(theta), jnp.sin(theta)
    cp, sp = jnp.cos(phi),   jnp.sin(phi)

    return jnp.array([
        [    -sp,     cp,   0.0],
        [-ct*cp,  -ct*sp,    st],
        [ st*cp,   st*sp,    ct],
    ], dtype=jnp.float64)


def project_trajectory(positions, velocities, theta, phi, psi, orbit_type=0):
    """Project one orbit trajectory to sky coordinates for all 8 symmetry folds.

    Applies the Fortran velocity-sign correction for tube orbits: for each of
    the 8 symmetry projections, the position is always transformed with the
    symmetry signs, but the LOS velocity sign may differ (Fortran vsgn ≠ psgn
    for some projections of tube orbits). The correction factor is looked up
    in _VEL_SIGN_CORRECTION[orbit_type].

    Parameters
    ----------
    positions  : (n_steps, 3) float64
    velocities : (n_steps, 3) float64
    theta, phi, psi : scalar float64 — viewing angles in radians
    orbit_type : int — 0=unknown/Box, 1=X-tube, 2=Y-tube, 3=Z-tube, 4=Box, 5=Stochastic

    Returns
    -------
    sky_xy  : (8*n_steps, 2) float64 — sky-plane (x', y') coordinates
    los_vel : (8*n_steps,) float64   — line-of-sight velocity (z' component)
    """
    R = _rotation_matrix(theta, phi)  # psi not used for position/velocity projection
    vel_sgn = _VEL_SIGN_CORRECTION.get(orbit_type,
                                        _VEL_SIGN_CORRECTION[0])  # (8,)

    def project_one_fold(signs, v_correction):
        pos_fold = positions * signs[None, :]   # (n_steps, 3)
        vel_fold = velocities * signs[None, :]
        sky_pos = jnp.einsum('ij,nj->ni', R, pos_fold)   # (n_steps, 3)
        sky_vel = jnp.einsum('ij,nj->ni', R, vel_fold)
        return sky_pos[:, :2], sky_vel[:, 2] * v_correction

    all_sky, all_los = jax.vmap(project_one_fold)(_SYMMETRY_SIGNS, vel_sgn)
    # all_sky: (8, n_steps, 2), all_los: (8, n_steps)
    return all_sky.reshape(-1, 2), all_los.reshape(-1)


def make_aperture_finder(bins_flat, min_x_km, min_y_km, x_rng_km, y_rng_km,
                         nx, ny, r1, r2):
    """Return a jitted function that maps sky (t,q) [km] to 0-based aperture indices.

    Implements the Fortran aperture_boxed_find algorithm from orblib_f.f90:
      combined_angle = -rot_PA + pi/2 - psi_proj
      r1 = cos(combined_angle), r2 = sin(combined_angle)
      x_rot = t*r1 - q*r2 - min_x
      y_rot = t*r2 + q*r1 - min_y
      pixel = int(x_rot*nx/x_rng) + int(y_rot*ny/y_rng)*nx
      ap_idx = bins_flat[pixel] - 1   (0-based; -1 if outside)

    Parameters
    ----------
    bins_flat : (nx*ny,) int32 array — 1-based kinematic bin IDs, 0 = outside
    min_x_km, min_y_km : float — lower-left pixel edge in km
    x_rng_km, y_rng_km : float — total extent in km
    nx, ny : int — pixel grid dimensions
    r1, r2 : float — precomputed cos/sin of combined rotation angle
    """
    _bins = jnp.array(bins_flat, dtype=jnp.int32)
    _min_x = jnp.float64(min_x_km)
    _min_y = jnp.float64(min_y_km)
    _x_rng = jnp.float64(x_rng_km)
    _y_rng = jnp.float64(y_rng_km)
    _nx    = int(nx)
    _ny    = int(ny)
    _r1    = jnp.float64(r1)
    _r2    = jnp.float64(r2)

    @jax.jit
    def aperture_find(sky_xy):
        t = sky_xy[:, 0]
        q = sky_xy[:, 1]
        x_rot = t * _r1 - q * _r2 - _min_x
        y_rot = t * _r2 + q * _r1 - _min_y
        in_bounds = (x_rot > 0.0) & (x_rot < _x_rng) & (y_rot > 0.0) & (y_rot < _y_rng)
        ix = (x_rot / _x_rng * _nx).astype(jnp.int32)
        iy = (y_rot / _y_rng * _ny).astype(jnp.int32)
        pixel_idx = jnp.where(in_bounds, ix + iy * _nx, 0)
        bin_id    = _bins[pixel_idx]
        return jnp.where(in_bounds & (bin_id > 0), bin_id - 1, jnp.int32(-1))

    return aperture_find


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

    # Normalize to sum=1 per orbit, matching Fortran qgrid_write normalization
    # (Fortran: quadrant_light(1) /= sum(quadrant_light(1)))
    total = counts_flat.sum()
    counts_flat = jnp.where(total > 0, counts_flat / total, counts_flat)

    qgrid = jnp.zeros((16, nph, nth, nr), dtype=jnp.float64)
    qgrid = qgrid.at[0].set(counts_flat.reshape(nph, nth, nr))
    return qgrid
