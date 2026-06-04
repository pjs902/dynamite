# dev_tests/test_jax_orblib/test_accumulator.py
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

from dynamite.jax_orblib.accumulator import (
    project_trajectory, find_apertures_box,
    accumulate_losvd, accumulate_qgrid
)


# ---- Task 9: projection ----

def test_project_gives_correct_output_shape():
    n_steps = 100
    positions  = jnp.ones((n_steps, 3), dtype=jnp.float64)
    velocities = jnp.zeros((n_steps, 3), dtype=jnp.float64)
    theta = jnp.float64(np.radians(60.0))
    phi   = jnp.float64(np.radians(45.0))
    psi   = jnp.float64(np.radians(0.0))

    sky_xy, los_vel = project_trajectory(positions, velocities, theta, phi, psi)
    assert sky_xy.shape  == (8 * n_steps, 2), f"got {sky_xy.shape}"
    assert los_vel.shape == (8 * n_steps,),   f"got {los_vel.shape}"

def test_project_8fold_symmetry_distinct():
    """8 symmetry folds of a non-symmetric point produce 8 distinct sky positions."""
    positions  = jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float64)
    velocities = jnp.zeros((1, 3), dtype=jnp.float64)
    theta = jnp.float64(np.radians(60.0))
    phi   = jnp.float64(np.radians(45.0))
    psi   = jnp.float64(np.radians(10.0))

    sky_xy, _ = project_trajectory(positions, velocities, theta, phi, psi)
    assert sky_xy.shape == (8, 2)
    # All 8 sky positions should be distinct (no degeneracy for a generic point)
    diffs = jnp.sum((sky_xy[:, None, :] - sky_xy[None, :, :])**2, axis=-1)
    off_diag = diffs[~jnp.eye(8, dtype=bool)]
    assert jnp.all(off_diag > 1e-6), "Some symmetry folds are degenerate"


# ---- Task 10: aperture finding ----

def test_box_aperture_inside_outside():
    """Points inside apertures get correct index, outside get -1."""
    centres     = jnp.array([[0.0, 0.0], [5.0, 0.0]], dtype=jnp.float64)
    half_widths = jnp.array([[1.0, 1.0], [1.0, 1.0]], dtype=jnp.float64)
    pa          = jnp.zeros(2, dtype=jnp.float64)

    points = jnp.array([
        [0.5, 0.5],    # inside aperture 0
        [5.2, 0.3],    # inside aperture 1
        [3.0, 3.0],    # outside all
    ], dtype=jnp.float64)

    indices = find_apertures_box(points, centres, half_widths, pa)
    assert int(indices[0]) == 0,  f"expected 0, got {int(indices[0])}"
    assert int(indices[1]) == 1,  f"expected 1, got {int(indices[1])}"
    assert int(indices[2]) == -1, f"expected -1, got {int(indices[2])}"


# ---- Task 11: LOSVD accumulation ----

def test_losvd_shape():
    n_ap, n_vbins = 3, 20
    ap_indices = jnp.array([0, 0, 1, 2, -1], dtype=jnp.int32)
    los_vels   = jnp.array([0.0, 1.0, -1.0, 0.5, 999.0], dtype=jnp.float64)
    v_edges    = jnp.linspace(-5.0, 5.0, n_vbins + 1, dtype=jnp.float64)

    losvd = accumulate_losvd(ap_indices, los_vels, v_edges, n_ap)
    assert losvd.shape == (n_ap, n_vbins), f"got {losvd.shape}"

def test_losvd_counts():
    """Two points in aperture 0 → 2 total counts; aperture 1 empty."""
    n_ap, n_vbins = 2, 10
    ap_indices = jnp.array([0, 0], dtype=jnp.int32)
    los_vels   = jnp.array([-0.5, 0.5], dtype=jnp.float64)
    v_edges    = jnp.linspace(-1.0, 1.0, n_vbins + 1, dtype=jnp.float64)

    losvd = accumulate_losvd(ap_indices, los_vels, v_edges, n_ap)
    assert float(losvd.sum()) == 2.0, f"total count should be 2, got {float(losvd.sum())}"
    assert float(losvd[1].sum()) == 0.0, "aperture 1 should be empty"

def test_losvd_outside_ignored():
    """Points with ap_index == -1 should not be counted."""
    n_ap, n_vbins = 2, 10
    ap_indices = jnp.array([-1, -1, 0], dtype=jnp.int32)
    los_vels   = jnp.array([0.0, 0.0, 0.5], dtype=jnp.float64)
    v_edges    = jnp.linspace(-1.0, 1.0, n_vbins + 1, dtype=jnp.float64)

    losvd = accumulate_losvd(ap_indices, los_vels, v_edges, n_ap)
    assert float(losvd.sum()) == 1.0, "only one valid point"


# ---- Task 12: qgrid ----

def test_qgrid_shape():
    n_steps, nr, nth, nph = 100, 10, 6, 6
    positions  = jnp.ones((n_steps, 3), dtype=jnp.float64)
    velocities = jnp.zeros((n_steps, 3), dtype=jnp.float64)
    r_edges  = jnp.array(np.geomspace(0.1, 1e4, nr + 1), dtype=jnp.float64)
    th_edges = jnp.linspace(0.0, jnp.pi / 2.0, nth + 1, dtype=jnp.float64)
    ph_edges = jnp.linspace(0.0, jnp.pi / 2.0, nph + 1, dtype=jnp.float64)

    qgrid = accumulate_qgrid(positions, velocities, r_edges, th_edges, ph_edges)
    assert qgrid.shape == (16, nph, nth, nr), f"got {qgrid.shape}"

def test_qgrid_channel0_is_density():
    """Channel 0 (density) sum should equal n_steps."""
    n_steps, nr, nth, nph = 50, 8, 4, 4
    positions  = jnp.array(np.random.RandomState(0).randn(n_steps, 3) * 100 + 50,
                           dtype=jnp.float64)
    velocities = jnp.zeros((n_steps, 3), dtype=jnp.float64)
    r_edges  = jnp.array(np.geomspace(0.1, 1e5, nr + 1), dtype=jnp.float64)
    th_edges = jnp.linspace(0.0, jnp.pi / 2.0, nth + 1, dtype=jnp.float64)
    ph_edges = jnp.linspace(0.0, jnp.pi / 2.0, nph + 1, dtype=jnp.float64)

    qgrid = accumulate_qgrid(positions, velocities, r_edges, th_edges, ph_edges)
    # All n_steps points should fall within the grid (positions are in positive octant by abs)
    assert float(qgrid[0].sum()) == float(n_steps), \
        f"channel 0 sum={float(qgrid[0].sum())} should equal n_steps={n_steps}"
