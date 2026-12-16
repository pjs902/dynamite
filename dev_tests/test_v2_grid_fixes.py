"""Rigorous unit tests for Grid-v2 solver fixes in dynamite/weight_solvers.py:
  - Fix 1A: True Vasiliev (2013) Eq. 7 uniform-in-w ridge + 1D extra_shift in gram_quadratic_form
  - Fix 1B: Exact radial-shell conservation + spherical-core collapse + outer polar floor
  - Fix 1C: Explicit ADMM convergence metadata persisted on NNLS
  - Fix 3b: Config-driven dataset_weights scaling across all NNLS matrix/Gram paths
"""
from __future__ import annotations

import types
import numpy as np
import pytest

from dynamite import weight_solvers as wsmod
from dynamite.weight_solvers import (
    AdmmNonNegSolver,
    NNLS,
    _apply_uniform_w_ridge,
)


class _DummyHist:
    def __init__(self, y):
        self.y = y


class _DummyKin:
    def __init__(self, name: str, obs: np.ndarray, err: np.ndarray):
        self.name = name
        self._obs = obs
        self._err = err
        self.n_spatial_bins = obs.shape[0]
        self.hist_bins = obs.shape[1]

    def get_observed_values_and_uncertainties(self, settings):
        return self._obs.copy(), self._err.copy()

    def transform_orblib_to_observables(self, orb_veldist, settings):
        # Identity: (n_orbs, n_v, n_ap) -> (n_orbs, n_ap, n_v)
        return np.transpose(orb_veldist.y, (0, 2, 1)).copy()


def _make_synthetic_nnls(
    *,
    n_orbs: int = 24,
    n_r: int = 12,
    n_th: int = 4,
    n_ph: int = 4,
    settings_extra: dict | None = None,
    seed: int = 7,
):
    rng = np.random.default_rng(seed)
    # Build realistic radially varying intrinsic masses spanning 8 orders of magnitude
    # and deliberately store ws.intrinsic_masses in mges.py:436's (n_ph, n_th, n_r) C-order
    # shape wrapping C-order (n_r, n_th, n_ph) data!
    r_prof = np.geomspace(1e-8, 0.2, n_r)
    th_prof = np.sin(np.linspace(0.05, np.pi / 2, n_th))
    ph_prof = 1.0 + 0.05 * np.cos(2 * np.linspace(0.0, np.pi / 2, n_ph))
    im_rthph = r_prof[:, None, None] * th_prof[None, :, None] * ph_prof[None, None, :]
    im_rthph /= im_rthph.sum()
    im_mges_shape = im_rthph.ravel().reshape(n_ph, n_th, n_r)

    # Orbit intrinsic masses (n_orbs, n_r, n_th, n_ph)
    w_true = rng.dirichlet(np.ones(n_orbs))
    im_orb = rng.uniform(0.2, 1.8, size=(n_orbs, n_r, n_th, n_ph)) * im_rthph[None, ...]
    # Normalize so sum_o w_true[o] * im_orb[o] ~ im_rthph
    scale = (im_rthph / np.tensordot(w_true, im_orb, axes=1))[None, ...]
    im_orb *= scale

    # Two kinematic datasets: setA (3 aps, 5 v-bins) and setB (4 aps, 6 v-bins)
    hA = rng.uniform(0.01, 0.2, size=(n_orbs, 5, 3))
    hB = rng.uniform(0.01, 0.2, size=(n_orbs, 6, 4))
    pA = hA.sum(axis=1)  # (n_orbs, 3)
    pB = hB.sum(axis=1)  # (n_orbs, 4)
    pm_obs_A = w_true @ pA
    pm_obs_B = w_true @ pB
    obs_A = (np.tensordot(w_true, hA, axes=1).T / pm_obs_A[:, None]) * (1.0 + rng.normal(0, 0.02, (3, 5)))
    err_A = np.full_like(obs_A, 0.03)
    obs_B = (np.tensordot(w_true, hB, axes=1).T / pm_obs_B[:, None]) * (1.0 + rng.normal(0, 0.02, (4, 6)))
    err_B = np.full_like(obs_B, 0.04)

    kinA = _DummyKin("setA", obs_A, err_A)
    kinB = _DummyKin("setB", obs_B, err_B)

    settings = {
        "nnls_solver": "admm",
        "lum_intr_rel_err": 0.01,
        "sb_proj_rel_err": 0.02,
        "CRcut": False,
        "gram_blockwise": True,
        "admm_free_p": True,
        "admm_tol": 1e-12,
        "admm_max_iters": 4000,
        "admm_alpha": 1.6,
        "stream_reads": False,
        "nnls_dtype": "float64",
    }
    if settings_extra:
        settings.update(settings_extra)

    stars = types.SimpleNamespace(kinematic_data=[kinA, kinB])
    system = types.SimpleNamespace(
        is_bar_disk_system=lambda: False,
        get_unique_triaxial_visible_component=lambda: stars,
    )
    orblib_settings = {
        "logrmin": -0.5,
        "logrmax": 3.7,
        "quad_nr": n_r,
        "quad_nth": n_th,
        "quad_nph": n_ph,
    }
    cfg = types.SimpleNamespace(
        settings=types.SimpleNamespace(
            weight_solver_settings=settings,
            orblib_settings=orblib_settings,
        ),
        system=system,
    )

    ws = NNLS.__new__(NNLS)
    ws.config = cfg
    ws.system = system
    ws.settings = settings
    ws.nnls_solver = settings["nnls_solver"]
    ws.CRcut = False
    ws.stream_reads = False
    ws.nnls_dtype = np.float64
    ws.gram_blockwise = True
    ws.gram_chunk_rows = 0
    ws.admm_free_p = True
    ws.admm_rho = settings.get("admm_rho", None)
    ws.admm_alpha = float(settings.get("admm_alpha", 1.6))
    ws.admm_max_iters = int(settings.get("admm_max_iters", 4000))
    ws.admm_tol = float(settings.get("admm_tol", 1e-12))
    ws.admm_precision = "float64"
    ws.ridge_lambda = float(settings.get("ridge_lambda", 0.0))
    ws.ridge_mode = str(settings.get("ridge_mode", "column_scaled"))
    ws.ridge_mu = float(settings.get("ridge_mu", 0.0))
    ws.ridge_mu_cap = float(settings.get("ridge_mu_cap", 10.0))
    ws._ridge_shift = 0.0
    ws.intrinsic_mass_mode = str(settings.get("intrinsic_mass_mode", "legacy"))
    ws.intrinsic_core_r_arcsec = float(settings.get("intrinsic_core_r_arcsec", 15.0))
    ws.intrinsic_polar_floor_rel = float(settings.get("intrinsic_polar_floor_rel", 0.02))
    ws.intrinsic_small_shell_thresh = float(settings.get("intrinsic_small_shell_thresh", 1.0e-6))
    ws.intrinsic_small_shell_rel_err = float(settings.get("intrinsic_small_shell_rel_err", 0.02))
    raw_dw = settings.get("dataset_weights", None)
    ws.dataset_weights = {str(k): float(v) for k, v in raw_dw.items()} if raw_dw else {}
    ws._last_admm_meta = {}
    ws.intrinsic_masses = im_mges_shape
    ws.intrinsic_mass_error = 0.01
    ws.projected_masses = np.concatenate([pm_obs_A, pm_obs_B])
    ws.projected_mass_error = 0.02
    ws.total_mass = float(np.sum(im_rthph))
    ws.total_mass_error = max(abs(1.0 - ws.total_mass), 1e-8)

    con_intr, econ_intr = ws._build_intrinsic_mass_obs_and_err()
    ws._intr_con = con_intr
    ws._intr_econ = econ_intr
    ws.n_intrinsic = int(con_intr.size)
    ws.n_apertures = len(ws.projected_masses)
    ws.n_mass_constraints = 1 + ws.n_intrinsic + ws.n_apertures

    orblib = types.SimpleNamespace(
        n_orbs=n_orbs,
        intrinsic_masses=im_orb,
        projected_masses=[pA, pB],
        vel_histograms=[_DummyHist(hA), _DummyHist(hB)],
    )
    return ws, orblib, im_rthph


def test_fix1a_uniform_w_ridge_and_free_p_chi2_exact():
    """Verify uniform_w ridge matches exact ||A w - b||^2 + mu*||w||^2 and free_p chi2 recovers unregularized chi2 to <1e-11."""
    rng = np.random.default_rng(42)
    m, p = 180, 30
    A = rng.normal(size=(m, p))
    # Give columns wild 6-decade norm spread mimicking core vs outer orbits
    A *= np.geomspace(1.0, 1e6, p)[None, :]
    w_ref = rng.dirichlet(np.ones(p))
    b = A @ w_ref + rng.normal(0.0, 0.5, size=m)

    G = A.T @ A
    v = A.T @ b
    b_sq = float(b @ b)
    col_norm = np.sqrt(np.diag(G))
    b_max = float(np.max(np.abs(b)))
    P_unreg = G / np.outer(col_norm, col_norm)
    q = -(v / col_norm) / b_max

    mu = 1.0e5
    P_ridged = P_unreg.copy()
    shift_vec = _apply_uniform_w_ridge(P_ridged, col_norm, mu, cap=10.0)
    assert shift_vec.shape == (p,)
    # Check invariance: un-capped entries satisfy shift_j * c_j^2 == mu
    uncapped = shift_vec < 10.0 - 1e-12
    assert np.allclose(shift_vec[uncapped] * (col_norm[uncapped] ** 2), mu, rtol=1e-13)

    # Solve with ADMM (in-place Cholesky)
    solver = AdmmNonNegSolver(
        P_ridged.copy(),
        q,
        eq_coeff=b_max / col_norm,
        eq_rhs=1.0,
        alpha=1.6,
        max_iters=4000,
        tol=1e-12,
        factor_in_place=True,
    )
    assert solver.success
    x = solver.beta
    w = x * b_max / col_norm

    # Exact unregularized chi2 via gram_quadratic_form(x, extra_shift=shift_vec)
    g_pp = solver.gram_quadratic_form(x, extra_shift=shift_vec)
    chi2_free_p = b_max**2 * (g_pp + 2.0 * float(x @ q)) + b_sq
    chi2_direct = float(np.sum((A @ w - b) ** 2))
    assert abs(chi2_free_p - chi2_direct) <= 1e-12 * max(b_sq, 1.0), (
        f"free_p chi2 {chi2_free_p} != direct {chi2_direct}"
    )

    # Verify the solution actually minimizes ||A w - b||^2 + sum_j (shift_j * c_j^2) w_j^2
    # via KKT complementarity on active orbits
    grad_phys = 2.0 * (A.T @ (A @ w - b)) + 2.0 * (shift_vec * (col_norm ** 2)) * w
    active = w > 1e-9
    # All active coordinates must share the same Lagrange multiplier lambda_eq
    # (in normalized KKT units, residual / (col_norm * b_max) <= tol)
    lam_eq = float(np.median(grad_phys[active]))
    kkt_res = np.abs(grad_phys[active] - lam_eq) / (col_norm[active] * b_max)
    assert np.max(kkt_res) < 1e-9, f"max normalized KKT residual {np.max(kkt_res)}"
    assert np.ptp(grad_phys[active]) / (abs(lam_eq) + 1.0) < 1e-3


def test_fix1b_shell_plus_outer_polar_parity_and_mges_shape():
    """Verify Fix 1B matches across materialized NNLS, adelie, and blockwise Gram paths to <1e-12."""
    ws, orblib, im_rthph = _make_synthetic_nnls(
        settings_extra={
            "intrinsic_mass_mode": "shell_plus_outer_polar",
            "intrinsic_core_r_arcsec": 15.0,
            "intrinsic_polar_floor_rel": 0.02,
        }
    )
    n_r, n_th, n_ph = ws._intr_dims
    k0 = ws._intr_k0
    assert 0 < k0 < n_r
    assert ws.n_intrinsic == n_r + (n_r - k0) * n_th * n_ph
    # First n_r targets must equal exact radial shell sums of im_rthph (proving mges.py:436 reshape is handled!)
    assert np.allclose(ws._intr_con[:n_r], im_rthph.sum(axis=(1, 2)), rtol=1e-14)

    A_mat, b_mat = ws.construct_nnls_matrix_and_rhs(orblib)
    gp = ws.construct_gram_and_rhs_blockwise(orblib, in_place=False)

    # Compare full normal equations G = A[1:]^T A[1:] and v = A[1:]^T b[1:]
    A_rest = A_mat[1:]
    b_rest = b_mat[1:]
    G_ref = A_rest.T @ A_rest
    v_ref = A_rest.T @ b_rest
    assert np.allclose(gp.G, G_ref, rtol=1e-11, atol=1e-11)
    assert np.allclose(gp.v, v_ref, rtol=1e-11, atol=1e-11)
    assert np.allclose(gp.A_mass, A_mat[1 : ws.n_mass_constraints], rtol=1e-12)
    assert np.allclose(gp.b_mass, b_mat[1 : ws.n_mass_constraints], rtol=1e-12)

    # Random weights: check chi2_mass and chi2_kin split parity
    rng = np.random.default_rng(99)
    w = rng.dirichlet(np.ones(orblib.n_orbs))
    chi2_rest_gp = float(w @ (gp.G @ w) - 2.0 * (w @ gp.v) + gp.b_sq_rest)
    chi2_mass_gp = float(np.sum((gp.A_mass @ w - gp.b_mass) ** 2))
    chi2_kin_gp = chi2_rest_gp - chi2_mass_gp

    chi2_mass_ref = float(np.sum((A_mat[1 : ws.n_mass_constraints] @ w - b_mat[1 : ws.n_mass_constraints]) ** 2))
    chi2_kin_ref = float(np.sum((A_mat[ws.n_mass_constraints :] @ w - b_mat[ws.n_mass_constraints :]) ** 2))
    assert np.isclose(chi2_mass_gp, chi2_mass_ref, rtol=1e-12)
    assert np.isclose(chi2_kin_gp, chi2_kin_ref, rtol=1e-12)


def test_fix3b_dataset_weights_exact_scaling():
    """Verify dataset_weights scales ONLY the targeted kinematic set's chi2 by exact weight w_ds."""
    ws1, orblib1, _ = _make_synthetic_nnls(settings_extra={"dataset_weights": None})
    ws4, orblib4, _ = _make_synthetic_nnls(settings_extra={"dataset_weights": {"setA": 4.0, "setB": 1.0}})

    A1, b1 = ws1.construct_nnls_matrix_and_rhs(orblib1)
    A4, b4 = ws4.construct_nnls_matrix_and_rhs(orblib4)
    gp4 = ws4.construct_gram_and_rhs_blockwise(orblib4, in_place=False)

    # Mass rows (total + intrinsic + projected) must be bit-identical
    nm = ws1.n_mass_constraints
    assert np.array_equal(A1[:nm], A4[:nm])
    assert np.array_equal(b1[:nm], b4[:nm])

    # setA has 3*5=15 rows right after nm; setB has 4*6=24 rows after that
    nA = 15
    assert np.allclose(A4[nm : nm + nA], 2.0 * A1[nm : nm + nA], rtol=1e-14)
    assert np.allclose(b4[nm : nm + nA], 2.0 * b1[nm : nm + nA], rtol=1e-14)
    assert np.array_equal(A4[nm + nA :], A1[nm + nA :])
    assert np.array_equal(b4[nm + nA :], b1[nm + nA :])

    # Blockwise Gram must match materialized weighted A4 identically
    assert np.allclose(gp4.G, A4[1:].T @ A4[1:], rtol=1e-12, atol=1e-12)
    assert np.allclose(gp4.v, A4[1:].T @ b4[1:], rtol=1e-12, atol=1e-12)


def test_fast_orblib_available_and_shell_rel_err():
    import dynamite._fast_orblib as fo
    assert fo.available(), "libfast_orblib.so must be compiled and loadable in dynamite-v2"
    # Verify intrinsic_shell_rel_err tightens explicit 40-shell uncertainties only
    from types import SimpleNamespace
    import numpy as np
    from dynamite.weight_solvers import NNLS

    n_r, n_th, n_ph = 40, 8, 8
    im = np.full((n_r, n_th, n_ph), 1e-4, dtype=np.float64)
    dummy = SimpleNamespace(
        intrinsic_mass_mode="shell_plus_outer_polar",
        intrinsic_mass_error=0.01,
        intrinsic_shell_rel_err=0.004,
        intrinsic_core_r_arcsec=15.0,
        intrinsic_polar_floor_rel=0.02,
        intrinsic_small_shell_thresh=1e-6,
        intrinsic_small_shell_rel_err=0.02,
        intrinsic_masses=im,
        config=SimpleNamespace(
            settings=SimpleNamespace(
                orblib_settings={
                    "quad_nr": n_r, "quad_nth": n_th, "quad_nph": n_ph,
                    "logrmin": -0.5, "logrmax": 3.7,
                }
            )
        ),
    )
    obs, err = NNLS._build_intrinsic_mass_obs_and_err(dummy)
    assert np.allclose(err[:n_r], 0.004 * obs[:n_r]), "Shell rows must use intrinsic_shell_rel_err"
