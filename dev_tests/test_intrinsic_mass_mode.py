"""Optional fix1b intrinsic_mass_mode ('shell_plus_outer_polar') vs legacy and ab_gram_study M_CTRL."""

from types import MethodType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from scipy.linalg import blas

from dynamite import config_reader
from dynamite import weight_solvers as ws


def _ab_add_mass_rows_to_gram(
    G: np.ndarray,
    v: np.ndarray,
    cache: dict[str, Any],
    shell_rel: float,
    polar_floor: float,
    lum_rel: float,
    sb_rel: float,
) -> float:
    """Verbatim reference of ab_gram_study._add_mass_rows_to_gram (audit_reg M_CTRL)."""
    dsyrk = blas.get_blas_funcs("syrk", dtype=np.float64)
    b_sh = cache["b_sh_raw"]
    e_sh = np.where(b_sh < 1.0e-6, 0.02 * b_sh, shell_rel * b_sh)
    e_sh = np.where(e_sh > 0, e_sh, 1.0)
    A_s = cache["A_sh_raw"] / e_sh[:, None]
    b_s = b_sh / e_sh
    dsyrk(1.0, A_s, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A_s.T @ b_s

    b_pol = cache["b_pol_raw"]
    k0 = cache["k0"]
    n_ang = cache["n_ang"]
    floor_vec = np.repeat(polar_floor * b_sh[k0:] / n_ang, n_ang)
    e_pol = np.hypot(lum_rel * b_pol, floor_vec)
    e_pol = np.where(e_pol > 0, e_pol, 1.0)
    A_p = cache["A_pol_raw"] / e_pol[:, None]
    b_p = b_pol / e_pol
    dsyrk(1.0, A_p, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A_p.T @ b_p

    b_sb = cache["b_sb_raw"]
    e_sb = np.where(b_sb > 0, sb_rel * b_sb, 1.0)
    A_b = cache["A_sb_raw"] / e_sb[:, None]
    b_b = b_sb / e_sb
    dsyrk(1.0, A_b, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
    v += A_b.T @ b_b

    return float(max(np.max(np.abs(b_s)), np.max(np.abs(b_p)), np.max(np.abs(b_b))))


def _make_fake_solver(
    settings: dict[str, Any],
    *,
    n_r: int = 40,
    n_th: int = 4,
    n_ph: int = 4,
    n_orbs: int = 12,
    n_ap: int = 6,
    seed: int = 0,
) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    im_obs = rng.uniform(1e-5, 2e-3, size=(n_r, n_th, n_ph))
    im_obs[0] = 1e-8  # exercises small_shell_thresh (< 1e-6)
    im_obs /= im_obs.sum()
    prj_obs = rng.uniform(0.01, 0.2, size=n_ap)
    orb_int = rng.uniform(0.0, 2e-3, size=(n_orbs, n_r, n_th, n_ph))
    orb_prj = rng.uniform(0.0, 0.2, size=(n_orbs, n_ap))
    obs_kin = rng.uniform(0.1, 1.0, size=(n_ap, 2))
    err_kin = rng.uniform(0.05, 0.2, size=(n_ap, 2))
    # 1D Histogram.y has shape (n_orbs, n_vbins, n_ap); transform returns (n_orbs, n_ap, n_obs)
    orb_hist_y = rng.uniform(0.0, 1.0, size=(n_orbs, 4, n_ap))

    kins = SimpleNamespace(
        name="los",
        n_spatial_bins=n_ap,
        get_observed_values_and_uncertainties=lambda _s: (obs_kin, err_kin),
        transform_orblib_to_observables=lambda vh, _s: np.moveaxis(vh.y[:, 1:3, :], 1, 2).copy(),
    )
    stars = SimpleNamespace(kinematic_data=[kins])
    system = SimpleNamespace(
        get_unique_triaxial_visible_component=lambda: stars,
        is_bar_disk_system=lambda: False,
    )
    im_cfg = ws._intrinsic_mass_settings(settings)
    fake = SimpleNamespace(
        settings=settings,
        system=system,
        config=SimpleNamespace(
            settings=SimpleNamespace(
                orblib_settings={
                    "quad_nr": n_r,
                    "quad_nth": n_th,
                    "quad_nph": n_ph,
                    "logrmin": -0.5,
                    "logrmax": 3.7,
                }
            )
        ),
        logger=ws.logging.getLogger("test_intr"),
        direc_with_ml="dummy/",
        nnls_dtype=np.float64,
        adelie_mu=1.0e5,
        stream_reads=False,
        gram_chunk_rows=8192,
        gram_aperture_group=0,
        gram_active_cols=True,
        gram_syrk_dtype="float64",
        intrinsic_masses=im_obs,
        intrinsic_mass_error=float(settings.get("lum_intr_rel_err", 0.01)),
        projected_masses=prj_obs,
        projected_mass_error=float(settings.get("sb_proj_rel_err", 0.02)),
        total_mass=float(im_obs.sum()),
        total_mass_error=1e-8,
        intrinsic_mass_mode=im_cfg["mode"],
        intrinsic_core_r_arcsec=im_cfg["core_r"],
        intrinsic_polar_floor_rel=im_cfg["polar_floor_rel"],
        intrinsic_small_shell_thresh=im_cfg["small_shell_thresh"],
        intrinsic_small_shell_rel_err=im_cfg["small_shell_rel_err"],
        intrinsic_shell_rel_err=im_cfg["shell_rel_err"],
        _intr_dims=None,
        _intr_k0=0,
        CRcut=False,
        pm_moments={},
        _rot_mass={},
    )
    for name in (
        "_intrinsic_shell_edges_arcsec",
        "_build_intrinsic_mass_obs_and_err",
        "_build_intrinsic_mass_orb_block",
        "construct_nnls_matrix_and_rhs",
        "construct_adelie_matrix_and_rhs",
        "construct_gram_and_rhs_blockwise",
        "_prepare_kinematic_block",
        "_econ_divide_block",
        "apply_CR_cut",
    ):
        setattr(fake, name, MethodType(getattr(ws.NNLS, name), fake))
    con_intr, _ = fake._build_intrinsic_mass_obs_and_err()
    fake.n_intrinsic = int(con_intr.size)
    fake.n_apertures = n_ap
    fake.n_mass_constraints = 1 + fake.n_intrinsic + n_ap
    orblib = SimpleNamespace(
        n_orbs=n_orbs,
        intrinsic_masses=orb_int,
        projected_masses=[orb_prj],
        vel_histograms=[SimpleNamespace(y=orb_hist_y)],
    )
    return fake, orblib


def test_config_keys_accept_fix1b_and_reject_unported() -> None:
    config_reader._check_weight_solver_keys(
        {
            "type": "NNLS",
            "intrinsic_mass_mode": "shell_plus_outer_polar",
            "intrinsic_core_r_arcsec": 15.0,
            "intrinsic_shell_rel_err": 0.004,
            "intrinsic_polar_floor_rel": 0.02,
            "intrinsic_small_shell_thresh": 1e-6,
            "intrinsic_small_shell_rel_err": 0.02,
        }
    )
    for bad in ("dataset_weights", "ridge_mu", "ridge_mu_cap"):
        with pytest.raises(ValueError, match=bad):
            config_reader._check_weight_solver_keys({"type": "NNLS", bad: 1.0})


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        ({"intrinsic_mass_mode": "TODO_audit_reg"}, "Unknown intrinsic_mass_mode"),
        ({"intrinsic_mass_mode": "shell_plus_outer_polar", "intrinsic_shell_rel_err": 0.0}, "must be > 0"),
        ({"intrinsic_mass_mode": "shell_plus_outer_polar", "intrinsic_core_r_arcsec": -1.0}, "bounds violated"),
        ({"intrinsic_mass_mode": "shell_plus_outer_polar", "intrinsic_polar_floor_rel": -0.1}, "bounds violated"),
    ],
)
def test_intrinsic_mass_settings_reject(settings: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ws._intrinsic_mass_settings(settings)


def test_default_legacy_mode_byte_identical() -> None:
    fake_absent, lib = _make_fake_solver({"lum_intr_rel_err": 0.01, "sb_proj_rel_err": 0.02})
    fake_explicit, _ = _make_fake_solver(
        {"lum_intr_rel_err": 0.01, "sb_proj_rel_err": 0.02, "intrinsic_mass_mode": "legacy"}
    )
    A0, b0 = fake_absent.construct_nnls_matrix_and_rhs(lib)
    A1, b1 = fake_explicit.construct_nnls_matrix_and_rhs(lib)
    assert np.array_equal(A0, A1)
    assert np.array_equal(b0, b1)
    # Exact legacy formula check on intrinsic rows
    im = fake_absent.intrinsic_masses
    obs_exp = np.ravel(im)
    err_exp = np.abs(obs_exp * 0.01)
    err_exp[err_exp <= 0.0] = 1e-16
    assert np.array_equal(b0[1 : 1 + obs_exp.size], obs_exp / err_exp)
    gp0 = fake_absent.construct_gram_and_rhs_blockwise(lib)
    gp1 = fake_explicit.construct_gram_and_rhs_blockwise(lib)
    assert np.array_equal(gp0.G, gp1.G)
    assert np.array_equal(gp0.v, gp1.v)


def test_shell_plus_outer_polar_matches_ab_gram_study_m_ctrl() -> None:
    """Rows and Gram equal ab_gram_study._add_mass_rows_to_gram at audit_reg M_CTRL."""
    m_ctrl = {
        "intrinsic_mass_mode": "shell_plus_outer_polar",
        "intrinsic_core_r_arcsec": 15.0,
        "intrinsic_shell_rel_err": 0.004,
        "intrinsic_polar_floor_rel": 0.020,
        "lum_intr_rel_err": 0.010,
        "sb_proj_rel_err": 0.020,
    }
    fake, lib = _make_fake_solver(m_ctrl, n_r=40, n_th=4, n_ph=4, n_orbs=12, n_ap=6, seed=7)
    n_r, n_th, n_ph = cast("tuple[int, int, int]", fake._intr_dims)
    k0 = int(fake._intr_k0)
    # Exact mges.py:1057-1062 boundaries at logrmin=-0.5, logrmax=3.7, n_r=40 -> k0=17
    edges = fake._intrinsic_shell_edges_arcsec(n_r)
    assert edges[k0] <= 15.0 < edges[k0 + 1]
    assert k0 == 17

    obs, err = fake._build_intrinsic_mass_obs_and_err()
    # Shell 0 (< 1e-6) uses 0.02; shells 1..39 use intrinsic_shell_rel_err = 0.004
    assert np.isclose(err[0], 0.02 * obs[0])
    assert np.allclose(err[1:n_r], 0.004 * obs[1:n_r])

    # Build materialized A, b and blockwise Gram (mass + kin)
    A, b = fake.construct_nnls_matrix_and_rhs(lib)
    gp = fake.construct_gram_and_rhs_blockwise(lib)
    assert np.allclose(gp.G, A[1:].T @ A[1:], rtol=1e-13, atol=1e-13)
    assert np.allclose(gp.v, A[1:].T @ b[1:], rtol=1e-13, atol=1e-13)

    # Compare mass-block Gram directly against ab_gram_study._add_mass_rows_to_gram
    n_orbs = lib.n_orbs
    dens_4d = lib.intrinsic_masses
    mge_3d = fake.intrinsic_masses
    cache = {
        "k0": k0,
        "n_ang": n_th * n_ph,
        "A_sh_raw": dens_4d.sum(axis=(2, 3)).T.copy(),
        "b_sh_raw": mge_3d.sum(axis=(1, 2)).copy(),
        "A_pol_raw": dens_4d[:, k0:, :, :].reshape(n_orbs, -1).T.copy(),
        "b_pol_raw": mge_3d[k0:, :, :].ravel().copy(),
        "A_sb_raw": lib.projected_masses[0].T.copy(),
        "b_sb_raw": fake.projected_masses.copy(),
    }
    G_ab = np.zeros((n_orbs, n_orbs), dtype=np.float64, order="F")
    v_ab = np.zeros(n_orbs, dtype=np.float64)
    _ab_add_mass_rows_to_gram(G_ab, v_ab, cache, shell_rel=0.004, polar_floor=0.020, lum_rel=0.010, sb_rel=0.020)
    # Mirror upper triangle of dsyrk output
    il = np.tril_indices(n_orbs, k=-1)
    G_ab[il] = G_ab.T[il]

    G_ws_mass = gp.A_mass.T @ gp.A_mass
    v_ws_mass = gp.A_mass.T @ gp.b_mass
    assert np.allclose(G_ws_mass, G_ab, rtol=1e-13, atol=1e-13)
    assert np.allclose(v_ws_mass, v_ab, rtol=1e-13, atol=1e-13)
    assert np.allclose(gp.A_mass, A[1 : fake.n_mass_constraints], rtol=1e-14, atol=1e-14)
    assert np.allclose(gp.b_mass, b[1 : fake.n_mass_constraints], rtol=1e-14, atol=1e-14)

    # Adelie constructor builds the identical mass rows
    ap = fake.construct_adelie_matrix_and_rhs(lib)
    A_ad = ap.X[1 : fake.n_mass_constraints] * ap.col_norm[None, :]
    b_ad = ap.y[1 : fake.n_mass_constraints]
    assert np.allclose(A_ad, gp.A_mass, rtol=1e-13, atol=1e-13)
    assert np.allclose(b_ad, gp.b_mass, rtol=1e-13, atol=1e-13)
