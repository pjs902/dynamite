"""Exact-KKT parity and regression tests for ``_qp_gram``, ``_mf_nnls``, and ADMM polish."""

from __future__ import annotations

import ctypes
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dynamite import _mf_nnls, _qp_gram, config_reader
from dynamite.weight_solvers import AdmmNonNegSolver, _AdmmPolish


def _solve_dense_reference(
    A: np.ndarray,
    b: np.ndarray,
    d_raw: np.ndarray,
    total_mass: float,
) -> tuple[np.ndarray, float]:
    """Solve exact reference via AdmmNonNegSolver with tight KKT polish."""
    col_norm = np.linalg.norm(A, axis=0)
    col_norm[col_norm == 0] = 1.0
    b_max = max(float(np.max(np.abs(b))), 1.0)
    An = A / col_norm
    P = An.T @ An
    q = -(An.T @ (b / b_max))
    d_x = d_raw / (col_norm**2)
    P_reg = P.copy()
    P_reg.flat[:: P.shape[0] + 1] += d_x
    solver = AdmmNonNegSolver(
        P_reg,
        q,
        eq_coeff=b_max / col_norm,
        eq_rhs=total_mass,
        tol=1e-10,
        max_iters=4000,
        polish_tol=1e-12,
        chi2_scale=b_max**2,
        ridge_shift=d_x,
    )
    w = solver.beta * b_max / col_norm
    chi2 = float(np.sum((A @ w - b) ** 2))
    return w, chi2


def test_config_reader_accepts_wseqp_keys() -> None:
    """All new ``mf_wseqp_*`` and ``wseqp_*`` keys pass validation; typos still raise."""
    settings: dict[str, object] = {
        "nnls_solver": "mf_wseqp",
        "mf_wseqp_tol": 1e-10,
        "mf_wseqp_precision": "mixed",
        "mf_wseqp_max_rounds": 40,
        "mf_wseqp_max_add": -1,
        "wseqp_tol": 1e-10,
        "wseqp_max_rounds": 40,
        "wseqp_max_add": -1,
    }
    config_reader._check_weight_solver_keys(settings)
    with pytest.raises(ValueError, match="unknown key"):
        config_reader._check_weight_solver_keys({"mf_wseqp_typo_key": 1})
    from dynamite import weight_solvers as ws

    kl_cfg = {"ridge_mode": "pearson_kl_mrad", "ridge_kl_lambda": 10.0}
    assert ws._ridge_kl_settings(kl_cfg, 0.0, "mf_wseqp") == {"lambda": 10.0, "floor": 1e-5}
    assert ws._ridge_kl_settings(kl_cfg, 0.0, "wseqp") == {"lambda": 10.0, "floor": 1e-5}


@pytest.mark.skipif(not _qp_gram.available(), reason="libqp_gram.so not built")
@pytest.mark.parametrize("reg_kind", ["kl_like", "ridge"])
def test_gram_wseqp_exact_parity_vs_admm(reg_kind: str) -> None:
    """``solve_gram_wseqp`` matches certified ADMM to <= 1e-10 with zero support diff."""
    rng = np.random.default_rng(123 if reg_kind == "kl_like" else 456)
    m, p = 180, 240
    A = rng.normal(size=(m, p)) * np.geomspace(1e-1, 1e2, p)[None, :]
    w_true = np.zeros(p)
    idx = rng.choice(p, size=45, replace=False)
    w_true[idx] = rng.uniform(0.1, 1.0, size=45)
    w_true /= w_true.sum()
    b = A @ w_true + rng.normal(0.0, 0.2, size=m)

    col_norm = np.linalg.norm(A, axis=0)
    b_max = float(np.max(np.abs(b)))
    An = A / col_norm
    P = An.T @ An
    q = -(An.T @ (b / b_max))
    if reg_kind == "kl_like":
        p_prior = rng.uniform(1e-4, 1e-1, size=p)
        p_prior /= p_prior.sum()
        d_raw = 10.0 / p_prior
        d_reg: np.ndarray | float = d_raw / (col_norm**2)
    else:
        d_reg = 0.03
        d_raw = 0.03 * (col_norm**2)

    w_ref, chi2_ref = _solve_dense_reference(A, b, d_raw, 1.0)
    prob = _qp_gram.WseqpProblem(
        P=P,
        q=q,
        d_reg=d_reg,
        eq_coeff=b_max / col_norm,
        eq_rhs=1.0,
        chi2_scale=b_max**2,
    )
    res = _qp_gram.solve_gram_wseqp(prob, _qp_gram.WseqpConfig(tol=1e-12))
    w_wq = res.x * b_max / col_norm
    chi2_wq = float(np.sum((A @ w_wq - b) ** 2))

    assert res.certified
    assert res.gap <= 1e-12
    assert float(np.max(np.abs(w_wq - w_ref))) < 1e-10
    assert int(np.sum((w_wq > 0.0) != (w_ref > 0.0))) == 0
    assert abs(chi2_wq - chi2_ref) < 1e-6


def _write_synth_pm_file(
    path: Path,
    rng: np.random.Generator,
    n_u: int,
    geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
) -> np.ndarray:
    nv0, nv1, c0, c1, ap_base, n_pm = geom
    raw = np.zeros((n_pm, n_u), dtype=np.float64)
    with path.open("wb") as fh:
        for o in range(n_u):
            for a in range(nv0.size):
                if rng.random() < 0.5:
                    r0 = int(rng.integers(0, nv0[a] - 2))
                    r1 = int(rng.integers(r0 + 1, nv0[a]))
                    k0 = int(rng.integers(0, nv1[a] - 2))
                    k1 = int(rng.integers(k0 + 1, nv1[a]))
                    hdr = (16, r0 - int(c0[a]), k0 - int(c1[a]), r1 - int(c0[a]), k1 - int(c1[a]), 16)
                    fh.write(struct.pack("<6i", *hdr))
                    l0, l1 = r1 - r0 + 1, k1 - k0 + 1
                    arr = rng.uniform(0.01, 1.0, size=(l1, l0)).astype(np.float32).astype(np.float64)
                    nb = l0 * l1 * 8
                    fh.write(struct.pack("<i", nb))
                    fh.write(arr.tobytes())
                    fh.write(struct.pack("<i", nb))
                    for j1 in range(l1):
                        for j0 in range(l0):
                            raw[ap_base[a] + (r0 + j0) * nv1[a] + (k0 + j1), o] = arr[j1, j0]
                else:
                    fh.write(struct.pack("<6i", 16, 1, 1, 0, 0, 16))
    return raw


def _build_synth_mf_problem(tmp_path: Path, mirror: bool) -> dict[str, Any]:
    rng = np.random.default_rng(7 if mirror else 19)
    n_tube, n_box = 120, 40
    p = (2 * n_tube + n_box) if mirror else (n_tube + n_box)
    nv0 = np.array([8, 10, 6, 12, 9, 7], dtype=np.int32)
    nv1 = np.array([7, 9, 8, 10, 6, 8], dtype=np.int32)
    c0, c1, nc = nv0 // 2, nv1 // 2, nv0 * nv1
    ap_base = np.zeros(nv0.size, dtype=np.int32)
    ap_base[1:] = np.cumsum(nc[:-1])
    n_pm = int(np.sum(nc))
    inv_e = np.empty(n_pm, dtype=np.float64)
    for a in range(nv0.size):
        inv_e[ap_base[a] : ap_base[a] + nc[a]] = (10.0 ** (-2 + 0.8 * a)) * rng.uniform(0.2, 1.0, size=nc[a])

    geom = (nv0, nv1, c0, c1, ap_base, n_pm)
    pt, pb = tmp_path / "tube.dat", tmp_path / "box.dat"
    raw_t, raw_b = _write_synth_pm_file(pt, rng, n_tube, geom), _write_synth_pm_file(pb, rng, n_box, geom)
    A_pm = np.zeros((n_pm, p), dtype=np.float64)
    if mirror:
        for o in range(n_tube):
            A_pm[:, 2 * o] = raw_t[:, o] * inv_e
            for a in range(nv0.size):
                sl = slice(ap_base[a], ap_base[a] + nc[a])
                A_pm[sl, 2 * o + 1] = raw_t[sl, o][::-1] * inv_e[sl]
        A_pm[:, 2 * n_tube :] = raw_b * inv_e[:, None]
    else:
        A_pm[:, :n_tube] = raw_t * inv_e[:, None]
        A_pm[:, n_tube:] = raw_b * inv_e[:, None]

    w_true = np.zeros(p)
    w_true[rng.choice(p, size=50, replace=False)] = rng.uniform(0.1, 1.0, size=50)
    w_true /= w_true.sum()
    b_pm = A_pm @ w_true + rng.normal(0.0, 0.3, size=n_pm)
    A_sym_u = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(20, n_tube + n_box)), dtype=np.float64)
    A_sym = np.zeros((20, p))
    if mirror:
        A_sym[:, 0 : 2 * n_tube : 2] = A_sym_u[:, :n_tube]
        A_sym[:, 1 : 2 * n_tube : 2] = A_sym_u[:, :n_tube]
        A_sym[:, 2 * n_tube :] = A_sym_u[:, n_tube:]
    else:
        A_sym[:] = A_sym_u
    b_sym = np.ascontiguousarray(A_sym @ w_true + rng.normal(0.0, 0.01, size=20), dtype=np.float64)
    return {
        "n_tube": n_tube,
        "n_box": n_box,
        "p": p,
        "nv0": nv0,
        "nv1": nv1,
        "c0": c0,
        "c1": c1,
        "ap_base": ap_base,
        "n_pm": n_pm,
        "inv_e": inv_e,
        "pt": pt,
        "pb": pb,
        "b_pm": b_pm,
        "A_sym_u": A_sym_u,
        "b_sym": b_sym,
        "A_all": np.vstack([A_pm, A_sym]),
        "b_all": np.concatenate([b_pm, b_sym]),
        "d_raw": rng.uniform(1e1, 1e3, size=p),
    }


@pytest.mark.skipif(not _mf_nnls.available(), reason="libmf_nnls.so not built")
@pytest.mark.parametrize("mirror", [True, False])
def test_mf_nnls_mixed_and_f64_exact_parity(tmp_path: Path, mirror: bool) -> None:
    """Matrix-Free pure f64 and mixed-precision + Wilkinson/Higham IR match dense exact optimum."""
    lib = _mf_nnls._LIB
    assert lib is not None
    prob = _build_synth_mf_problem(tmp_path, mirror)
    p = int(prob["p"])
    d_raw = prob["d_raw"]
    w_ref, chi2_ref = _solve_dense_reference(prob["A_all"], prob["b_all"], d_raw, 1.0)

    h = lib.mf_create_problem(prob["n_tube"], prob["n_box"], 1 if mirror else 0)
    try:
        rc = lib.mf_load_pm_files(
            h,
            os.fsencode(prob["pt"]),
            os.fsencode(prob["pb"]),
            prob["nv0"].size,
            prob["nv0"].ctypes.data,
            prob["nv1"].ctypes.data,
            prob["c0"].ctypes.data,
            prob["c1"].ctypes.data,
            prob["ap_base"].ctypes.data,
            prob["n_pm"],
            prob["inv_e"].ctypes.data,
            prob["b_pm"].ctypes.data,
            0,
        )
        assert rc == 0
        lib.mf_append_dense_block_f64(
            h, 1, 1, prob["A_sym_u"].ctypes.data, 20, prob["n_tube"] + prob["n_box"], prob["b_sym"].ctypes.data
        )
        diag, v, bstats = np.zeros(p), np.zeros(p), np.zeros(4)
        lib.mf_finalize_precompute(h, diag.ctypes.data, v.ctypes.data, bstats.ctypes.data)
        svec = np.ascontiguousarray(1.0 / np.sqrt(diag + d_raw), dtype=np.float64)

        for method_id in (_mf_nnls._METHOD_F64, _mf_nnls._METHOD_MIXED):
            w_out, stats = np.zeros(p, dtype=np.float64), np.zeros(16, dtype=np.float64)
            rc_s = lib.mf_solve_nnls(
                h,
                d_raw.ctypes.data,
                1.0,
                1e-12,
                method_id,
                svec.ctypes.data,
                0,
                0,
                0,
                35,
                100,
                w_out.ctypes.data,
                stats.ctypes.data,
            )
            assert rc_s == 0
            assert float(stats[10]) <= 1e-12
            assert float(np.max(np.abs(w_out - w_ref))) < 1e-10
            assert int(np.sum((w_out > 0.0) != (w_ref > 0.0))) == 0
            assert abs(float(stats[12]) - chi2_ref) < 1e-6
    finally:
        lib.mf_destroy_problem(h)


def test_admm_polish_initial_pd_fallback_recovers_collinear_support() -> None:
    """Round-0 rank-deficient support falls back to top-z PD subset instead of aborting."""
    from scipy.linalg import get_lapack_funcs

    rng = np.random.default_rng(99)
    p = 24
    # Rank-8 Gram matrix (16 collinear zero-eigenvalue directions!) + tiny positive ridge
    B = rng.normal(size=(8, p))
    d_vec = np.zeros(p)
    d_vec[:10] = 1e-8
    P = B.T @ B
    P_reg = P + np.diag(d_vec)
    w_true = np.zeros(p)
    w_true[:5] = [0.3, 0.25, 0.2, 0.15, 0.1]
    q = -(P_reg @ w_true) + np.where(w_true > 0.0, 0.0, 0.5)
    a = np.ones(p)
    rho = 1.0
    # Match AdmmNonNegSolver's packed C: lower triangle = chol(P_reg + rho I), strict upper = P_reg
    C = np.asfortranarray(P_reg + rho * np.eye(p))
    (potrf,) = get_lapack_funcs(("potrf",), (C,))
    C, info = potrf(C, lower=1, clean=0, overwrite_a=1)
    assert info == 0
    pol = _AdmmPolish(C, np.diag(P_reg), q, a, 1.0, rho, tol=1e-10, chi2_scale=1.0, ridge_shift=1e-8)
    # Full support S = all 24 cols is rank-deficient (rank 10 < 24), so Round-0 dpotrf fails without fallback!
    z = np.full(p, 1e-6)
    z[:5] = w_true[:5]
    assert pol._attempt(np.arange(p), None) is None
    out = pol._attempt(np.arange(p), z)
    assert out is not None
    x_pol, _ = out
    assert float(np.max(np.abs(x_pol - w_true))) < 1e-9


def _build_synth_rebin_problem(tmp_path: Path, mirror: bool, sf: float) -> dict[str, Any]:
    from dynamite import kinematics as dyn_kin

    rng = np.random.default_rng(31 if mirror else 43)
    n_tube, n_box = 90, 30
    p = (2 * n_tube + n_box) if mirror else (n_tube + n_box)
    src_nv0 = np.array([9, 11, 7, 11], dtype=np.int32)
    src_nv1 = np.array([9, 9, 9, 7], dtype=np.int32)
    dst_nv0 = np.array([9, 11, 9, 11], dtype=np.int32)
    dst_nv1 = np.array([9, 9, 7, 7], dtype=np.int32)
    c0, c1 = (src_nv0 - 1) // 2, (src_nv1 - 1) // 2
    src_nc, dst_nc = src_nv0 * src_nv1, dst_nv0 * dst_nv1
    src_base = np.concatenate([[0], np.cumsum(src_nc[:-1])]).astype(np.int32)
    dst_base = np.concatenate([[0], np.cumsum(dst_nc[:-1])]).astype(np.int32)
    n_pm_src, n_pm_dst = int(np.sum(src_nc)), int(np.sum(dst_nc))

    pt, pb = tmp_path / "tube_rebin.dat", tmp_path / "box_rebin.dat"
    raw_t = _write_synth_pm_file(pt, rng, n_tube, (src_nv0, src_nv1, c0, c1, src_base, n_pm_src))
    raw_b = _write_synth_pm_file(pb, rng, n_box, (src_nv0, src_nv1, c0, c1, src_base, n_pm_src))

    rx_list: list[np.ndarray] = []
    ry_list: list[np.ndarray] = []
    for a in range(src_nv0.size):
        dst_e0 = np.linspace(-10.0, 10.0, int(dst_nv0[a]) + 1)
        dst_e1 = np.linspace(-12.0, 12.0, int(dst_nv1[a]) + 1)
        shift0 = 0.6 if a == 3 else 0.0
        src_e0 = np.linspace(-10.0, 10.0, int(src_nv0[a]) + 1) * sf + shift0
        src_e1 = np.linspace(-12.0, 12.0, int(src_nv1[a]) + 1) * sf
        rx_list.append(np.asfortranarray(dyn_kin.cdf_regrid_matrix(src_e0, dst_e0), dtype=np.float64))
        ry_list.append(np.asfortranarray(dyn_kin.cdf_regrid_matrix(src_e1, dst_e1), dtype=np.float64))

    inv_e = np.concatenate(
        [(10.0 ** (-1.5 + 0.6 * a)) * rng.uniform(0.2, 1.0, size=int(dst_nc[a])) for a in range(dst_nv0.size)]
    )
    A_pm = _build_ref_rebinned_pm(
        (raw_t, raw_b), (src_nv0, src_nv1, src_base, dst_base, src_nc, dst_nc), (rx_list, ry_list), inv_e, mirror=mirror
    )
    w_true = np.zeros(p)
    w_true[rng.choice(p, size=35, replace=False)] = rng.uniform(0.1, 1.0, size=35)
    w_true /= w_true.sum()
    return {
        "n_tube": n_tube,
        "n_box": n_box,
        "p": p,
        "src_nv0": src_nv0,
        "src_nv1": src_nv1,
        "dst_nv0": dst_nv0,
        "dst_nv1": dst_nv1,
        "c0": c0,
        "c1": c1,
        "dst_base": dst_base,
        "n_pm_dst": n_pm_dst,
        "pt": pt,
        "pb": pb,
        "rx_list": rx_list,
        "ry_list": ry_list,
        "inv_e": inv_e,
        "A_pm": A_pm,
        "b_pm": A_pm @ w_true + rng.normal(0.0, 0.25, size=n_pm_dst),
        "d_raw": rng.uniform(5.0, 500.0, size=p),
    }


def _build_ref_rebinned_pm(
    raw_pair: tuple[np.ndarray, np.ndarray],
    geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    regrid: tuple[list[np.ndarray], list[np.ndarray]],
    inv_e: np.ndarray,
    *,
    mirror: bool,
) -> np.ndarray:
    raw_t, raw_b = raw_pair
    src_nv0, src_nv1, src_base, dst_base, src_nc, dst_nc = geom
    rx_list, ry_list = regrid
    n_tube, n_box = raw_t.shape[1], raw_b.shape[1]
    p = (2 * n_tube + n_box) if mirror else (n_tube + n_box)
    A_pm = np.zeros((inv_e.size, p), dtype=np.float64)
    box_off = (2 * n_tube) if mirror else n_tube
    for a in range(src_nv0.size):
        s_sl = slice(int(src_base[a]), int(src_base[a] + src_nc[a]))
        d_sl = slice(int(dst_base[a]), int(dst_base[a] + dst_nc[a]))
        rx, ry = rx_list[a], ry_list[a]
        s0, s1 = int(src_nv0[a]), int(src_nv1[a])
        for o in range(n_tube):
            y_src = raw_t[s_sl, o].reshape(s0, s1)
            if mirror:
                A_pm[d_sl, 2 * o] = (rx @ y_src @ ry.T).ravel() * inv_e[d_sl]
                A_pm[d_sl, 2 * o + 1] = (rx @ y_src[::-1, ::-1] @ ry.T).ravel() * inv_e[d_sl]
            else:
                A_pm[d_sl, o] = (rx @ y_src @ ry.T).ravel() * inv_e[d_sl]
        for o in range(n_box):
            y_src = raw_b[s_sl, o].reshape(s0, s1)
            A_pm[d_sl, box_off + o] = (rx @ y_src @ ry.T).ravel() * inv_e[d_sl]
    return A_pm


@pytest.mark.skipif(not _mf_nnls.available(), reason="libmf_nnls.so not built")
@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("sf", [float(np.sqrt(3.2 / 2.91)), float(np.sqrt(2.5 / 2.91))])
def test_mf_nnls_pm_rebin_exact_parity(tmp_path: Path, mirror: bool, sf: float) -> None:
    """Native Kronecker PM rebinning (``velocity_scaling_factor != 1``) matches exact dense regrid."""
    lib = _mf_nnls._LIB
    assert lib is not None
    prob = _build_synth_rebin_problem(tmp_path, mirror, sf)
    p, d_raw = int(prob["p"]), prob["d_raw"]
    w_ref, chi2_ref = _solve_dense_reference(prob["A_pm"], prob["b_pm"], d_raw, 1.0)

    h = lib.mf_create_problem(prob["n_tube"], prob["n_box"], 1 if mirror else 0)
    try:
        rc = lib.mf_load_pm_files(
            h,
            os.fsencode(prob["pt"]),
            os.fsencode(prob["pb"]),
            prob["dst_nv0"].size,
            prob["dst_nv0"].ctypes.data,
            prob["dst_nv1"].ctypes.data,
            prob["c0"].ctypes.data,
            prob["c1"].ctypes.data,
            prob["dst_base"].ctypes.data,
            prob["n_pm_dst"],
            prob["inv_e"].ctypes.data,
            prob["b_pm"].ctypes.data,
            0,
        )
        assert rc == 0
        ap_rebin_id = np.arange(prob["dst_nv0"].size, dtype=np.int32)
        rx_ptrs = (ctypes.c_void_p * len(prob["rx_list"]))(*[r.ctypes.data for r in prob["rx_list"]])
        ry_ptrs = (ctypes.c_void_p * len(prob["ry_list"]))(*[r.ctypes.data for r in prob["ry_list"]])
        rc_r = lib.mf_set_pm_rebin(
            h,
            prob["dst_nv0"].size,
            prob["src_nv0"].ctypes.data,
            prob["src_nv1"].ctypes.data,
            ap_rebin_id.ctypes.data,
            len(prob["rx_list"]),
            prob["dst_nv0"].ctypes.data,
            prob["src_nv0"].ctypes.data,
            prob["dst_nv1"].ctypes.data,
            prob["src_nv1"].ctypes.data,
            ctypes.byref(rx_ptrs),
            ctypes.byref(ry_ptrs),
        )
        assert rc_r == 0

        diag, v, bstats = np.zeros(p), np.zeros(p), np.zeros(4)
        lib.mf_finalize_precompute(h, diag.ctypes.data, v.ctypes.data, bstats.ctypes.data)
        diag_ref, v_ref = np.sum(prob["A_pm"] ** 2, axis=0), prob["A_pm"].T @ prob["b_pm"]
        assert float(np.max(np.abs(diag - diag_ref)) / np.max(diag_ref)) < 1e-12
        assert float(np.max(np.abs(v - v_ref)) / np.max(np.abs(v_ref))) < 1e-12

        svec = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(diag + d_raw, 1e-30)), dtype=np.float64)
        for method_id in (_mf_nnls._METHOD_F64, _mf_nnls._METHOD_MIXED):
            w_out, stats = np.zeros(p, dtype=np.float64), np.zeros(16, dtype=np.float64)
            rc_s = lib.mf_solve_nnls(
                h,
                d_raw.ctypes.data,
                1.0,
                1e-12,
                method_id,
                svec.ctypes.data,
                0,
                0,
                0,
                35,
                100,
                w_out.ctypes.data,
                stats.ctypes.data,
            )
            assert rc_s == 0
            assert float(stats[10]) <= 1e-12
            assert float(np.max(np.abs(w_out - w_ref))) < 1e-10
            assert int(np.sum((w_out > 0.0) != (w_ref > 0.0))) == 0
            assert abs(float(stats[12]) - chi2_ref) < 1e-6
    finally:
        lib.mf_destroy_problem(h)


@pytest.mark.skipif(not _mf_nnls.available(), reason="libmf_nnls.so not built")
def test_mf_nnls_python_rebin_spec_matches_proper_motions() -> None:
    """``_pm_set_rebin_spec`` reproduces ``ProperMotions.rebin_orblib_to_observations`` at ``sf != 1``."""
    from dynamite import kinematics as dyn_kin

    n_ap, nv0, nv1 = 3, 11, 9
    vxrange, vyrange = 15.0, 12.0
    rng = np.random.default_rng(77)
    pm_obs = rng.uniform(0.0, 1.0, size=(n_ap, nv0, nv1))
    vxedg = np.linspace(-vxrange, vxrange, nv0 + 1)
    vyedg = np.linspace(-vyrange, vyrange, nv1 + 1)

    kins = dyn_kin.ProperMotions.__new__(dyn_kin.ProperMotions)
    kins.data = {"PM_2dhist": pm_obs, "vxrange": vxrange, "vyrange": vyrange}
    kins.hist_width = np.array([2.0 * vxrange, 2.0 * vyrange])
    kins.hist_bins = np.array([nv0, nv1])
    d0, d1, spec_unit = _mf_nnls._pm_set_rebin_spec(kins, nv0, nv1, 1.0)
    assert (d0, d1, spec_unit) == (nv0, nv1, None)

    sf = float(np.sqrt(3.2 / 2.91))
    d0, d1, spec_scaled = _mf_nnls._pm_set_rebin_spec(kins, nv0, nv1, sf)
    assert (d0, d1) == (nv0, nv1)
    assert spec_scaled is not None
    rx, ry = spec_scaled
    assert rx.flags.f_contiguous
    assert ry.flags.f_contiguous

    y_orb = rng.uniform(0.0, 1.0, size=(5, nv0, nv1, n_ap))
    vel_hist = dyn_kin.Histogram2D(xedg=(vxedg.copy(), vyedg.copy()), y=y_orb)
    vel_hist.scale_x_values(sf)
    ref_rebinned = kins.rebin_orblib_to_observations(vel_hist)
    got_rebinned = np.einsum("iu,ouva,jv->oija", rx, y_orb, ry)
    assert float(np.max(np.abs(got_rebinned - ref_rebinned))) < 1e-14


@pytest.mark.skipif(not _mf_nnls.available(), reason="libmf_nnls.so not built")
def test_mf_read_losvd_rejects_oob_bins_cleanly(tmp_path: Path) -> None:
    """Out-of-bounds 1D LOSVD bin indices return ``rc == -7`` instead of segfaulting."""
    lib = _mf_nnls._LIB
    assert lib is not None
    # Simulate a 23-bin (i_min=-11..+11) orbit library read with a 21-bin (set_nv=21) config.
    losvd_path = tmp_path / "oob_losvd.dat"
    with losvd_path.open("wb") as fh:
        fh.write(struct.pack("<i2idi", 16, 1, 11, 8.0, 16))  # 24-byte Fortran header
        fh.write(struct.pack("<4i", 8, -11, 11, 8))
        vals = np.ones(23, dtype=np.float64)
        fh.write(struct.pack("<i", vals.nbytes))
        fh.write(vals.tobytes())
        fh.write(struct.pack("<i", vals.nbytes))

    ap_set = np.array([0], dtype=np.int32)
    ap_loc = np.array([0], dtype=np.int32)
    set_nv = np.array([21], dtype=np.int32)
    set_na = np.array([1], dtype=np.int32)
    buf = np.zeros((1, 21, 1), dtype=np.float32)
    ptrs = (ctypes.c_void_p * 1)(buf.ctypes.data)
    rc = int(
        lib.mf_read_losvd_file_f32(
            os.fsencode(losvd_path),
            24,
            1,
            1,
            ap_set.ctypes.data,
            ap_loc.ctypes.data,
            set_nv.ctypes.data,
            set_na.ctypes.data,
            1,
            ctypes.byref(ptrs),
        )
    )
    assert rc == -7


@pytest.mark.skipif(not _mf_nnls.available(), reason="libmf_nnls.so not built")
def test_mf_nnls_ill_conditioned_collinear_high_diag_certifies(tmp_path: Path) -> None:
    """Certifies exact KKT even with 11-decade diag_A spread, collinear high-weight rows, and large ||b||^2."""
    lib = _mf_nnls._LIB
    assert lib is not None
    prob = _build_synth_mf_problem(tmp_path, mirror=False)
    n_u = int(prob["p"])
    rng = np.random.default_rng(2026)

    # Add an extreme-weight row (1e7 scale -> diag_A ~ 1e14, d_raw/diag_A ~ 1e-11) shared across
    # 12 nearly-collinear orbits with a huge ||b||^2 offset (reproduces orblib_200_013/ml02.78).
    A_ext = np.zeros((2, n_u), dtype=np.float64)
    col_grp = np.arange(0, 12)
    A_ext[0, col_grp] = 1.0e7 * (1.0 + rng.uniform(-1e-4, 1e-4, size=col_grp.size))
    A_ext[0, 12:30] = 1.0e5 * rng.uniform(0.2, 1.0, size=18)
    A_ext[1, :] = 1.0e3 * rng.uniform(0.5, 1.5, size=n_u)
    b_ext = np.array([50.0, 5.0e3], dtype=np.float64)

    A_sym_u = np.ascontiguousarray(np.vstack([prob["A_sym_u"], A_ext]), dtype=np.float64)
    b_sym = np.ascontiguousarray(np.concatenate([prob["b_sym"], b_ext]), dtype=np.float64)
    A_all = np.vstack([prob["A_all"], A_ext])
    b_all = np.concatenate([prob["b_all"], b_ext])
    d_raw = prob["d_raw"].copy()
    d_raw[col_grp] = 1.0e3  # d_raw / diag_A ~ 1e-11

    h = lib.mf_create_problem(prob["n_tube"], prob["n_box"], 0)
    try:
        rc = lib.mf_load_pm_files(
            h,
            os.fsencode(prob["pt"]),
            os.fsencode(prob["pb"]),
            prob["nv0"].size,
            prob["nv0"].ctypes.data,
            prob["nv1"].ctypes.data,
            prob["c0"].ctypes.data,
            prob["c1"].ctypes.data,
            prob["ap_base"].ctypes.data,
            prob["n_pm"],
            prob["inv_e"].ctypes.data,
            prob["b_pm"].ctypes.data,
            0,
        )
        assert rc == 0
        lib.mf_append_dense_block_f64(h, 1, 1, A_sym_u.ctypes.data, A_sym_u.shape[0], n_u, b_sym.ctypes.data)
        diag, v, bstats = np.zeros(n_u), np.zeros(n_u), np.zeros(4)
        lib.mf_finalize_precompute(h, diag.ctypes.data, v.ctypes.data, bstats.ctypes.data)
        svec = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(diag + d_raw, 1e-30)), dtype=np.float64)

        for method_id in (_mf_nnls._METHOD_F64, _mf_nnls._METHOD_MIXED):
            w_out, stats = np.zeros(n_u, dtype=np.float64), np.zeros(16, dtype=np.float64)
            rc_s = lib.mf_solve_nnls(
                h,
                d_raw.ctypes.data,
                1.0,
                1e-10,
                method_id,
                svec.ctypes.data,
                0,
                0,
                0,
                40,
                -1,
                w_out.ctypes.data,
                stats.ctypes.data,
            )
            assert rc_s == 0
            assert float(stats[10]) <= 1e-10
            # Independently verify exact KKT residual directly from unsquared A_all!
            g = A_all.T @ (A_all @ w_out - b_all) + d_raw * w_out
            nu = float(np.median(g[w_out > 0.0]))
            r = np.where(w_out > 0.0, g - nu, np.minimum(g - nu, 0.0))
            assert float(np.sum((r**2) / d_raw)) <= 1e-10
    finally:
        lib.mf_destroy_problem(h)
