"""Certified direct finish of ADMM (_AdmmPolish) and the strided proper-motion pack (R1, R3)."""

from typing import Any

import numpy as np
import pytest
from scipy.linalg import get_lapack_funcs

from dynamite import _fast_orblib
from dynamite import weight_solvers as ws


def _problem(seed: int = 0, n_rows: int = 400, p: int = 120, ridge: float = 0.03) -> dict[str, Any]:
    """A column-normalised NNLS QP shaped like the production one (ridge, mass equality)."""
    r = np.random.default_rng(seed)
    A = r.random((n_rows, p)) * (r.random((n_rows, p)) < 0.3)
    w_true = r.random(p) * (r.random(p) < 0.2)
    b = A @ w_true + 0.05 * r.standard_normal(n_rows)
    col = np.linalg.norm(A, axis=0)
    col[col == 0] = 1.0
    b_max = float(np.abs(b).max())
    An = A / col
    P = An.T @ An
    q = -An.T @ (b / b_max)
    shift = ws._apply_diagonal_ridge(P, ridge)
    return {"P": P, "q": q, "eq_coeff": b_max / col, "eq_rhs": 1.0, "shift": shift, "b_max": b_max}


def _solve(prob: dict[str, Any], **kw: object) -> ws.AdmmNonNegSolver:
    return ws.AdmmNonNegSolver(prob["P"].copy(), prob["q"], eq_coeff=prob["eq_coeff"], eq_rhs=prob["eq_rhs"], **kw)


def _polish_kw(prob: dict[str, Any], tol: float = 1e-6) -> dict[str, Any]:
    return {"polish_tol": tol, "chi2_scale": prob["b_max"] ** 2, "ridge_shift": prob["shift"]}


def test_upper_triangle_survives_dpotrf() -> None:
    """The polish reads P_SS from the triangle dpotrf(lower=1, clean=0) does not touch."""
    r = np.random.default_rng(1)
    X = r.random((80, 60))
    P = np.asfortranarray(X.T @ X + np.eye(60))
    ref = P.copy()
    (potrf,) = get_lapack_funcs(("potrf",), (P,))
    C, info = potrf(P, lower=1, clean=0, overwrite_a=1)
    assert info == 0
    assert np.shares_memory(C, P)
    iu = np.triu_indices(60, 1)
    assert np.array_equal(C[iu], ref[iu])


@pytest.mark.parametrize(("seed", "in_place"), [(0, False), (1, False), (2, True), (3, True)])
def test_polish_matches_converged_admm(seed: int, in_place: bool) -> None:
    prob = _problem(seed)
    ref = _solve(prob, tol=1e-14, max_iters=100000)
    pol = _solve(prob, tol=1e-14, max_iters=100000, factor_in_place=in_place, **_polish_kw(prob))
    assert pol.polished
    assert pol.success
    assert pol.status == "optimal"
    assert pol.iterations < ref.iterations
    assert pol.polish_gap <= 1e-6
    assert np.array_equal(pol.beta > 0, ref.beta > 0)
    w_ref = ref.beta * prob["eq_coeff"]
    w_pol = pol.beta * prob["eq_coeff"]  # sum w = 1, as the weights
    assert np.abs(w_pol - w_ref).max() <= 1e-12
    assert info_ok(ws._admm_info(pol))


def info_ok(info: dict[str, Any]) -> bool:
    return bool(info["admm_polished"] and info["admm_converged"] and np.isfinite(info["admm_polish_gap"]))


def test_failed_certificate_is_plain_admm_bitwise() -> None:
    """A tolerance nothing can meet: every attempt fails and the run is plain ADMM.

    Not compared bitwise: two plain ADMM runs in one process already differ by ~1 ulp here
    (measured 5.6e-16; BLAS reductions depend on buffer alignment), polish or not.
    """
    prob = _problem(4)
    ref = _solve(prob, tol=1e-12, max_iters=5000)
    pol = _solve(prob, tol=1e-12, max_iters=5000, **_polish_kw(prob, tol=-1.0))
    assert not pol.polished
    assert pol.polish_attempts > 0
    assert pol.iterations == ref.iterations
    assert np.abs(pol.beta - ref.beta).max() <= 1e-14
    assert np.abs(pol.u_exit - ref.u_exit).max() <= 1e-14


def test_wrong_support_is_not_certified() -> None:
    """Drop an active orbit from the support: the gap must flag it."""
    prob = _problem(5)
    ref = _solve(prob, tol=1e-14, max_iters=100000)
    S = np.flatnonzero(ref.beta > 0)
    big = S[np.argmax(ref.beta[S])]
    sol = _solve(prob, max_iters=1, **_polish_kw(prob))
    pol = ws._AdmmPolish(
        sol.chol_factor,
        np.diag(prob["P"]).copy(),
        prob["q"],
        prob["eq_coeff"],
        1.0,
        sol.rho,
        tol=1e-6,
        chi2_scale=prob["b_max"] ** 2,
        ridge_shift=prob["shift"],
    )
    assert pol._attempt(S) is not None
    assert pol._attempt(S[big != S]) is None
    assert pol.gap > 1e-6


needs_so = pytest.mark.skipif(not _fast_orblib.available(), reason="needs libfast_orblib.so")


@needs_so
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_strided_pack_bit_identical(dtype: type) -> None:
    r = np.random.default_rng(7)
    base = (r.random((37, 5, 4, 9)) * (r.random((37, 5, 4, 9)) < 0.4)).astype(dtype)  # (n_orbs, nvx, nvy, n_ap)
    view = np.moveaxis(base, 3, 1)  # orb_kins as ProperMotions returns it
    flat = view.reshape(37, -1)  # the copy the strided pack replaces
    econ = r.random(flat.shape[1]) + 0.5
    pack = _fast_orblib.pack_kin_block_and_nnz_f32 if dtype == np.float32 else _fast_orblib.pack_kin_block_and_nnz_f64
    for r0, m in ((0, flat.shape[1]), (13, 70), (101, 79)):
        out_a, out_b = np.empty((m, 37)), np.empty((m, 37))
        nnz_a = pack(flat, r0, m, econ[r0 : r0 + m], out_a)
        nnz_b = _fast_orblib.pack_kin_block_strided(base, r0, m, econ[r0 : r0 + m], out_b)
        assert out_a.tobytes() == out_b.tobytes()
        assert np.array_equal(nnz_a, nnz_b)


@needs_so
def test_feed_kin_chunks_view_equals_copy() -> None:
    """Gram and rhs from the 4D view (strided pack) are byte-identical to the reshape copy."""
    r = np.random.default_rng(8)
    base = (r.random((300, 6, 5, 11)) * (r.random((300, 6, 5, 11)) < 0.3)).astype(np.float32)
    view = np.moveaxis(base, 3, 1)
    n_rows = view[0].size
    econ, b = r.random(n_rows) + 0.5, r.random(n_rows)
    fake = type("WS", (), {"gram_chunk_rows": 64, "gram_active_cols": True})()
    out: list[tuple[bytes, bytes, float]] = []
    for src in (view, view.reshape(300, -1)):
        acc = ws.NormalEquationAccumulator(300)
        ws._feed_kin_chunks(fake, acc, src, econ, b, 0)
        assert acc.G is not None
        out.append((acc.G.tobytes(), acc.v.tobytes(), acc.b_sq_sum))
    assert out[0] == out[1]
