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
    pol.max_rounds = 1  # one solve, no active-set correction
    assert pol._attempt(S[big != S]) is None
    assert pol.gap > 1e-6
    pol.max_rounds = ws._AdmmPolish.max_rounds  # the active-set loop puts the orbit back
    out = pol._attempt(S[big != S])
    assert out is not None
    assert np.abs(out[0] - ref.beta).max() <= 1e-9


def _weak_problem(seed: int, p_shell: int = 12, n_shell: int = 20) -> dict[str, Any]:
    """Near-collinear columns and a per-column shift with mean ~3e-5 spread over decades.

    Shaped like ridge_mode pearson_kl_mrad on omega Cen (mean shift 3.4e-5 against the 0.03 ridge),
    where ADMM's support is still moving when the old 3-round polish tried it.
    """
    r = np.random.default_rng(seed)
    n_rows, p = 600, p_shell * n_shell
    x = np.linspace(0, 1, n_rows)
    B = np.exp(-0.5 * ((x[:, None] - np.linspace(0, 1, 30)[None]) / 0.04) ** 2)
    shell = np.repeat(np.arange(n_shell), p_shell)
    k = np.clip((shell / n_shell * 30)[None] + r.normal(0, 2, (3, p)), 0, 29).astype(int)
    Cm = np.zeros((30, p))
    np.add.at(Cm, (k, np.arange(p)[None].repeat(3, 0)), r.random((3, p)))
    A = (B @ Cm) * np.exp(r.normal(0, 1, p))
    prior = np.repeat(np.exp(-0.5 * ((np.arange(n_shell) - 12) / 3.0) ** 2) + 1e-5, p_shell)
    prior /= prior.sum()
    b = A @ (prior * np.exp(r.normal(0, 1, p)) / 1.3)
    b += 0.01 * np.abs(b).max() * r.standard_normal(n_rows)
    col = np.linalg.norm(A, axis=0)
    b_max = float(np.abs(b).max())
    raw = 1.0 / (col**2 * prior)
    c = 3e-5 / raw.mean()  # lambda of lambda sum w^2 / prior in chi2 units, as _ridge_kl_diag
    shift = c * raw  # P_jj += lambda / (col^2 p), as _ridge_kl_diag
    An = A / col
    P = An.T @ An
    P.flat[:: p + 1] += shift
    return {
        "P": P,
        "q": -An.T @ (b / b_max),
        "eq_coeff": b_max / col,
        "eq_rhs": 1.0,
        "shift": shift,
        "b_max": b_max,
        "A": A,
        "b": b,
        "c": c,
        "prior": prior,
        "col": col,
    }


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_weak_ridge_polish_matches_lawson_hanson(seed: int) -> None:
    """KL-weak per-column ridge: the active-set finish is certified and equals scipy's NNLS optimum."""
    from scipy.optimize import nnls  # test-only

    prob = _weak_problem(seed)
    A, b, p = prob["A"], prob["b"], prob["P"].shape[0]
    big = 1e4 * np.abs(A).max()  # the mass equality as a heavy row
    M = np.vstack([A, np.diag(np.sqrt(prob["c"] / prob["prior"])), big * np.ones((1, p))])
    w_ref, _ = nnls(M, np.concatenate([b, np.zeros(p), [big]]), maxiter=50 * p)
    f_ref = float(np.sum((A @ w_ref - b) ** 2) + prob["c"] * np.sum(w_ref**2 / prob["prior"]))
    # the gap bounds chi2, not w: this problem is so flat that a 1e-5 relative gap allows 50% weight
    # differences, so the tolerance is relative (production: 1e-6 on chi2 ~6e5)
    pol = _solve(prob, alpha=1.9, tol=1e-10, max_iters=20000, **_polish_kw(prob, tol=1e-12 * f_ref))
    assert pol.polished
    assert pol.iterations < 1000
    w = pol.beta * prob["b_max"] / prob["col"]
    assert np.array_equal(w > 0, w_ref > 1e-14 * w_ref.max())
    assert np.abs(w - w_ref).max() <= 1e-4 * w.max()  # scipy's NNLS is the looser of the two (~5e-6)


def _collinear_weak_problem(seed: int = 7) -> dict[str, Any]:
    """Wide rank-deficient collinear weak-KL matrix whose bulk add fails dpotrf (0de7c1c abort)."""
    rng = np.random.default_rng(seed)
    m_rows, p_base, n_clones = 40, 50, 60
    p = p_base + n_clones
    col_scales = 10.0 ** rng.uniform(1.0, 3.0, size=p_base)
    A_base = rng.normal(0.0, 1.0, size=(m_rows, p_base)) * col_scales[None, :]
    # Exact collinear clones (0.85x norm -> suboptimal at optimum, so S_opt lies in A_base and is PD;
    # off-optimum, bulk-adding all lam < 0 pulls in parent+clones at shift ~2e-16 -> dpotrf fails).
    A = np.hstack([A_base, A_base[:, np.arange(n_clones) % 20] * 0.85])
    w_true = np.zeros(p)
    w_true[:10] = rng.uniform(0.05, 0.15, size=10)
    w_true /= w_true.sum()
    b = A @ w_true + 1e-2 * np.linalg.norm(A @ w_true) / np.sqrt(m_rows) * rng.standard_normal(m_rows)
    col = np.linalg.norm(A, axis=0)
    b_max = float(np.abs(b).max())
    add_raw = np.full(p, 1e-10 * p)
    shift = add_raw / (col * col)
    An = A / col
    P = An.T @ An
    P.flat[:: p + 1] += shift
    return {
        "P": P,
        "q": -An.T @ (b / b_max),
        "eq_coeff": b_max / col,
        "eq_rhs": 1.0,
        "shift": shift,
        "b_max": b_max,
        "A": A,
        "b": b,
        "add_raw": add_raw,
        "col": col,
    }


def test_rank_deficient_collinear_weak_kl_certifies() -> None:
    """Rank-deficient collinear weak-KL matrix: Cauchy backtracking recovers from bulk-add dpotrf failure."""
    from scipy.optimize import nnls  # test-only

    prob = _collinear_weak_problem()
    P, q, eq_coeff, shift = prob["P"], prob["q"], prob["eq_coeff"], prob["shift"]
    A, b, add_raw, b_max, col = prob["A"], prob["b"], prob["add_raw"], prob["b_max"], prob["col"]
    p = P.shape[0]

    # Reference via Lawson-Hanson NNLS
    big = 1e4 * np.abs(A).max()
    M = np.vstack([A, np.diag(np.sqrt(add_raw)), big * np.ones((1, p))])
    w_ref, _ = nnls(M, np.concatenate([b, np.zeros(p), [big]]), maxiter=50 * p)
    f_ref = float(np.sum((A @ w_ref - b) ** 2) + np.sum(add_raw * w_ref**2))

    # Full ADMM + polish certifies and matches Lawson-Hanson objective
    pol = _solve(prob, rho=0.3, alpha=1.8, tol=1e-10, max_iters=20000, **_polish_kw(prob, tol=1e-4))
    assert pol.polished
    assert pol.success
    assert pol.polish_gap <= 1e-4
    w = pol.beta * b_max / col
    f_pol = float(np.sum((A @ w - b) ** 2) + np.sum(add_raw * w**2))
    assert np.isclose(f_pol, f_ref, rtol=1e-6, atol=1e-4)

    # Direct _attempt from a subset of S_opt: prove full bulk add fails dpotrf (0de7c1c abort),
    # while Cauchy backtracking recovers and certifies to <= 1e-4.
    S0 = np.flatnonzero(pol.beta > 0)[:10]
    sol1 = _solve(prob, max_iters=1)
    d_orig = np.diag(P).copy()
    sol0 = ws._solve_on_support(sol1.chol_factor, d_orig, S0, q, eq_coeff, 1.0, sol1.rho)
    assert sol0 is not None
    x0 = np.zeros(p)
    x0[S0] = sol0[0]
    lam0 = ws._chol_matvec(sol1.chol_factor, x0, sol1.rho) + q + sol0[1] * eq_coeff
    lam0[S0] = 0.0
    S_bulk = np.union1d(S0[sol0[0] > 0], np.flatnonzero(lam0 < 0))
    assert ws._solve_on_support(sol1.chol_factor, d_orig, S_bulk, q, eq_coeff, 1.0, sol1.rho) is None

    pol_obj = ws._AdmmPolish(
        sol1.chol_factor, d_orig, q, eq_coeff, 1.0, sol1.rho, tol=1e-4, chi2_scale=b_max**2, ridge_shift=shift
    )
    out = pol_obj._attempt(S0)
    assert out is not None
    assert pol_obj.gap <= 1e-4
    assert np.abs(out[0] - pol.beta).max() <= 1e-8


def test_periodic_polish_triggers_despite_flickering_orbit() -> None:
    """A flickering boundary orbit cannot starve polish: periodic trigger certifies at it = periodic."""
    prob = _problem(6)
    ref = _solve(prob, tol=1e-14, max_iters=100000)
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
    z_a = ref.beta.copy()
    z_b = ref.beta.copy()
    off = int(np.flatnonzero(z_a == 0)[0])
    z_b[off] = 1e-9  # single flickering boundary orbit toggled every check
    got = None
    for k in range(1, pol.periodic // pol.every + 1):
        it = k * pol.every
        got = pol.step(z_a if k % 2 else z_b, it)
        if it < pol.periodic:
            assert got is None
    assert got is not None
    assert pol.attempts == 1
    assert pol.gap <= 1e-6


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
