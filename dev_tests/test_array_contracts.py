"""Pytest-time shape/dtype checks of the jaxtyping annotations on our numerical entry points.

Production imports these functions unchecked (dynamite/_array_types.py makes the
annotations inert without jaxtyping, and nothing wraps the hot paths). Here each
entry point is wrapped with jaxtyping + beartype and run on a small consistent
problem, so a wrong annotation fails loudly; one negative case per module shows the
check is live. Skips when jaxtyping or beartype is not installed.
"""

import numpy as np
import pytest

jaxtyping = pytest.importorskip("jaxtyping")
pytest.importorskip("beartype")

from beartype import BeartypeConf, beartype  # noqa: E402

from dynamite import _fast_orblib, fitstat_pm, vp_polish  # noqa: E402

_CHECK = beartype(conf=BeartypeConf(is_pep484_tower=True))  # an int is a valid float, as in the callers


def checked(fn):
    return jaxtyping.jaxtyped(typechecker=_CHECK)(fn)


def test_fitstat_pm_contracts():
    rng = np.random.default_rng(0)
    n, k2 = 7, 5
    M = rng.random((n, k2)) + 0.1
    h0 = rng.random(k2) + 0.1
    F, g = checked(fitstat_pm.laplace_terms)(M, h0, n, 2.0)
    Lt = checked(fitstat_pm.laplace_lt)(F, checked(fitstat_pm.default_delta)(n, 2.0))
    h = h0 * 1.1
    checked(fitstat_pm.stat_offset_free)(h, Lt, g, h0)
    checked(fitstat_pm.stat_exact)(h, M, n, 2.0)
    D = rng.random((k2, 2))
    G, Gp, _gt = checked(fitstat_pm.project_shift)(Lt, g, D)
    checked(fitstat_pm.project_rows)(rng.random((3, k2)), G, Gp)
    with pytest.raises(jaxtyping.TypeCheckError):
        checked(fitstat_pm.laplace_lt)(F[:, :-1], 1e-3)  # not square


def test_vp_polish_contracts():
    edg = np.linspace(-3, 3, 7)
    sm = vp_polish.ShiftMatrices(edg)
    call = checked(vp_polish.ShiftMatrices.__call__)
    S = call(sm, np.array([0.0, 0.3]))
    assert S.shape == (2, 6, 6)
    rng = np.random.default_rng(1)
    D = rng.random((2, 6, 6))
    fit = vp_polish.CentreFit((edg, edg), D, D + 1.0)
    c = np.zeros((2, 2))
    checked(vp_polish.CentreFit.chi2)(fit, D, c)
    checked(vp_polish.CentreFit._lm)(fit, D, c.copy())
    with pytest.raises(jaxtyping.TypeCheckError):
        checked(vp_polish.CentreFit.chi2)(fit, D, np.zeros((2, 3)))  # centres are (a, 2)


@pytest.mark.skipif(not _fast_orblib.available(), reason="libfast_orblib.so not built")
def test_fast_orblib_contracts():
    rng = np.random.default_rng(2)
    A = np.ascontiguousarray(rng.random((6, 4)))
    rows = np.array([0, 2, 5], dtype=np.int64)
    out = checked(_fast_orblib.gather_rows_c_f64)(A, rows)
    assert np.array_equal(out, A[rows])
    G = np.zeros((4, 4), order="F")
    checked(_fast_orblib.sparse_ata_upper_rows_f64)(A, rows, G)
    sub = np.asfortranarray(rng.random((2, 2)))
    checked(_fast_orblib.scatter_add_upper)(G, sub, np.array([1, 3], dtype=np.int64))
    with pytest.raises(jaxtyping.TypeCheckError):
        checked(_fast_orblib.gather_rows_c_f64)(A, rows.astype(float))  # row indices are integers
