"""Optional C++20/OpenMP/MKL Cholesky-free Gram QP solver (``WSEQP``).

Solves the exact simplex-constrained convex QP

    min_{x >= 0, a^T x = m}  0.5 * x^T (P + diag(d_reg)) x + q^T x

to an exact float64 Frank-Wolfe / KKT optimality certificate without ever
forming or factoring a full ``p x p`` Cholesky factor (``~17x`` faster than
ADMM at ``p = 45,000`` with sparse KL support). Falls back cleanly when
``libqp_gram.so`` is absent.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

import numpy as np

from dynamite._array_types import Float

F64Vec = Float[np.ndarray, " p"]
F64Mat = Float[np.ndarray, "p p"]

_METHOD_WSEQP = 4
_LIB: ctypes.CDLL | None = None
_SO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqp_gram.so")


def _load_lib() -> ctypes.CDLL | None:
    if not os.path.isfile(_SO_PATH):
        return None
    try:
        lib = ctypes.CDLL(_SO_PATH)
        lib.solve_qp_gram_c.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.solve_qp_gram_c.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    return lib


_LIB = _load_lib()


def available() -> bool:
    """Return True if the compiled ``libqp_gram.so`` engine is loaded."""
    return _LIB is not None


@dataclass(frozen=True)
class WseqpProblem:
    """Normalized Gram QP inputs (``P`` unregularised, ``d_reg`` diagonal shift)."""

    P: F64Mat
    q: F64Vec
    d_reg: F64Vec | float
    eq_coeff: F64Vec
    eq_rhs: float
    chi2_scale: float


@dataclass(frozen=True)
class WseqpConfig:
    """Tuning parameters for the exact-KKT Gram working-set QP solver."""

    tol: float = 1.0e-10
    max_rounds: int = 40
    max_add: int = -1  # -1 = adaptive batch size (1500 -> 4000 on large supports)


@dataclass(frozen=True)
class WseqpResult:
    """Certified solution and timing diagnostics from ``solve_gram_wseqp``."""

    x: F64Vec
    certified: bool
    gap: float
    elapsed_s: float
    chol_s: float
    rounds: int
    max_support: int
    nnz: int


def solve_gram_wseqp(
    problem: WseqpProblem,
    config: WseqpConfig | None = None,
) -> WseqpResult:
    """Solve ``min 0.5 x^T (P + diag(d_reg)) x + q^T x`` via C++ WSEQP.

    ``problem.P`` is read-only (never overwritten or copied) and must be
    symmetric float64 (C- or F-contiguous; both layouts are identical for a
    symmetric matrix).
    """
    if _LIB is None:
        raise RuntimeError("libqp_gram.so is not built; run scripts/build_nnls_engines.sh first.")
    cfg = config or WseqpConfig()
    P_c = np.ascontiguousarray(problem.P, dtype=np.float64)
    q_c = np.ascontiguousarray(problem.q, dtype=np.float64)
    a_c = np.ascontiguousarray(problem.eq_coeff, dtype=np.float64)
    p = int(q_c.shape[0])
    if np.ndim(problem.d_reg) == 0:
        d_c = np.full(p, float(problem.d_reg), dtype=np.float64)
    else:
        d_c = np.ascontiguousarray(problem.d_reg, dtype=np.float64)
    diag_preg = np.maximum(np.diag(P_c) + d_c, 1.0e-30)
    s_vec = np.ascontiguousarray(1.0 / np.sqrt(diag_preg), dtype=np.float64)

    x_out = np.zeros(p, dtype=np.float64)
    stats = np.zeros(16, dtype=np.float64)
    rc = int(
        _LIB.solve_qp_gram_c(
            P_c.ctypes.data,
            d_c.ctypes.data,
            q_c.ctypes.data,
            a_c.ctypes.data,
            float(problem.eq_rhs),
            float(problem.chi2_scale),
            float(cfg.tol),
            p,
            _METHOD_WSEQP,
            s_vec.ctypes.data,
            0,
            0,
            0,
            int(cfg.max_rounds),
            int(cfg.max_add),
            x_out.ctypes.data,
            stats.ctypes.data,
        )
    )
    return WseqpResult(
        x=x_out,
        certified=(rc == 0),
        gap=float(stats[10]),
        elapsed_s=float(stats[1]),
        chol_s=float(stats[4]),
        rounds=int(stats[9]),
        max_support=int(stats[11]),
        nnz=int(np.count_nonzero(x_out > 0.0)),
    )
