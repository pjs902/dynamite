import faulthandler
import ctypes
import functools
import os
import copy
import json
import time
import contextlib
import numpy as np
from astropy import table
from astropy.io import ascii
import subprocess
import logging
from types import SimpleNamespace
from typing import NamedTuple
from scipy import optimize, sparse

try:
    import cvxopt
except ModuleNotFoundError:
    pass

# scipy, not cvxopt: AdmmNonNegSolver needs these and is otherwise
# cvxopt-free, so importing them under the cvxopt guard would make
# nnls_solver='admm' die with NameError on a machine without cvxopt -
# swallowed by solve()'s except Exception into silent nan weights.
from scipy.linalg.lapack import dpotrf, dpotrs, spotrf, spotrs
from scipy.linalg.blas import dsyrk, ssyrk, dtrmv
from dynamite import _fast_orblib

try:
    # adelie's rayon thread pool mis-detects core count on high-core-count
    # machines and narrows this process's own CPU affinity to a single core
    # as a side effect of import; every process forked afterwards (pool
    # workers, orblib chunks) would otherwise inherit that one-core mask.
    # Restore what we had rather than opening up to os.cpu_count(): that is
    # the whole machine, so it would also discard a restriction the user
    # meant to impose (taskset is not cgroup-enforced, so nothing else
    # would put it back).
    _saved_affinity = (
        os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    )
    import adelie.solver as _adelie_solver
    import adelie.matrix as _adelie_matrix

    _ADELIE_AVAILABLE = True
    if _saved_affinity is not None:
        os.sched_setaffinity(0, _saved_affinity)
except ImportError:
    _ADELIE_AVAILABLE = False

from dynamite import constants
from dynamite import analysis
from dynamite import fitstat_pm
from dynamite import kinematics as dyn_kin
from collections.abc import Callable
from typing import Any
from numpy.typing import DTypeLike
from dynamite._array_types import Float


class AdelieProblem(NamedTuple):
    """Everything the adelie path needs, built without materializing A.

    ``X`` has exactly n_rows rows: the sqrt(mu) penalty row REPLACES A's
    total-mass row, which survives only as the small vector ``row0_vec``
    (bitwise equal to A[0], i.e. ones/econ[0])."""

    X: np.ndarray  # (n_rows, n_orbs) F-order, column-scaled
    col_norm: np.ndarray  # (n_orbs,) unit-L2 norms incl. penalty row
    y: np.ndarray  # (n_rows,) ALM target; slot 0 updated per iter
    row0_vec: np.ndarray  # (n_orbs,) == A[0] bitwise
    b0: float  # rhs[0] = total_mass/total_mass_error


class GramProblem(NamedTuple):
    """Everything the blockwise Gram path needs to run cvxopt/ADMM, without
    ever materializing ``A``.

    ``P``/``q``/``col_norm``/``b_max`` are exactly what the classic
    cvxopt/admm branches compute from a materialized ``A_rest`` (see
    :meth:`NNLS.solve`); here they come from
    :meth:`NNLS.construct_gram_and_rhs_blockwise` instead, one row block at
    a time. ``G``/``v``/``b_sq_rest`` are the RAW (pre column-scaling)
    accumulator outputs, kept alongside ``P``/``q`` so chi2 can be read off
    the quadratic form ``w'Gw - 2 w'v + ||b||^2`` after solving, instead of
    a second pass over ``A``. ``A_mass``/``b_mass`` is the small
    ``(n_intrinsic + n_apertures, n_orbs)`` mass-constraint block, which
    IS kept materialized (it is orders of magnitude smaller than the
    kinematic rows) purely so ``chi2_kin = chi2_rest - chi2_mass`` can be
    split out without a second ``n_orbs x n_orbs`` Gram matrix."""

    P: np.ndarray  # (n_orbs, n_orbs) unit-L2-column-scaled Gram matrix
    q: np.ndarray  # (n_orbs,) unit-L2-column-scaled cross term
    col_norm: np.ndarray  # (n_orbs,) == np.linalg.norm(A_rest, axis=0)
    b_max: float
    G: np.ndarray  # (n_orbs, n_orbs) raw Gram matrix, A_rest^T A_rest
    v: np.ndarray  # (n_orbs,) raw cross term, A_rest^T b_rest
    b_sq_rest: float  # ||b_rest||^2, rest = all rows except row 0
    A_mass: np.ndarray  # (n_intrinsic+n_apertures, n_orbs), econ-divided
    b_mass: np.ndarray  # (n_intrinsic+n_apertures,)
    row0_vec: np.ndarray  # (n_orbs,) == A[0], i.e. ones/econ[0]
    b0: float  # rhs[0] = total_mass/total_mass_error
    # {accumulator tag: sum of squared residuals}, only from a chi2_w build
    chi2_by_tag: dict = None
    # working-set build: P is over those orbits only; the full P's mean diagonal (ridge scale)
    p_diag_mean: float = None


#: Uniform floor mixed into the re-expansion reference of the PM Laplace statistic: h0 =
#: (1 - floor) h / sum(h) + floor / K. 1e-3 keeps every star's probability positive while biasing the fitted
#: dispersion by <= 0.02 km/s on HST-like mocks (C1d); 0.01 biased it by -0.03.
LAPLACE_REEXPAND_FLOOR = 1e-3


def laplace_reexpand_mix(
    h: Float[np.ndarray, "a k"], floor: float = LAPLACE_REEXPAND_FLOOR
) -> Float[np.ndarray, "a k"]:
    """Rows of ``h`` normalised to unit sum and mixed with a uniform ``floor`` (fraction of the mass)."""
    h = np.asarray(h, dtype=float)
    return (1.0 - floor) * h / h.sum(axis=1, keepdims=True) + floor / h.shape[1]


#: Multiple of the working epsilon used as the per-row round-off floor for
#: the KKT diagnostics. The textbook backward-error bound on a computed
#: residual row is ~n*eps*(|A_i|.|w| + |b_i|); n*eps would be far too
#: permissive at n = 371212, so a fixed modest multiple is used instead - it
#: only has to separate "identically zero to working precision" from "small
#: but real", which are many orders apart in practice.
_KKT_NOISE_EPS_FACTOR = 32.0


def _residual_is_all_noise(resid, row_scale, eps):
    """True when EVERY residual entry sits at its own round-off floor.

    The exact-fit case that the KKT ratio has to guard is 0/0: both the
    violation and the Cauchy-Schwarz denominator vanish. Testing the
    residual for exact zeros only catches it when the arithmetic happens to
    land on 0.0 - an exactly-fitting solution whose r0 rounds to -1.1e-16
    slips through and the ratio of two noise quantities is reported as a
    real number (0.285 in dev_tests/test_surrogate_chi2_kkt.py).

    Comparing ||resid|| against ||b|| instead does NOT work here: the
    total-mass row carries A[0, :] = 1e8, so ||b|| is ~1e8 and any genuine
    residual below ~1e-4 would be mistaken for an exact fit. The floor has
    to be per row, against the magnitudes that formed THAT row.

    Parameters
    ----------
    resid : array (n_rows,)
    row_scale : array (n_rows,)
        Per-row magnitude scale, ``|A_i| . |w| + |b_i|`` (or an upper bound).
    eps : float
        Epsilon of the precision the residual was computed in - float32 when
        the matrix is float32, whose round-off is ~1e-7 relative, not 1e-16.
    """
    floor = _KKT_NOISE_EPS_FACTOR * eps * np.asarray(row_scale, dtype=np.float64)
    return bool(np.all(np.abs(np.asarray(resid, dtype=np.float64)) <= floor))


def _nan_weights_after_solver_error(exc, orblib, solver_name, logger):
    """Report a caught solver exception in full and return nan weights.

    These handlers exist so that a MemoryError while assembling A or forming
    P marks ONE model nan instead of aborting the grid. They catch
    ``Exception`` though, so an ordinary bug is swallowed by the same path -
    and logging only ``str(e)`` threw away the type and the traceback, which
    turned a plain AttributeError into an unattributable "solver error
    occured: 'NoneType' object has no attribute 'ndim'". Log the class and
    the full traceback so a bug is recognisable as a bug.

    ``orblib.n_orbs`` is only set once the library has been read. If the
    failure happened before that, there is no way to size the nan array -
    and that also means this cannot be the allocation failure the handler is
    for, so re-raise rather than crash with a confusing secondary
    AttributeError.
    """
    n_orbs = getattr(orblib, "n_orbs", None)
    kind = type(exc).__name__
    expected = isinstance(exc, MemoryError)
    ml = orblib.parset["ml"] if getattr(orblib, "parset", None) else "?"
    if n_orbs is None:
        logger.error(
            f"Orblib {orblib.mod_dir}, ml={ml}: {solver_name} raised {kind}: "
            f"{exc} - and orblib.n_orbs is not set, so the failure predates "
            "the orbit-library read and cannot be an allocation failure of "
            "the solve. Re-raising rather than marking the model nan.",
            exc_info=True,
        )
        raise exc
    logger.warning(
        f"Orblib {orblib.mod_dir}, ml={ml}: {solver_name} error occured: "
        f"{kind}: {exc}. All weights and chi2 set to nan."
        + (
            ""
            if expected
            else " NOTE: this is not a MemoryError, i.e. not the allocation "
            "failure this handler exists for - treat it as a bug, not as a "
            "model that merely failed to converge."
        ),
        exc_info=True,
    )
    return np.full(n_orbs, np.nan)


def _apply_diagonal_ridge(P, lam, scale=None):
    """``P += lam * mean(diag(P))`` IN PLACE - Vasiliev Eq. 7's diagonal
    regularisation, dimensionless in lam so one value transfers across p.

    Returns the ABSOLUTE shift added per diagonal entry; callers that later
    recover quadratic forms from an ADMM Cholesky factor must pass it as
    ``gram_quadratic_form``'s ``extra_shift``, or the bookkeeping
    double-counts the ridge (pinned in dev_tests/test_admm_free_p.py). A
    no-op at lam <= 0 (returns 0.0, P untouched)."""
    if lam <= 0.0:
        return 0.0
    p = P.shape[0]
    if scale is None:  # a working-set P passes the full P's mean diagonal
        scale = float(np.trace(P)) / p
    P.flat[:: p + 1] += lam * scale
    return lam * scale


class GramProfiler:
    """Opt-in per-phase wall/RSS profiler for the blockwise Gram build.

    Enabled by setting ``DYNAMITE_GRAM_PROFILE`` to a writable path, where a
    JSON report is written when the build finishes. When the variable is
    unset every call costs one ``if`` on a ``None``, so this can live in the
    hot path permanently instead of being patched in and out for each
    measurement -- which is what makes successive optimizations comparable
    to each other rather than to a differently-instrumented baseline.

    Phases nest by name only (``"set3/kin_block"``); no stack is kept, so a
    phase that raises simply records the time up to the exception.
    """

    def __init__(self, path):
        self.path = path
        self.phases = []  # ordered: (name, seconds, rss_delta_gib)
        self.t_start = time.perf_counter()

    @staticmethod
    def rss_gib(field="VmRSS"):
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(field):
                    return int(line.split()[1]) / 1024**2
        return float("nan")

    @contextlib.contextmanager
    def phase(self, name):
        r0 = self.rss_gib()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.phases.append(
                {
                    "name": name,
                    "seconds": time.perf_counter() - t0,
                    "rss_start_gib": r0,
                    "rss_end_gib": self.rss_gib(),
                    "hwm_gib": self.rss_gib("VmHWM"),
                }
            )
            # flush after every phase: at ~40 minutes per build, a run that
            # dies at set 3 must still report what sets 0-2 cost
            self._flush()

    def note(self, _phase_name, **fields):
        """Record a non-timed fact (a block shape, a dtype) in sequence.

        The parameter is underscore-prefixed so a recorded field may itself
        be called ``name`` -- a kinematic set's name is exactly the sort of
        thing worth recording, and the obvious spelling silently collided.
        """
        self.phases.append(dict(name=_phase_name, **fields))

    def _flush(self):
        try:
            with open(self.path, "w") as fh:
                json.dump(
                    {
                        "complete": False,
                        "total_seconds": time.perf_counter() - self.t_start,
                        "peak_rss_gib": self.rss_gib("VmHWM"),
                        "phases": self.phases,
                    },
                    fh,
                    indent=2,
                )
        except OSError:
            pass  # profiling must never be what breaks a production build

    def write(self, logger=None):
        total = time.perf_counter() - self.t_start
        report = {
            "complete": True,
            "total_seconds": total,
            "peak_rss_gib": self.rss_gib("VmHWM"),
            "phases": self.phases,
        }
        with open(self.path, "w") as fh:
            json.dump(report, fh, indent=2)
        if logger is not None:
            timed = [p for p in self.phases if "seconds" in p]
            timed.sort(key=lambda p: -p["seconds"])
            logger.info(
                "gram profile: total=%.1fs peak=%.1fGiB; slowest: %s",
                total,
                report["peak_rss_gib"],
                ", ".join(f"{p['name']}={p['seconds']:.1f}s" for p in timed[:6]),
            )
        return report



def _feed_kin_chunks(  # noqa: PLR0913  # signature frozen (behaviour-preserving lint pass)
    ws: Any,
    acc: "NormalEquationAccumulator",
    src: Float[np.ndarray, "o r"],
    econ_kin_i: Float[np.ndarray, " r"],
    b_kin_i: Float[np.ndarray, " r"],
    row_lo: int,
    prof: Any = None,
    si: Any = None,
) -> None:
    """Feed one kinematic set (or aperture group) ``src`` of shape
    ``(n_orbs, n_set_rows)`` to ``acc`` in ``gram_chunk_rows`` slices.

    A 4D ``src`` is a ProperMotions ``orb_kins`` (n_orbs, n_ap, nvx, nvy), rows in its
    reshape order. When it is the moveaxis view of a C-ordered (n_orbs, nvx, nvy, n_ap)
    array the C pack reads it in place (no strided copy, R1); otherwise it is reshaped.
    """
    n_orbs = src.shape[0]
    n_set_rows = src.size // n_orbs
    step = ws.gram_chunk_rows or n_set_rows
    use_c_pack = (
        _fast_orblib.available()
        and src.dtype in (np.float32, np.float64)
        and getattr(ws, "gram_active_cols", True)
        and not np.any(econ_kin_i == 0)
    )
    base = np.moveaxis(src, 1, 3) if src.ndim == 4 else src  # noqa: PLR2004  # (n_orbs, n_ap, nvx, nvy)
    if use_c_pack and base.flags["C_CONTIGUOUS"] and not src.flags["C_CONTIGUOUS"]:
        src, pack_fn = base, _fast_orblib.pack_kin_block_strided
    else:
        src = src.reshape(n_orbs, -1)  # a view if contiguous, else the full copy (the path before R1)
        use_c_pack = use_c_pack and src.flags["C_CONTIGUOUS"]
        pack_fn = (
            _fast_orblib.pack_kin_block_and_nnz_f32
            if src.dtype == np.float32
            else _fast_orblib.pack_kin_block_and_nnz_f64
        )
    block_bufs = {}
    for r0 in range(0, n_set_rows, step):
        r1 = min(r0 + step, n_set_rows)
        m = r1 - r0
        kin_block = block_bufs.get(m)
        if kin_block is None:
            kin_block = block_bufs[m] = np.empty(
                (m, n_orbs),
                dtype=np.float64,
                order="C" if use_c_pack else "F",
            )
        if use_c_pack:
            with _maybe_phase(prof, f"set{si}/kin_pack" if si is not None else "kin_pack"):
                rnnz_b = pack_fn(src, r0, m, econ_kin_i[r0:r1], kin_block)
            acc.add(kin_block, b_kin_i[r0:r1], row_nnz=rnnz_b)
        else:
            with _maybe_phase(prof, f"set{si}/kin_block_astype" if si is not None else "kin_block_astype"):
                np.copyto(kin_block, src[:, r0:r1].T)
            with _maybe_phase(prof, f"set{si}/kin_econ_divide" if si is not None else "kin_econ_divide"):
                ws._econ_divide_block(kin_block, econ_kin_i[r0:r1], row_offset=row_lo + r0)  # noqa: SLF001  # NNLS-private helper, as written
            acc.add(kin_block, b_kin_i[r0:r1])
    block_bufs.clear()

def _make_gram_profiler():
    """Return a :class:`GramProfiler` if ``DYNAMITE_GRAM_PROFILE`` names an
    output path, else ``None``."""
    path = os.environ.get("DYNAMITE_GRAM_PROFILE")
    return GramProfiler(os.path.abspath(path)) if path else None


@contextlib.contextmanager
def _maybe_phase(prof, name):
    """``prof.phase(name)`` when profiling, a free no-op when not."""
    if prof is None:
        yield
    else:
        with prof.phase(name):
            yield


class NormalEquationAccumulator:
    """Blockwise accumulation of the cvxopt/ADMM normal equations, so the
    design matrix ``A`` never has to exist all at once.

    Feed it row blocks of ``A[1:]`` (each already divided by ITS OWN econ
    slice — see the ordering note in
    :meth:`NNLS.construct_gram_and_rhs_blockwise`) and the matching slice of
    ``b[1:]``. It accumulates the RAW Gram matrix and cross term

        G = A[1:]^T A[1:]        v = A[1:]^T b[1:]

    via one ``dsyrk`` rank-k update per block (no ``(n_orbs, n_orbs)``
    temporary — the update is done in place into the running ``G``), then
    on :meth:`finalize` the column norms fall out of the diagonal — no
    separate pass, and nothing is subtracted anywhere, which is exactly why
    this survives a column-norm spread of many decades without cancellation:

        col = sqrt(diag(G));  P = G / outer(col, col);  q = -v / (col * b_max)

    Adapted from the validated, self-tested design in
    ``PM_grid/_diag_09_blockwise/blockwise_normal_eq.py`` and
    ``WIRING.md`` (self-test there: col_norm median rel 1.94e-15 / max
    8.83e-15 vs a materialized computation; P max rel 1.78e-14; q max rel
    1.63e-14). This is a standalone copy — dynamite does not import
    anything from PM_grid — with one addition: ``b_sq_sum``, needed here to
    recover chi2 from the Gram form without a second pass over ``A``.
    """

    # column block width for the finalize() mirror; bounds the transpose
    # temporary to n_orbs * _MIRROR_BLOCK elements
    _MIRROR_BLOCK = 4096

    def __init__(  # noqa: PLR0913  # signature frozen (behaviour-preserving lint pass)
        self,
        n_orbs: int,
        dtype: DTypeLike = np.float64,
        profiler: Any = None,
        rhs_only: bool = False,  # noqa: FBT001, FBT002  # signature frozen
        chi2_w: np.ndarray | None = None,
        cols: np.ndarray | None = None,
        active_cols: bool = True,  # noqa: FBT001, FBT002  # signature frozen
        syrk_dtype: DTypeLike = np.float64,
    ) -> None:
        self.n_orbs = n_orbs
        self.dtype = dtype
        # set by construct_gram_and_rhs_blockwise so the dsyrk and the
        # cross-term matvec can be timed apart from block construction
        self.profiler = profiler
        self.tag = ""
        # rhs_only: no Gram matrix (G stays None), only v / b sums; used to
        # rebuild the right-hand side against a P that is kept fixed.
        # chi2_w: also sum (A w - b)^2 per tag into self.chi2.
        # skip_zero_blocks: an all-zero A block adds nothing to G or v, so
        # skip its dsyrk (a relative PM set's pass-0 rows, see NNLS).
        self.rhs_only = rhs_only
        self.chi2_w = chi2_w
        self.chi2 = {}
        self.skip_zero_blocks = False
        # drop_zero_rows (pm_laplace_rowspace_kappa): all-zero rows add nothing
        # to G, v or |b|^2 but dense dsyrk still pays for them; drop them first.
        # rows_used counts the rows that reached the update (profiling).
        self.drop_zero_rows = False
        self.active_cols = bool(active_cols)
        self.syrk_dtype = np.float32 if syrk_dtype in (np.float32, "float32") else np.float64
        self.rows_used = 0
        # diag_carry: per-orbit Gram diagonal of rows deliberately left out
        # (row-space Laplace rows); added to diag(G) for the column scaling only.
        self.diag_carry = None
        # cols (working set, NNLS._lap_working_set): G only over these orbits; the
        # column scaling still comes from every orbit's diagonal (diag_full), and
        # p_diag_mean (set by finalize) is the full P's mean diagonal for the ridge
        self.cols = None if cols is None else np.asarray(cols)
        self.diag_full = None if cols is None else np.zeros(n_orbs)
        self.p_diag_mean = None
        # relative PM vp mode (NNLS._solve_relative): grad_w -> g = A'(A w - b)
        # over all rows; line = (w0, dw) -> line_q = (r'r, r'A dw, |A dw|^2)
        # with r = A w0 - b, the exact chi2 along w0 + t dw at fixed rows
        self.grad_w, self.g = None, None
        self.line, self.line_q = None, np.zeros(3)
        # symmetric: only the upper triangle is filled until finalize()
        n_g = n_orbs if cols is None else self.cols.size
        self.G = None if rhs_only else np.zeros((n_g, n_g), dtype=dtype, order="F")
        self.v = np.zeros(n_orbs, dtype=np.float64)
        self.b_sq_sum = 0.0
        self.b_max = 0.0
        self._g_sub_buf = None

    def _get_g_sub(self, k: int, dtype: DTypeLike) -> np.ndarray:
        need = int(k) * int(k)
        buf = self._g_sub_buf
        if buf is None or buf.dtype != dtype or buf.size < need:
            buf = np.empty(need, dtype=dtype)
            self._g_sub_buf = buf
        return buf[:need].reshape((k, k), order="F")

    def add(  # noqa: C901, PLR0912, PLR0915  # shortcut: numerical kernel, refactor after regression harness exists
        self, A_block: Float[np.ndarray, "r o"], b_block: Float[np.ndarray, " r"], row_nnz: np.ndarray | None = None
    ) -> None:
        """``A_block``: ``(rows, n_orbs)``, already divided by its own econ
        rows. ``b_block``: ``(rows,)``, likewise."""
        A_block = np.asarray(A_block, dtype=self.dtype)
        assert A_block.shape[1] == self.n_orbs, A_block.shape
        b_block = np.asarray(b_block, dtype=np.float64)
        # zero rows are dropped from the dsyrk only: every other term (v, |b|^2, b_max,
        # chi2 / gradient / line residuals) is computed on the whole block, where a
        # zero-A row contributes exactly its b
        rows = None
        if self.drop_zero_rows:
            keep = A_block.any(axis=1)
            if not keep.all():
                rows = np.flatnonzero(keep)
        n_used = A_block.shape[0] if rows is None else rows.size
        self.rows_used += n_used
        prof = self.profiler
        if self.chi2_w is not None:
            r = A_block @ self.chi2_w - b_block
            self.chi2[self.tag] = self.chi2.get(self.tag, 0.0) + float(r @ r)
        if self.grad_w is not None:
            if self.g is None:
                self.g = np.zeros(self.n_orbs)
            self.g += A_block.T @ (A_block @ self.grad_w - b_block)
        if self.line is not None:
            r = A_block @ self.line[0] - b_block
            d = A_block @ self.line[1]
            self.line_q += (r @ r, r @ d, d @ d)
        if self.skip_zero_blocks and not A_block.any():
            self.b_sq_sum += float(np.dot(b_block, b_block))
            self.b_max = max(self.b_max, float(np.abs(b_block).max(initial=0.0)))
            return
        # Hybrid sparse/dense rank-k update: mathematically identical to full
        # dsyrk (exact float64 by default), with zero temporary G_sub buffer:
        #   - zero rows (nnz == 0): skipped
        #   - sparse rows (0 < nnz <= thresh): L2-resident Gustavson C kernel
        #   - dense rows (nnz > thresh): BLAS dsyrk/ssyrk (active-col if sparse)
        if not self.rhs_only and n_used:  # BLAS rejects k = 0
            if self.cols is not None:
                self.diag_full += np.einsum("ij,ij->j", A_block, A_block)
            A_g = _select_rows_cols(A_block, rows, self.cols)
            with _maybe_phase(prof, f"{self.tag}dsyrk"):
                n_g = self.G.shape[0]
                use_hybrid = (
                    self.active_cols
                    and _fast_orblib.available()
                    and self.G.dtype == np.float64
                    and self.G.flags["F_CONTIGUOUS"]
                    and n_g >= 512  # noqa: PLR2004  # tuned dense/sparse switch
                )
                if use_hybrid:
                    rnnz = (
                        row_nnz
                        if (row_nnz is not None and rows is None and self.cols is None)
                        else _fast_orblib.count_row_nnz(A_g)
                    )
                else:
                    rnnz = None
                if rnnz is not None:
                    sp_thresh = min(3500, max(256, n_g // 12)) if A_g.shape[0] >= 512 else 0  # noqa: PLR2004  # tuned dense/sparse switch
                    sp_rows = (
                        np.flatnonzero((rnnz > 0) & (rnnz <= sp_thresh))
                        if sp_thresh > 0
                        else np.empty(0, dtype=np.intp)
                    )
                    dn_rows = np.flatnonzero(rnnz > sp_thresh)
                    c_fast = A_g.flags["C_CONTIGUOUS"]
                    if sp_rows.size > 0:
                        if c_fast:
                            _fast_orblib.sparse_ata_upper_rows_f64(A_g, sp_rows, self.G)
                        else:
                            _fast_orblib.sparse_ata_upper_f64(A_g[sp_rows, :], self.G)
                    if dn_rows.size > 0:
                        if c_fast:
                            nz_c = _fast_orblib.active_cols_rows_f64(A_g, dn_rows)
                            if self.syrk_dtype == np.float32:
                                if nz_c.size > 0:
                                    A_sub = _fast_orblib.gather_rows_cols_c_to_c(A_g, dn_rows, nz_c, dtype=np.float32)
                                    G_sub = self._get_g_sub(nz_c.size, np.float32)
                                    G_sub = ssyrk(1.0, A_sub.T, beta=0.0, c=G_sub, trans=0, lower=0, overwrite_c=1)
                                    _fast_orblib.scatter_add_upper(self.G, G_sub, nz_c)
                                    del A_sub
                            elif nz_c.size > 0 and nz_c.size < int(0.60 * n_g):
                                A_sub = _fast_orblib.gather_rows_cols_c_to_c(A_g, dn_rows, nz_c, dtype=np.float64)
                                G_sub = self._get_g_sub(nz_c.size, np.float64)
                                G_sub = dsyrk(1.0, A_sub.T, beta=0.0, c=G_sub, trans=0, lower=0, overwrite_c=1)
                                _fast_orblib.scatter_add_upper(self.G, G_sub, nz_c)
                                del A_sub
                            elif nz_c.size > 0:
                                if dn_rows.size == A_g.shape[0]:
                                    self.G = dsyrk(1.0, A_g.T, beta=1.0, c=self.G, trans=0, lower=0, overwrite_c=1)
                                else:
                                    A_dn_c = _fast_orblib.gather_rows_c_f64(A_g, dn_rows)
                                    self.G = dsyrk(1.0, A_dn_c.T, beta=1.0, c=self.G, trans=0, lower=0, overwrite_c=1)
                                    del A_dn_c
                        else:
                            A_dn = A_g[dn_rows, :]
                            nz_c = np.flatnonzero(A_dn.any(axis=0))
                            if self.syrk_dtype == np.float32:
                                if nz_c.size > 0:
                                    A_sub = np.asfortranarray(A_dn[:, nz_c], dtype=np.float32)
                                    G_sub = ssyrk(1.0, A_sub, trans=1, lower=0)
                                    _fast_orblib.scatter_add_upper(self.G, G_sub, nz_c)
                                    del A_sub, G_sub
                            elif nz_c.size > 0 and nz_c.size < int(0.60 * n_g):
                                A_sub = np.asfortranarray(A_dn[:, nz_c], dtype=np.float64)
                                G_sub = self._get_g_sub(nz_c.size, np.float64)
                                G_sub = dsyrk(1.0, A_sub, beta=0.0, c=G_sub, trans=1, lower=0, overwrite_c=1)
                                _fast_orblib.scatter_add_upper(self.G, G_sub, nz_c)
                                del A_sub
                            elif nz_c.size > 0:
                                A_dn_f = np.asfortranarray(A_dn, dtype=np.float64)
                                self.G = dsyrk(1.0, A_dn_f, beta=1.0, c=self.G, trans=1, lower=0, overwrite_c=1)
                                del A_dn_f
                else:
                    if not A_g.flags["F_CONTIGUOUS"]:
                        A_g = np.asfortranarray(A_g, dtype=self.G.dtype)
                    self.G = dsyrk(1.0, A_g, beta=1.0, c=self.G, trans=1, lower=0, overwrite_c=1)
        b_block = np.asarray(b_block, dtype=np.float64)
        with _maybe_phase(prof, f"{self.tag}cross_matvec"):
            self.v += A_block.T @ b_block
        self.b_sq_sum += float(np.dot(b_block, b_block))
        self.b_max = max(self.b_max, float(np.abs(b_block).max(initial=0.0)))

    def add_b_only(self, b: Float[np.ndarray, " r"]) -> None:
        """Rows whose orbit part is zero (``A w - b = -b``): only ``|b|^2``, ``b_max`` and the
        chi2 / line residuals; nothing for G, v or the gradient. As :meth:`add` on zero rows."""
        b = np.asarray(b, dtype=np.float64)
        bb = float(b @ b)
        self.b_sq_sum += bb
        self.b_max = max(self.b_max, float(np.abs(b).max(initial=0.0)))
        if self.chi2_w is not None:
            self.chi2[self.tag] = self.chi2.get(self.tag, 0.0) + bb
        if self.line is not None:
            self.line_q[0] += bb

    def add_diag_carry(self, c: Float[np.ndarray, " o"]) -> None:
        """Add ``c`` (n_orbs,) to the diagonal used for the column scaling only."""
        c = np.asarray(c, dtype=np.float64)
        self.diag_carry = c.copy() if self.diag_carry is None else self.diag_carry + c

    def add_linear(self, c: Float[np.ndarray, " o"]) -> None:
        """Add ``2 c'w`` to the objective (``c``: ``(n_orbs,)``, raw scale).

        ``|A w - b|^2 + 2 c'w = w'Gw - 2 (v - c)'w + |b|^2``, so only ``v``
        moves; every reader of ``v`` (P/q, the quadratic-form chi2) and the
        per-tag chi2 / vp gradient and line terms follow. Used by
        ``statistic: laplace`` sets (``NNLS._laplace_pm_block``).
        """
        c = np.asarray(c, dtype=np.float64)
        self.v -= c
        if self.chi2_w is not None:
            self.chi2[self.tag] = self.chi2.get(self.tag, 0.0) + 2.0 * float(c @ self.chi2_w)
        if self.grad_w is not None:
            if self.g is None:
                self.g = np.zeros(self.n_orbs)
            self.g += c
        if self.line is not None:
            self.line_q += (2.0 * float(c @ self.line[0]), float(c @ self.line[1]), 0.0)

    def finalize(self, in_place=False):
        """Return ``(P, q, col_norm, b_max)`` with unit-L2 column scaling.

        Mirrors ``self.G`` to a full symmetric matrix in place (only the
        upper triangle is filled by ``dsyrk``); ``self.G``/``self.v``/
        ``self.b_sq_sum`` remain available afterwards for a raw-scale chi2.

        ``in_place`` (free_p/ADMM only): normalize directly into ``self.G``'s
        buffer so P *aliases* G and the raw G is dropped -- there is never a
        second full (n_orbs, n_orbs) copy at the finalize peak (16 GiB at
        p=45000). Only safe when the caller keeps NO reference to raw G
        afterwards (the Cholesky-form chi2 path). ``self.G`` is None after;
        the non-free_p raw-G chi2 branch must keep calling with False.
        """
        # Mirror in blocks: np.triu_indices(n) would allocate n(n+1)/2 int64
        # pairs (16 GB at n_orbs=45000, on top of the 16 GB G) just to name
        # the entries. The block transpose copies the same values with a
        # bounded temporary.
        self._g_sub_buf = None
        n_g = self.G.shape[0]
        for i0 in range(0, n_g, self._MIRROR_BLOCK):
            i1 = min(i0 + self._MIRROR_BLOCK, n_g)
            self.G[i0:i1, :i0] = self.G[:i0, i0:i1].T
            blk = self.G[i0:i1, i0:i1]
            iu = np.triu_indices(i1 - i0)
            blk[(iu[1], iu[0])] = blk[iu]
        dg = np.abs(np.diag(self.G)) if self.cols is None else self.diag_full.copy()
        col = dg.copy() if self.cols is not None else dg
        if self.diag_carry is not None:
            col += self.diag_carry
        col = np.sqrt(col, out=col)
        col[col == 0] = 1.0  # null orbits: leave alone
        b_max = self.b_max if self.b_max > 0 else 1.0
        # Two broadcast divides, not G / np.outer(col, col): the outer
        # product would be a second full (n_orbs, n_orbs) temporary.
        q = -self.v / (col * b_max)
        cs = col
        if self.cols is not None:
            cs = col[self.cols]
            self.p_diag_mean = float(np.mean(dg / col ** 2))
        if in_place:
            self.G /= cs[:, None]
            self.G /= cs[None, :]
            P = self.G
            self.G = None  # buffer now IS P; raw G is gone
        else:
            P = self.G / cs[:, None]
            P /= cs[None, :]
        return P, q, col, b_max


def _aperture_major(orb: np.ndarray, chunk: int = 64) -> np.ndarray:
    """``(n_ap, n_orbs, *cells)`` with ``out[a] == orb[:, a]`` contiguous; ``orb`` is ``(n_orbs, n_ap, *cells)``.

    The PM reader's layout is (orbit, vx, vy, aperture), so ``orb[:, a]`` is a stride-n_ap
    gather, paid per aperture (s1b profile: 22% of a working-set build). One chunked
    transpose per group replaces it; an aperture-major view is returned as is.
    """
    out = np.moveaxis(orb, 1, 0)
    if out[0].flags.c_contiguous:
        return out
    slab = np.empty(out.shape, dtype=orb.dtype)
    for s in range(0, orb.shape[0], chunk):
        slab[:, s : s + chunk] = out[:, s : s + chunk]
    return slab


def _row_feeder(
    acc: "NormalEquationAccumulator", n_orbs: int, step: int
) -> tuple[Callable[[np.ndarray, np.ndarray], None], Callable[[], None]]:
    """``(put, flush)``: ``put(rows_T (n_orbs, r), b (r,))`` appends rows to a reused Fortran
    float64 buffer of ``step`` rows, handed to ``acc.add`` whenever it fills; ``flush()``
    hands over the rest."""
    buf = np.empty((step, n_orbs), dtype=np.float64, order="F")
    bbuf = np.empty(step)
    fill = [0]

    def flush() -> None:
        k = fill[0]
        if k:
            acc.add(buf if k == step else np.asfortranarray(buf[:k]), bbuf[:k])
            fill[0] = 0

    def put(rows_T: Float[np.ndarray, "o r"], b: Float[np.ndarray, " r"]) -> None:
        i, r = 0, rows_T.shape[1]
        while i < r:
            k = min(r - i, step - fill[0])
            buf[fill[0] : fill[0] + k] = rows_T[:, i : i + k].T
            bbuf[fill[0] : fill[0] + k] = b[i : i + k]
            fill[0] += k
            i += k
            if fill[0] == step:
                flush()

    return put, flush


def _select_rows_cols(A: np.ndarray, rows: np.ndarray | None, cols: np.ndarray | None) -> np.ndarray:
    """``A[rows][:, cols]`` (None = all) as a Fortran array, in one copy for a Fortran ``A``.

    ``A.T`` is then C-ordered, so the orbit subset is a gather of contiguous rows and
    the row subset a gather within them; the result's transpose is Fortran for dsyrk.
    (``np.asfortranarray(A[keep])`` and ``A[:, cols]`` each copied twice, single-threaded:
    ~45% of a working-set build's wall time in the s1b profile.)
    """
    if rows is None and cols is None:
        return A
    if not A.flags.f_contiguous:
        B = A if rows is None else A[rows]
        return np.asfortranarray(B if cols is None else B[:, cols])
    AT = A.T
    if rows is None:
        return AT[cols].T
    if cols is None:
        return AT[:, rows].T
    return AT[np.ix_(cols, rows)].T


def _kkt_gap_bounds(
    g: Float[np.ndarray, " o"],
    w: Float[np.ndarray, " o"],
    col: Float[np.ndarray, " o"],
    shift: float | Float[np.ndarray, " o"],
    M: float,
) -> tuple[float, float]:
    """Bounds on f(w) - f* for ``min f = |A w - b|^2 + 2c'w + shift sum (col_j w_j)^2, w >= 0, sum w = M``.

    ``g``: half-gradient without the ridge, ``g + shift w col^2`` with it; nu = its median over the support,
    gamma = that minus nu. Returns ``(gap_sc, gap_lin)``:
    - gap_sc (strong convexity, the ridge makes the Hessian >= 2 shift diag(col^2)): sum over orbits of
      r_j^2 / (col_j^2 shift), r = gamma on the support, min(gamma, 0) off it (a subgradient of f + the
      constraints; valid for any nu). inf without a ridge.
    - gap_lin: 2 M max(-gamma)_+ over the zero orbits (first order; loose, the whole mass on one orbit).
    """
    gr = g + shift * w * col**2
    act = w > 0
    gam = gr - float(np.median(gr[act]))
    gap_lin = 2.0 * M * max(0.0, -float(gam[~act].min(initial=0.0)))
    r = np.where(act, gam, np.minimum(gam, 0.0))
    sh = np.asarray(shift)
    if not np.all(sh > 0):
        gap_sc = np.inf
    elif sh.ndim:  # per-column ridge (ridge_mode)
        gap_sc = float(np.sum(r**2 / (col**2 * sh)))
    else:
        gap_sc = float(np.sum(r**2 / col**2) / shift)
    return gap_sc, gap_lin


def _chol_matvec(C: Float[np.ndarray, "p p"], x: Float[np.ndarray, " p"], rho: float) -> Float[np.ndarray, " p"]:
    """``P x`` from the lower factor C of P + rho I: C (C' x) - rho x (dtrmv only; C's other triangle is not C)."""
    return dtrmv(C, dtrmv(C, x, lower=1, trans=1), lower=1) - rho * x


def _potrs_upper(U: Float[np.ndarray, "k k"], b: Float[np.ndarray, " k"]) -> Float[np.ndarray, " k"]:
    return dpotrs(U, b.reshape(-1, 1), lower=0)[0].ravel()


def _solve_on_support(  # noqa: PLR0913  # the KKT system's pieces
    C: Float[np.ndarray, "p p"],
    d: Float[np.ndarray, " p"],
    S: np.ndarray,
    q: Float[np.ndarray, " p"],
    a: Float[np.ndarray, " p"],
    m: float,
    rho: float,
) -> tuple[np.ndarray, float] | None:
    """``min .5 x'Px + q'x, a'x = m`` over the orbits S, the others held at 0; None if P_SS is not PD.

    P_SS is gathered from the strict upper triangle of C, which ``dpotrf(lower=1)`` leaves
    holding P (ridge included, rho not), plus the saved diagonal ``d``. One step of iterative
    refinement against the full P (via the factor identity) cleans up the direct solve.
    """
    U = C.T[np.ix_(S, S)].T  # F view, U[i, j] = C[S_i, S_j]: upper triangle = P_SS
    np.fill_diagonal(U, d[S])
    U, info = dpotrf(U, lower=0, clean=0, overwrite_a=1)
    if info:
        return None
    aS, qS = a[S], q[S]
    y2 = _potrs_upper(U, aS)
    s = float(aS @ y2)
    y1 = _potrs_upper(U, qS)
    nu = -(m + float(aS @ y1)) / s
    xS = -(y1 + nu * y2)
    x = np.zeros(q.size)
    x[S] = xS
    r = _chol_matvec(C, x, rho)[S] + qS + nu * aS  # stationarity residual on S
    y3 = _potrs_upper(U, r)
    dnu = (float(aS @ xS) - m - float(aS @ y3)) / s
    return xS - (y3 + dnu * y2), nu + dnu


class _AdmmPolish:
    """Certified direct finish of :class:`AdmmNonNegSolver` (OSQP-style polishing, R3).

    Every ``every`` iterations the z-support is compared with the previous check. Once it has
    not changed, the equality-constrained QP on that support is solved directly
    (:func:`_solve_on_support`) inside a primal-dual active-set loop (at most ``max_rounds`` solves,
    Hintermueller, Ito & Kunisch 2002): each round keeps the orbits that came out > 0 and adds
    those held at 0 with a negative multiplier. The result is accepted only if the KKT
    gap of :func:`_kkt_gap_bounds`, in chi2 units, is <= ``tol``. The loop matters when the ridge
    is weak (ridge_mode pearson_kl_mrad: mean shift ~3e-5 against 0.03), where ADMM's support is
    still off by tens of orbits when it first looks stable. Mapping to its convention: w~ = a x (sum w~ = m),
    col~ = 1/a, half-gradient (P x - shift x + q) / a, shift = the ridge already in P; chi2 =
    ``chi2_scale`` * (x'Px + 2q'x) + const. A failed attempt leaves ADMM's (z, u) untouched,
    so the fallback is plain ADMM, bit for bit.
    """

    every = 10
    periodic = 250
    max_attempts = 60
    max_rounds = 60

    def __init__(
        self, C: np.ndarray, d: np.ndarray, q: np.ndarray, a: np.ndarray, m: float, rho: float, **kw: float
    ) -> None:
        self.C, self.d, self.q, self.a, self.m, self.rho = C, d, q, a, m, rho
        self.tol, self.scale, self.shift = kw["tol"], kw["chi2_scale"], kw["ridge_shift"]
        self.last: np.ndarray | None = None
        self.failed: np.ndarray | None = None
        self.attempts, self.rounds, self.max_support, self.gap = 0, 0, 0, np.inf

    def step(self, z: np.ndarray, it: int) -> tuple[np.ndarray, np.ndarray] | None:
        """(x, u) when support is stable (or at a periodic check) and certified, else None."""
        periodic_hit = it > 0 and it % self.periodic == 0
        if self.attempts >= self.max_attempts or (not periodic_hit and it % self.every):
            return None
        supp, last, self.last = z > 0, self.last, z > 0
        if not supp.any() or (not periodic_hit and (last is None or not np.array_equal(supp, last))):
            return None
        if self.failed is not None and np.array_equal(supp, self.failed):
            return None
        self.attempts += 1
        out = self._attempt(np.flatnonzero(supp), z)
        if out is None:
            self.failed = supp
        return out

    def _initial_pd_support(
        self, S: np.ndarray, z: np.ndarray | None
    ) -> tuple[np.ndarray, tuple[np.ndarray, float]] | None:
        """Solve on ``S``; if rank-deficient (collinear dust), backtrack by top-``z`` mass."""
        sol = _solve_on_support(self.C, self.d, S, self.q, self.a, self.m, self.rho)
        if sol is not None or z is None or S.size <= 1:
            return (S, sol) if sol is not None else None
        order = S[np.argsort(z[S])[::-1]]
        k = min(S.size // 2, 2000)
        while k >= 1:
            cand = np.sort(order[:k])
            sol = _solve_on_support(self.C, self.d, cand, self.q, self.a, self.m, self.rho)
            if sol is not None:
                return cand, sol
            k //= 2
        return None

    def _next_support(
        self, S: np.ndarray, S_keep: np.ndarray, lam: np.ndarray, seen: set[bytes]
    ) -> tuple[np.ndarray, tuple[np.ndarray, float]] | None:
        """Primal-dual support update with Cauchy-interlacing backtracking on non-PD bulk adds."""
        neg = np.flatnonzero(lam < 0)
        if neg.size > 1:
            neg = neg[np.argsort(lam[neg])]  # most negative multipliers first
        k = int(neg.size)
        while True:
            S_cand = np.union1d(S_keep, neg[:k]) if k > 0 else S_keep
            if S_cand.size and not np.array_equal(S_cand, S) and S_cand.tobytes() not in seen:
                sol = _solve_on_support(self.C, self.d, S_cand, self.q, self.a, self.m, self.rho)
                if sol is not None:
                    return S_cand, sol
            if k == 0:
                return None
            k = k // 2 if k > 1 else 0

    def _attempt(self, S: np.ndarray, z: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """Primal-dual active set from support S with Cauchy-backtracking on rank-deficient adds.

        Tries bulk-adding all ``lam < 0`` orbits first; if ``dpotrf`` fails on weak KL / near-collinear
        subsets, halves ``k -> k//2 -> ... -> 1 -> 0`` (at ``k=0``, ``S[xS > 0] <= S`` is a principal
        submatrix of the previous PD matrix and is guaranteed PD). Stops when certified, or returns None
        on cycling or after ``max_rounds``.
        """
        init = self._initial_pd_support(S, z)
        if init is None:
            return None
        S, sol = init
        seen: set[bytes] = set()
        for rd in range(self.max_rounds):
            if S.tobytes() in seen:
                return None
            seen.add(S.tobytes())
            self.rounds += 1
            self.max_support = max(self.max_support, S.size)
            xS, nu = sol
            x = np.zeros(self.q.size)
            x[S] = xS
            g = _chol_matvec(self.C, x, self.rho) + self.q  # P x + q, ridge included
            lam = g + nu * self.a  # multipliers of x >= 0; ADMM's scaled dual at the fixed point is -lam / rho
            lam[S] = 0.0
            if np.all(xS > 0):
                a = self.a
                gaps = _kkt_gap_bounds((g - self.shift * x) / a, a * x, 1.0 / a, self.shift, self.m)
                self.gap = self.scale * min(gaps)
                if self.gap <= self.tol:
                    return x, -lam / self.rho
            if rd + 1 >= self.max_rounds:
                return None
            nxt = self._next_support(S, S[xS > 0], lam, seen)
            if nxt is None:
                return None
            S, sol = nxt
        return None


def _ridge_kl_settings(settings: dict[str, Any], ridge_lambda: float, solver: str) -> dict[str, Any] | None:
    """Validated ``ridge_mode`` settings, None when off (the default).

    Only ``pearson_kl_mrad`` exists: chi2 + lambda * sum_j w_j^2 / p_j, the quadratic (Pearson) KL to
    the luminous prior, p_j = total_mass * M_rad(shell of j) / (orbits per shell), M_rad from the
    model's ``datfil/mass_radmass.ecsv`` floored at ``ridge_kl_prior_floor`` (port of audit_reg.py).
    """
    mode = settings.get("ridge_mode")
    if mode is None:
        return None
    if mode != "pearson_kl_mrad":
        msg = f"weight_solver_settings.ridge_mode={mode!r}: only 'pearson_kl_mrad' is implemented"
        raise ValueError(msg)
    if ridge_lambda > 0:
        msg = "ridge_mode replaces ridge_lambda: set one of them, not both"
        raise ValueError(msg)
    if solver not in ("admm", "cvxopt", "mf_wseqp", "wseqp"):
        msg = f"ridge_mode needs nnls_solver admm or cvxopt (or mf_wseqp/wseqp), not {solver!r}"
        raise ValueError(msg)
    prior = settings.get("ridge_kl_prior", "mass_radmass")
    if prior != "mass_radmass":
        msg = f"weight_solver_settings.ridge_kl_prior={prior!r}: only 'mass_radmass' is implemented"
        raise ValueError(msg)
    lam = float(settings["ridge_kl_lambda"])  # required; a TODO sentinel fails here
    floor = float(settings.get("ridge_kl_prior_floor", 1e-5))
    if not (lam > 0 and floor > 0):
        msg = f"ridge_kl_lambda ({lam}) and ridge_kl_prior_floor ({floor}) must be > 0"
        raise ValueError(msg)
    return {"lambda": lam, "floor": floor}


def _intrinsic_mass_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Validated ``intrinsic_mass_mode`` settings (``'legacy'`` default or ``'shell_plus_outer_polar'``)."""
    mode = str(settings.get("intrinsic_mass_mode", "legacy"))
    if mode not in ("legacy", "shell_plus_outer_polar"):
        msg = f"Unknown intrinsic_mass_mode: {mode!r}; expected 'legacy' or 'shell_plus_outer_polar'"
        raise ValueError(msg)
    core_r = float(settings.get("intrinsic_core_r_arcsec", 15.0))
    polar_floor = float(settings.get("intrinsic_polar_floor_rel", 0.02))
    small_thresh = float(settings.get("intrinsic_small_shell_thresh", 1.0e-6))
    small_rel = float(settings.get("intrinsic_small_shell_rel_err", 0.02))
    raw_sh = settings.get("intrinsic_shell_rel_err")
    sh_err = float(raw_sh) if raw_sh is not None else None
    if core_r < 0.0 or polar_floor < 0.0 or small_thresh < 0.0 or small_rel <= 0.0:
        msg = "intrinsic_* bounds violated (core_r/polar_floor/small_thresh >= 0, small_rel > 0)"
        raise ValueError(msg)
    if sh_err is not None and sh_err <= 0.0:
        msg = f"intrinsic_shell_rel_err must be > 0, got {sh_err}"
        raise ValueError(msg)
    return {
        "mode": mode,
        "core_r": core_r,
        "polar_floor_rel": polar_floor,
        "small_shell_thresh": small_thresh,
        "small_shell_rel_err": small_rel,
        "shell_rel_err": sh_err,
    }


def _mrad_orbit_prior(m_rad: Float[np.ndarray, " e"], n_ang: int, floor: float) -> Float[np.ndarray, " o"]:
    """Per-orbit prior (sum 1) from shell masses: tubes (2 n_ang per shell, +/-L) then boxes (n_ang).

    As audit_reg.py / ab_gram_study.build_shell_prior_weights, including their outermost-shell cap
    m_rad[-1] >= 0.01 (kept so audit_reg's lambda transfers unchanged).
    """
    m = np.array(m_rad, dtype=np.float64)
    m[-1] = max(m[-1], 0.01)
    m = np.maximum(m, floor)
    per_orbit = m / m.sum() / (3.0 * n_ang)
    return np.concatenate([np.repeat(per_orbit, 2 * n_ang), np.repeat(per_orbit, n_ang)])


def _admm_info(solver: Any) -> dict[str, Any]:
    """ADMM outcome for the weight file's meta, so convergence is on record even with logging off."""
    info = {
        "admm_status": str(solver.status),
        "admm_converged": bool(solver.success),
        "admm_iterations": int(solver.iterations),
        "admm_r_pri": float(solver.r_pri),
        "admm_r_dual": float(solver.r_dual),
    }
    if getattr(solver, "polish_enabled", False):  # keys only when on: the meta is unchanged otherwise
        info["admm_polished"] = bool(solver.polished)
        info["admm_polish_gap"] = float(solver.polish_gap)
        info["admm_polish_attempts"] = int(solver.polish_attempts)
    return info


def _lap_rowspace_kappa(solver: Any) -> float | None:
    """``pm_laplace_rowspace_kappa`` (None = off, the default): row-space Laplace
    rows for ProperMotions sets, eigen-directions of V'FV + delta I below
    kappa * delta dropped (veldist docs/laplace-solve-speedup-analysis.md, A)."""
    k = (getattr(solver, "settings", None) or {}).get("pm_laplace_rowspace_kappa")
    return None if k is None else float(k)


def _downcast_orblib(orblib, dtype):
    """Downcast the retained orbit-library data to ``dtype``, in place.

    This is most of the resident memory of a solve, not the matrix itself.
    No-op unless ``dtype`` is float32. ``None`` entries are tolerated so the
    streamed path can call it per set as each one arrives; ``copy=False``
    makes re-converting an already-downcast set free.
    """
    if dtype != np.float32:
        return
    for hist in orblib.vel_histograms:
        if hist is not None:
            hist.y = hist.y.astype(np.float32, copy=False)
    intrinsic = getattr(orblib, "intrinsic_masses", None)
    if intrinsic is not None:
        orblib.intrinsic_masses = intrinsic.astype(np.float32, copy=False)
    projected = getattr(orblib, "projected_masses", None)
    if projected is not None:
        orblib.projected_masses = [
            p.astype(np.float32, copy=False) if p is not None else None
            for p in projected
        ]


def _contiguate_orb_kins_and_release_hist(orblib, si, orb_kins, stream_reads):
    """O6a/O6b: hand the dsyrk chunk loop a C-contiguous block without ever
    holding three full-set copies at once.

    ``transform_orblib_to_observables`` returns a non-C-contiguous
    ``moveaxis``/``swapaxes`` view, so a bare
    ``orb_kins.reshape(n_orbs, -1)`` copies the whole set (124.8 GiB at
    omega Cen) on top of the already-resident histogram and its rebinned
    transform. This instead makes one C-contiguous copy and releases the
    now-dead histogram around it:

    - rebinned path (``orb_kins`` shares nothing with the histogram): the
      histogram is input only, so it is released BEFORE the copy -- the
      transient never exceeds today's prepare-end level (hist + rebinned).
    - no-rebin path (``orb_kins`` views the histogram): the copy comes
      first (it needs the buffer), then the histogram is released.

    Either way the chunk loop afterwards runs on histogram-free,
    C-contiguous input, and its ``reshape`` is a view. In non-streamed
    mode the orbit library is left intact for later reuse.

    Caller contract: the caller must have dropped its OWN reference to
    the histogram object (``del orb_veldist``) before calling this in the
    rebinned case -- otherwise that reference alone keeps the buffer alive
    through the copy below. Pinned by
    test_hist_buffer_dead_during_contiguity_copy.
    """
    hist = orblib.vel_histograms[si]
    shares = hist is not None and np.shares_memory(orb_kins, hist.y)
    if stream_reads and not shares:
        orblib.vel_histograms[si] = None
        # Drop the wrapper too, BEFORE the copy below: this local alone
        # would keep the 124.8 GiB buffer alive through ascontiguousarray
        # (same trap as the caller's orb_veldist -- see contract above).
        # Shares branch needs no del: the list entry keeps the buffer alive
        # through the copy there, and is cleared right after.
        del hist
    orb_kins = np.ascontiguousarray(orb_kins)
    if stream_reads and shares:
        orblib.vel_histograms[si] = None
    return orb_kins


def _scale_columns(X, b_rest, dtype):
    """Unit-L2 scale ``X``'s columns in place; returns ``(col_norm, y)``.

    Shared by both augmented-matrix builders (`_build_augmented_X` from an
    existing A, `construct_adelie_matrix_and_rhs` from the orbit library) so
    they cannot drift. Zero columns are left unscaled.
    """
    col_norm = np.linalg.norm(X, axis=0)
    col_norm[col_norm == 0] = 1.0
    X /= col_norm
    y = np.concatenate([[0.0], b_rest]).astype(dtype)
    return col_norm, y


def _matvec_f64(M, v, transpose=False, block=8192, absolute=False):
    """``M @ v`` (or ``M.T @ v``) accumulated in float64 without promoting M.

    NumPy would upcast the WHOLE of a float32 ``M`` to run a mixed-dtype
    gemv against a float64 ``v`` — a second, doubled copy of the matrix
    (~62 GiB for omega Cen's augmented X), on the one path whose purpose is
    never materializing a matrix that size. Promoting one row block at a
    time does the same float64 arithmetic with a bounded temporary.

    Kept exact for the float64 case by short-circuiting to a plain gemv.

    ``absolute=True`` computes ``|M| @ v`` instead, taking the absolute value
    of each promoted block rather than of M as a whole - for the same reason:
    ``np.abs(M)`` would be another full-size array. Used for the per-row
    round-off floor in the KKT diagnostics.
    """
    v = np.asarray(v, dtype=np.float64)
    if M.dtype == np.float64 and not absolute:
        return (M.T @ v) if transpose else (M @ v)
    n_rows = M.shape[0]
    if transpose:
        out = np.zeros(M.shape[1], dtype=np.float64)
        for i0 in range(0, n_rows, block):
            i1 = min(i0 + block, n_rows)
            blk = M[i0:i1, :].astype(np.float64)
            if absolute:
                np.abs(blk, out=blk)
            out += blk.T @ v[i0:i1]
            # release before the next astype allocates: a live `blk` would
            # otherwise keep two promoted blocks resident at once
            del blk
        return out
    out = np.empty(n_rows, dtype=np.float64)
    for i0 in range(0, n_rows, block):
        i1 = min(i0 + block, n_rows)
        blk = M[i0:i1, :].astype(np.float64)
        if absolute:
            np.abs(blk, out=blk)
        out[i0:i1] = blk @ v
        del blk  # see the transpose branch above
    return out


def chi2_vector_from_residuals(resid_full, row0_sq):
    """Per-row squared residuals of ``A @ w - b`` without materializing A.

    ``resid_full`` holds rows 1..n of that residual (from adelie's
    ``state.resid``, which is exactly the plain residual on rows 1.. because
    ``y[1:] == b_rest``); the total-mass row's contribution arrives separately
    as ``row0_sq = (A[0] @ w - b[0])**2`` because X replaces that row with the
    ALM penalty row. Index 0 of the result is ``row0_sq`` itself, keeping the
    indexing of the A-based chi2_vector (chi2_kin slices
    ``[n_mass_constraints:]``).

    Algebraically identical to ``(A @ w - b)**2``; differs only in rounding,
    since the gemv over A is replaced by the solver's accumulated residual.
    """
    resid_full = np.asarray(resid_full, dtype=np.float64).ravel()
    return np.concatenate(([row0_sq], resid_full[1:] ** 2))


class WeightSolver(object):
    """Generic WeightSolver class

    Specific implementations are defined as sub-classes. Each one should
    have a main method `solve`

    Parameters
    ----------
    config : a ``dyn.config_reader.Configuration`` object
    model : a ``dyn.model.Model`` object
    CRcut : Bool, default False
        whether to use the `CRcut` solution for the counter-rotating orbit
        problem. See Zhu et al. 2018 for more. If `CRcut` is given in the
        configuration file's weight solver settings (which is normally the
        case), this parameter is ignored.

    """

    def __init__(self, config, model, CRcut=False):
        self.logger = logging.getLogger(f"{__name__}.{__class__.__name__}")
        self.config = config
        self.system = config.system
        self.settings = config.settings.weight_solver_settings
        self.model = model
        self.direc_with_ml = model.directory
        self.direc_no_ml = model.directory_noml
        if "CRcut" in self.settings.keys():
            CRcut = self.settings["CRcut"]
        self.CRcut = CRcut
        self.weight_file = f"{self.direc_with_ml}{constants.weight_file}"

    def solve(self, orblib, ignore_existing_weights=False):
        """Template solve method

        Specific implementations should override this.

        Parameters
        ----------
        orblib : dyn.OrbitLibrary object
        ignore_existing_weights : bool
            If True, do not check for already existing weights and solve again.
            Default is False.

        Returns
        -------
        weights : array
            orbit weights
        chi2_all : float
            a total chi2 value
        chi2_kin : float
            a chi2 value purely for kinematics
        chi2_kinmap : float
            directly calculates the chi2 from the kinematic maps
        """
        self.logger.info(f"Using WeightSolver: {__class__.__name__}")
        # ...
        # calculate orbit weights, and model chi2 values here
        # ...
        weights = 0.0
        chi2_tot = 0.0
        chi2_kin = 0.0
        chi2_kinmap = 0.0
        # ...
        return weights, chi2_tot, chi2_kin, chi2_kinmap

    def chi2_kinmap(self, weights, orblib=None):
        """
        Returns the chi2 directly calculated from the gh kinematic maps.

        For each kinematic set, the following applies: If number_GH in the
        weight_solver_settings is smaller than the number of GH coefficients
        in the data file, only number_GH coefficients will be considered.
        If number_GH is greater than the number of GH coefficients in the
        data file, only the coefficients in the data file will be considered.

        Does only work with Gauss Hermite kinematics.

        Parameters
        ----------
        weights : ``numpy.array`` like
            The model's orbital weights.
        orblib : ``dyn.orblib.OrbitLibrary``, optional
            An orbit library whose velocity histograms are UNMUTATED (see the
            note in the code below). Pass one to avoid re-reading the library
            from disk, which dominates the cost of this method. Default is
            None, i.e. read a fresh library.

        Returns
        -------
        chi2_kinmap : float
            chi2 directly calculated from the kinematic maps: sum of
            squared residuals of V, sigma, and GH coefficients from h_3 to h_N

        """
        stars = self.system.get_unique_triaxial_visible_component()
        if any(k.type != "GaussHermite" for k in stars.kinematic_data):
            self.logger.info(
                "All kinematics must be 'GaussHermite' for kinmapchi2. Value set to nan."
            )
            return float("nan")  # #######################################
        number_gh = self.settings["number_GH"]
        chi2_kinmap = 0.0
        # NOTE: the orbit library used here must have UNMUTATED velocity
        # histograms. construct_nnls_matrix_and_rhs zeroes the first and last
        # velocity bin of each 1D histogram in place, to mimic
        # `triaxnnls_CRcut.f90`; reusing a library still in that state changes
        # chi2_kinmap's value (measured: ~7% off, with weights, chi2_tot and
        # chi2_kin all identical, which is exactly the kind of discrepancy
        # nobody would trace back to here).
        # construct_nnls_matrix_and_rhs restores those two edge slices before
        # returning, so a caller that has already built the NNLS matrix can
        # hand us that same library instead of paying for a second full
        # read - the read is the single most expensive step in a model.
        if orblib is None:
            orblib = self.model.get_orblib()
            orblib.read_vel_histograms()
        for kin_set, kin_data in enumerate(stars.kinematic_data):
            n_gh = min(number_gh, kin_data.max_gh_order)
            coefs = ["v", "sigma"] + [f"h{i}" for i in range(3, n_gh + 1)]
            # get the model's projected masses=flux (unused) and kinematic data
            a = analysis.Analysis(config=self.config, model=self.model, kin_set=kin_set)
            model_gh_coef = a.get_gh_model_kinematic_maps(
                v_sigma_option="fit", weights=weights, orblib=orblib
            )
            # get the observed projected masses (unused) and kinematic data
            kinematics_data = kin_data.get_data()
            # calculate chi2_kinmap
            for coef in coefs:
                obs_val = np.array(kinematics_data[coef])
                mod_val = np.array(model_gh_coef[coef])
                err_val = np.array(kinematics_data["d" + coef])
                chi2_kinmap += sum(np.square((obs_val - mod_val) / err_val))
        return chi2_kinmap

    def weight_file_exists(self):
        """Check whether the file(s) holding the current model's weights exist.

        May be re-implemented by sub-classes.

        Returns
        -------
        bool
            True if weight solving data exists, False otherwise.

        """
        return os.path.isfile(self.weight_file)


class LegacyWeightSolver(WeightSolver):
    """Use `legacy` AKA Fortran weight solving.

    Uses the legcay_fortran program ``triaxnnls_CRcut.f90`` or
    ```triaxnnls_noCRcut.f90``. Uses Lawson and Hanson non-negative
    least-squares algorithm.

    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logger = logging.getLogger(f"{__name__}.{__class__.__name__}")
        self.legacy_directory = self.config.settings.legacy_settings["directory"]
        self.sformat = self.system.parameters[0].sformat  # this is ml's format
        ml_idx = self.direc_with_ml.rindex("/ml")
        ml_str = self.direc_with_ml[ml_idx + 3 :]
        self.ml = float(ml_str[:-1]) if ml_str[-1] == "/" else float(ml_str)
        self.fname_nn_kinem = self.direc_with_ml + "nn_kinem.out"
        self.fname_nn_nnls = self.direc_with_ml + "nn_nnls.out"
        # check the format of the orbit library files
        # check == True means there are 2 orblib_* and 2 orblibbox_* files
        # check == False means there are only two orblib files,
        # orblib.dat.bz2 and orbibbox.dat.bz2 (legacy behavior)
        pth = self.direc_no_ml + "datfil/"
        check = (
            os.path.isfile(f"{pth}orblib_qgrid.dat.bz2")
            and os.path.isfile(f"{pth}orblib_losvd_hist.dat.bz2")
            and os.path.isfile(f"{pth}orblibbox_qgrid.dat.bz2")
            and os.path.isfile(f"{pth}orblibbox_losvd_hist.dat.bz2")
        )
        self.legacy_files = False if check else True
        # prepare fortran input file for nnls
        self.copy_kinematic_data()
        self.create_fortran_input_nnls()
        self.logger.info(
            f"{__class__.__name__} is DEPRECATED and "
            "will be removed in a future version of "
            f"DYNAMITE. Use weight solver type NNLS instead "
            f"of {__class__.__name__} if you can."
        )

    def copy_kinematic_data(self):
        """Copy kin data to infil/ direc"""
        stars = self.system.get_unique_triaxial_visible_component()
        kinematics = stars.kinematic_data
        # convert kinematics to old format to input to fortran
        for i in np.arange(len(kinematics)):
            if len(kinematics) == 1:
                old_filename = self.direc_no_ml + "infil/kin_data.dat"
            else:
                old_filename = self.direc_no_ml + "infil/kin_data_" + str(i) + ".dat"
            kinematics[i].convert_to_old_format(old_filename, self.settings)
        # combine all kinematics into one file
        if len(kinematics) > 1:
            if not all(isinstance(kin, dyn_kin.GaussHermite) for kin in kinematics):
                text = "Multiple kinematics: all must be GaussHermite"
                self.logger.error(text)
                raise ValueError(text)
            # make a dummy 'kins_combined' object ...
            kins_combined = copy.deepcopy(kinematics[0])
            # ...replace data attribute with stacked table of all kinematics
            kins_combined.data = table.vstack([k.get_data() for k in kinematics])
            kins_combined.n_apertures = len(kins_combined.data)
            kins_combined.max_gh_order = self.settings["number_GH"]
            old_filename = self.direc_no_ml + "infil/kin_data_combined.dat"
            kins_combined.convert_to_old_format(old_filename, self.settings)

    def create_fortran_input_nnls(self):
        """create fortran input file nn.in

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        # When varying ml the LOSVD is scaled - no new orbits are calculated.
        # Therefore we need to know the ml that was used for the orbit library.
        # The scaling factor is sqrt(model_ml/original_orblib_ml).
        ml_scaling_factor = self.config.all_models.get_model_velocity_scaling_factor(
            model=self.model
        )
        # -------------------
        # write nn.in
        # -------------------
        n_kin = len(self.system.get_unique_triaxial_visible_component().kinematic_data)

        if n_kin == 1:
            kin_data_file = "kin_data.dat"

        else:
            kin_data_file = "kin_data_combined.dat"

        text = (
            "infil/parameters_pot.in"
            + "\n"
            + str(self.settings["regularisation"])
            + "                                  [ regularization strength, 0 = no regularization ]"
            + "\n"
            + f"ml{self.ml:{self.sformat}}/nn\n"
            + "datfil/mass_qgrid.dat"
            + "\n"
            + "datfil/mass_aper.dat"
            + "\n"
            + str(self.settings["number_GH"])
            + "	                           [ # of GH moments to constrain the model]"
            + "\n"
            + "infil/"
            + kin_data_file
            + "\n"
            + str(self.settings["lum_intr_rel_err"])
            + "                               [ relative error for intrinsic luminosity ]"
            + "\n"
            + str(self.settings["sb_proj_rel_err"])
            + "                               [ relative error for projected SB ]"
            + "\n"
            + str(ml_scaling_factor)
            + "                                [ scale factor related to M/L, sqrt( (M/L)_k / (M/L)_ref ) ]"
            + "\n"
        )
        if self.legacy_files:
            text += (
                2 * f"datfil/orblib_{self.ml}.dat\n"
                + 2 * f"datfil/orblibbox_{self.ml}.dat\n"
            )  # yes, really...
        else:
            for f in "_qgrid", "_losvd_hist", "box_qgrid", "box_losvd_hist":
                text += f"datfil/orblib{f}_{self.ml}.dat\n"
        text += (
            str(self.settings["nnls_solver"])
            + "                                  [ nnls solver ]"
        )

        nn_file = open(self.direc_no_ml + f"ml{self.ml:{self.sformat}}/nn.in", "w")
        nn_file.write(text)
        nn_file.close()

    def solve(self, orblib=None, ignore_existing_weights=False):
        """Main method to solve NNLS problem.

        Parameters
        ----------
        orblib : dyn.OrbitLibrary
            This parameter is not used in this Legacy implementation (as all
            orbit library information is read from files). It is included here
            for consistency with later WeightSolver implementations
        ignore_existing_weights : bool
            If True, do not check for already existing weights and solve again.
            Default is False.

        Returns
        -------
        tuple
            (weights, chi2_all, chi2_kin, chi2_kinmap) where:
                -   weights : array, of orbit weights
                -   chi2_all : float, sum of squared residuals for intrinsic
                    masses, projected_masses and GH coefficients from h_1 to h_n
                -   chi2_kin : float sum of squared residuals for GH
                    coefficients h_1 to h_n
                -   chi2_kinmap : directly calculates the chi2 from the
                    kinematic maps

        """
        self.logger.info(f"Using WeightSolver: {__class__.__name__}")
        if (not ignore_existing_weights) and self.weight_file_exists():
            self.logger.info(
                f"Reading NNLS solution from existing output {self.weight_file}."
            )
            results = ascii.read(self.weight_file)
            weights = results["weights"]
            chi2_tot = results.meta["chi2_tot"]
            chi2_kin = results.meta["chi2_kin"]
            chi2_kinmap = results.meta["chi2_kinmap"]
        else:
            fname_nn_orbmat = self.direc_with_ml + "nn_orbmat.out"
            # If legacy result files do not exist, run weight solving.
            check = (
                os.path.isfile(self.fname_nn_kinem)
                and os.path.isfile(self.fname_nn_nnls)
                and os.path.isfile(fname_nn_orbmat)
            )
            if ignore_existing_weights or not check:
                for f in [self.fname_nn_kinem, self.fname_nn_nnls, fname_nn_orbmat]:
                    if os.path.isfile(f):
                        os.remove(f)
                # set the current directory to the directory in which
                # the models are computed
                cur_dir = os.getcwd()
                os.chdir(self.direc_no_ml)
                cmdstr = self.write_executable_for_weight_solver()
                with open(cmdstr) as f:
                    for line in f:
                        i = line.find(">>")
                        if i >= 0:
                            j = line.find(".log")
                            logfile = line[i + 3 : j + 4]
                            break
                self.logger.info(
                    "Fitting orbit library to the kinematic "
                    + f"data: {logfile[: logfile.rindex('/')]}"
                )
                p = subprocess.run(
                    "bash " + cmdstr,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    shell=True,
                )
                # clean up decompressed files
                for f_name in [
                    f"datfil/orblib_{self.ml}.dat",
                    f"datfil/orblibbox_{self.ml}.dat",
                ]:
                    if os.path.isfile(f_name):
                        os.remove(f_name)
                log_file = f"Logfile: {self.direc_no_ml + logfile}."
                if not p.stdout.decode("UTF-8"):
                    self.logger.info(
                        f"...done, NNLS problem solved - {cmdstr} exit code {p.returncode}. {log_file}"
                    )
                else:
                    text = f"...failed! {cmdstr} exit code {p.returncode}. Message: {p.stdout.decode('UTF-8')}"
                    if p.returncode == 127:  # command not found
                        text += "Check DYNAMITE legacy_fortran executables."
                        self.logger.error(text)
                        os.chdir(cur_dir)
                        raise FileNotFoundError(text)
                    text += f"{log_file} Be wary: DYNAMITE may crash..."
                    self.logger.warning(text)
                    os.chdir(cur_dir)
                    raise RuntimeError(text)
                # set the current directory to the dynamite directory
                os.chdir(cur_dir)
                # delete existing .yaml files and copy current config file
                # into model directory
                self.config.copy_config_file(self.direc_with_ml)
            else:  # If legacy output files exist, just create the weight file
                self.logger.info(
                    "Reading NNLS solution from existing legacy output and converting to weights file."
                )
            # Now the legacy result files exist -> read, calculate
            # kinmapchi2, and save to the weight file.
            weights, chi2_tot, chi2_kin = self.get_weights_and_chi2_from_orbmat_file()
            chi2_kinmap = self.chi2_kinmap(weights)
            # save the output
            results = table.Table()
            results["weights"] = weights
            results.meta = {
                "chi2_tot": chi2_tot,
                "chi2_kin": chi2_kin,
                "chi2_kinmap": chi2_kinmap,
            }
            results.write(self.weight_file, format="ascii.ecsv", overwrite=True)
            # clean up
            if os.path.isfile(fname_nn_orbmat):
                os.remove(fname_nn_orbmat)
        return weights, chi2_tot, chi2_kin, chi2_kinmap

    def write_executable_for_weight_solver(self):
        """write executable bash script file

        Parameters
        ----------
        None

        Returns
        -------
        string
            the name of the bash script file to execute

        """
        nn = f"ml{self.ml:{self.sformat}}/nn"
        cmdstr = f"cmd_nnls_{self.ml}"
        txt_file = open(cmdstr, "w")
        txt_file.write("#!/bin/bash" + "\n")
        txt_file.write("# if the gzipped orbit library exist unzip it" + "\n")
        txt_file.write(
            f"test -e datfil/orblib_{self.ml}.dat || bunzip2 -c  datfil/orblib.dat.bz2 > datfil/orblib_{self.ml}.dat"
            + "\n"
        )
        txt_file.write(
            f"test -e datfil/orblibbox_{self.ml}.dat || bunzip2 -c  datfil/orblibbox.dat.bz2 > datfil/orblibbox_{self.ml}.dat"
            + "\n"
        )
        if self.system.is_bar_disk_system():
            txt_file.write(
                f"test -e {self.legacy_directory}/triaxnnls_bar"
                + f' || {{ echo "File {self.legacy_directory}/triaxnnls_bar not found." && exit 127; }}\n'
            )
            txt_file.write(
                "test -e "
                + str(nn)
                + "_kinem.out || "
                + self.legacy_directory
                + f"/triaxnnls_bar < {nn}.in >> {nn}ls.log "
                "|| exit 1\n"
            )
        elif self.CRcut is True:
            txt_file.write(
                f"test -e {self.legacy_directory}/triaxnnls_CRcut"
                + f' || {{ echo "File {self.legacy_directory}/triaxnnls_CRcut not found." && exit 127; }}\n'
            )
            txt_file.write(
                "test -e "
                + str(nn)
                + "_kinem.out || "
                + self.legacy_directory
                + f"/triaxnnls_CRcut < {nn}.in >> {nn}ls.log "
                "|| exit 1\n"
            )
        else:
            txt_file.write(
                f"test -e {self.legacy_directory}/triaxnnls_noCRcut"
                + f' || {{ echo "File {self.legacy_directory}/triaxnnls_noCRcut not found." && exit 127; }}\n'
            )
            txt_file.write(
                "test -e "
                + str(nn)
                + "_kinem.out || "
                + self.legacy_directory
                + f"/triaxnnls_noCRcut < {nn}.in >> {nn}ls.log "
                "|| exit 1\n"
            )
        txt_file.close()
        return cmdstr

    def read_weights(self):
        """Read ``nn_orb.out`` to astropy table

        this contains oribtal weights, orbit type, and other columns

        Returns
        -------
        None
            sets ``self.weights`` which is an astropy table containing
            the orbital weights

        """
        fname = self.direc_with_ml + "nn_orb.out"
        col_names = [
            "orb_idx",
            "E_idx",
            "I2_idx",
            "I3_idx",
            "totalnotregularizable",  # see line 535 of orblib_f.f90
            "orb_type",
            "weight",
            "lcut",
        ]  # lines 1321-1322 of triaxnnls_CRcut.f90
        # NOTE: column 'lcut' is not present if different "triaxnnls" file used
        dtype = [int, int, int, int, int, int, float, int]
        weights = np.genfromtxt(fname, skip_header=1, names=col_names, dtype=dtype)
        weights = table.Table(weights)
        self.weights = weights

    def read_nnls_orbmat_rhs_and_solution(self):
        """Read ``nn_orbmat.out``

        This contains the matrix and right-hand-side for the NNLS problem, and
        the solution

        Returns
        -------
        tuple
            (orbmat, rhs, solution)

        """
        fname = self.direc_with_ml + "nn_orbmat.out"
        orbmat_shape = np.loadtxt(fname, max_rows=1, dtype=int)
        orbmat_size = np.prod(orbmat_shape)
        tmp = np.loadtxt(fname, skiprows=1)
        orbmat = tmp[0:orbmat_size]
        orbmat = np.reshape(orbmat, orbmat_shape)
        orbmat = orbmat.T
        rhs = tmp[orbmat_size : orbmat_size + orbmat_shape[1]]
        solution = tmp[orbmat_size + orbmat_shape[1] :]
        return orbmat, rhs, solution

    def get_weights_and_chi2_from_orbmat_file(self):
        """
        Get weights and chi2 from ``nn_orbmat.out``

        **Note**: Chi2 values returned differ from `read_chi2` method.
        See that docstring for more.

        Returns
        -------
        tuple
            (weights, chi2_all, chi2_gh), where:

                -   weights : array of orbit weights
                -   chi2_all : sum of squared residuals for intrinsic masses,
                    projected_masses and GH coefficients h_1 to h_n
                -   chi2_kin : sum of squared residuals for GH coefficients h_1 to h_n

        """
        A, b, weights = self.read_nnls_orbmat_rhs_and_solution()
        chi2_vector = (np.dot(A, weights) - b) ** 2.0
        chi2_tot = np.sum(chi2_vector)

        stars = self.system.get_unique_triaxial_visible_component()
        if self.system.is_bar_disk_system():
            mge = stars.mge_lum + stars.disk_lum
        else:
            mge = stars.mge_lum

        intrinsic_masses = mge.get_intrinsic_masses_from_file(self.direc_no_ml)
        projected_masses = mge.get_projected_masses_from_file(self.direc_no_ml)
        n_intrinsic = np.prod(intrinsic_masses.shape)
        n_apertures = len(projected_masses)
        chi2_kin = np.sum(chi2_vector[1 + n_intrinsic + n_apertures :])
        return weights, chi2_tot, chi2_kin

    def read_chi2(self):
        """Read chi2 values from `nn_kinem.out`

        Taken from old `schwpy` code, lines 181-212 of schw_domoditer.py

        **Note**:
        This is a legacy method for reading legacy output and it not used by
        default. Instead we use ``self.get_chi2_from_orbmat`` get chi2 values.
        The chi2 value definitions of this method are NOT the same chi2 values
        given by ``self.get_chi2_from_orbmat``. They differ in
        (i) including intrinsic/projected mass constraints, and (ii) using
        h1/h2 vs V/sigma, and (iii) if CRcut==True, whether the 'cut' orbits
        - with artificially large h1 - are included (here they aren't)

        Returns
        -------
        tuple
            (chi2, kinchi2) where:
                -   chi2 = sum of sq. residuals of observed GH coefficients h_1
                    to h_N
                -   kinchi2 = sum of sq. residuals of V, sigma, and GH
                    coefficients from h_3 to h_N

        """
        # read amount of observables and kinematic moments
        fname = self.fname_nn_kinem
        a = self.__read_file_element(fname, [1, 1], [1, 2])
        ngh = np.int64(a[1])  # number of 'observables'
        nobs = np.int64(a[1])
        # nvel = np.int64(a[0])
        # ncon = np.int64(a[0])
        rows = 3 + np.arange(nobs)  # rows 1- 9
        cols = 3 + np.zeros(nobs, dtype=int)  # skip over text
        fname = self.fname_nn_nnls
        chi2vec = self.__read_file_element(fname, rows, cols)
        chi2vec = np.double(chi2vec)
        chi2 = sum(chi2vec)
        fname = self.fname_nn_kinem
        ka = np.genfromtxt(fname, skip_header=1)
        k = np.arange(ngh) * 3 + 3
        # k = is array of column indices, for [V, sigma, h3, ..., h_ngh]
        #                       observed   modelled        error
        kinchi2 = sum(sum(pow(((ka[:, k] - ka[:, k + 1]) / ka[:, k + 2]), 2.0)))
        return chi2, kinchi2

    def __read_file_element(self, infile, rows, cols):
        """Read fields in a tabular data according to the their row/column.

        Taken from schwpy schw_misc

        Parameters
        ----------
        infile : string
            input file
        rows : array of ints
            row array of locations indexed starts from 1
        cols : array of ints
            column array of locations indexed starts from 1

        Returns
        -------
        array read from given locations in file

        """
        lines = [line.rstrip("\n").split() for line in open(infile)]
        output = []
        for i in range(0, len(rows)):
            output.append(lines[rows[i] - 1][cols[i] - 1])
        return output


def _solve_watchdog(func):
    """faulthandler watchdog for weight solves (diagnostic only).

    Arms an 8h delayed traceback dump to a per-PID file under
    ``<output>/faultlogs/``; the worst legit solve (Gram assembly +
    ADMM) runs ~2.5h, so a firing timer means a genuine hang, and a
    segfault dumps immediately with no timer involved. Removed on
    clean return, so only non-empty files (real events) remain.
    Zero effect on numerics. The output path is anchored on the config
    file location so it is immune to worker cwd changes.
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        outdir = self.config.settings.io_settings["output_directory"]
        if not os.path.isabs(outdir):
            base = os.path.dirname(
                os.path.abspath(self.config.config_file_name))
            outdir = os.path.join(base, outdir)
        os.makedirs(outdir + "/faultlogs", exist_ok=True)
        fpath = outdir + f"/faultlogs/worker_{os.getpid()}.log"
        fh = open(fpath, "w")
        fh.write(f"watchdog armed {time.strftime('%Y-%m-%dT%H:%M:%S')} "
                 f"model={getattr(self, 'direc_with_ml', '?')}\n")
        fh.flush()
        faulthandler.dump_traceback_later(8 * 3600, file=fh)
        try:
            return func(self, *args, **kwargs)
        finally:
            faulthandler.cancel_dump_traceback_later()
            fh.close()
            try:
                if os.path.getsize(fpath) == 0:
                    os.remove(fpath)
            except OSError:
                pass  # watchdog file removed externally; nothing to clean
    return wrapper


class NNLS(WeightSolver):
    """Python implementations of NNLS weight solving

    Uses either scipy.optimize.nnls or cvxopt as backends. This constructs the
    NNLS matrix and rhs, solves, and saves the result.

    Parameters
    ----------
    nnls_solver : string
        one of ``scipy``, ``cvxopt`` or ``adelie``. ``adelie`` uses
        coordinate-descent BVLS with an augmented Lagrangian on the total-mass
        constraint; see ``solve_adelie_alm``

    Weight solver settings
    ----------------------
    nnls_dtype : string, optional
        ``'float64'`` (default) or ``'float32'``. ``'float32'`` roughly
        halves the memory of the retained orbit-library data
        (``vel_histograms``/``intrinsic_masses``/``projected_masses``) and
        of the NNLS matrix/solve arrays, at the cost of a small precision
        loss. Validated against float64 on NGC6278 (matrix-only and
        end-to-end): chi2 agrees to <0.001%, KKT violation stays within the
        range of previously accepted float64 solutions. Not yet validated on
        datasets whose constraint-row scaling differs from NGC6278/omega
        Cen - carries the same caveat as ``adelie_mu`` (see
        ``solve_adelie_alm``). Applies to the orbit-library data and the
        constructed matrix regardless of ``nnls_solver``, but has only been
        validated with ``nnls_solver='adelie'``.

    """

    def __init__(self, nnls_solver=None, **kwargs):
        super().__init__(**kwargs)
        self.logger = logging.getLogger(f"{__name__}.{__class__.__name__}")
        if nnls_solver is None:
            nnls_solver = self.settings["nnls_solver"]
        assert nnls_solver in ["scipy", "cvxopt", "adelie", "admm", "mf_wseqp", "wseqp"], (
            "Unknown nnls_solver"
        )
        self.nnls_solver = nnls_solver
        # per relative ProperMotions set name: {'n': (n_orbs, n_ap),
        # 'mu': (n_orbs, n_ap, 2)}, filled by _prepare_kinematic_block
        self.pm_moments = {}
        # per set name: frozen pass-0 aperture masses for RotationRows
        # (normalisation 'pass0'), set by _solve_relative
        self._rot_mass = {}
        # ALM settings for the adelie solver. On NGC6278, where scipy provides
        # a verified optimum, mu between 1e5 and 1e7 reproduces it; 1e7 gave the
        # lowest KKT violation (7e-11) and a monotone gap, whereas 1e6
        # oscillated. See docs/source/adelie_branch_migration.md.
        self.adelie_mu = float(self.settings.get("adelie_mu", 1.0e7))
        self.adelie_alm_iters = int(self.settings.get("adelie_alm_iters", 200))
        # adelie_tol / adelie_gap_tol are set below, AFTER nnls_dtype: their
        # safe values depend on the dtype's epsilon.
        # Coordinate-descent budget for ONE inner BVLS solve. adelie's own
        # default is 1e5; the 2e5 kept here preserves the previous hard-coded
        # value. Exposed as a setting because at omega Cen's matrix size a
        # single sweep costs seconds, so this is effectively a wall-clock
        # budget, and because the saturation path needs to be reachable in
        # tests without a pathological problem.
        self.adelie_bvls_max_iters = int(
            self.settings.get("adelie_bvls_max_iters", int(2e5))
        )
        # cvxopt interior-point tolerances (abstol/reltol/feastol share one
        # value) and iteration cap; the library defaults are 1e-7/1e-6/1e-7
        # and 100. 1e-11 is not conservatism: measured against an independent
        # constrained solve (scipy lsq_linear) on four seeds of a matrix with
        # this row structure, cvxopt lands 1.25-3.3x above the optimal chi2 at
        # 1e-9 and at 1.00-1.03x at 1e-11, for ~3 extra iterations. cvxopt
        # reports 'optimal' in BOTH cases, so the status flag will not warn
        # you. See dev_tests/test_cvxopt_equality.py.
        self.cvxopt_tol = float(self.settings.get("cvxopt_tol", 1e-11))
        self.cvxopt_maxiters = int(self.settings.get("cvxopt_maxiters", 200))
        # cvxopt's VENDORED OpenBLAS is built SINGLE-THREADED: measured
        # cvxopt.lapack.potrf at 0.06 Tflop/s at ANY thread count, vs
        # scipy's dpotrf (which links the system multithreaded LAPACK) at
        # 0.93-1.33 Tflop/s for p=12000-16000. At omega Cen's p=45000 that
        # is ~506 s per Cholesky through cvxopt's own KKT solver vs ~20 s
        # routed through scipy - and coneqp does one Cholesky per interior
        # point iteration. "custom" replaces cvxopt's KKT reduction with a
        # hand-written one (see CvxoptNonNegSolver.make_kktsolver) that
        # calls scipy's dpotrf/dpotrs instead; iterates are identical to
        # 1e-15 because it is the same linear algebra, just faster BLAS.
        # Measured speedup: 1.76x (p=2000) up to 5.95x (p=12000). It only
        # applies when there is exactly ONE equality row (our total-mass
        # constraint); with zero or more than one it silently falls back
        # to "default" and logs why.
        self.cvxopt_kktsolver = str(self.settings.get("cvxopt_kktsolver", "custom"))
        assert self.cvxopt_kktsolver in ("custom", "default"), (
            "cvxopt_kktsolver must be 'custom' or 'default'"
        )
        # cvxopt's own progress printout goes to stdout, not the logger, and
        # a multi-hour solve on stdout is easy to lose (piped to a file no
        # one is tailing, or swallowed by a batch scheduler). Default False
        # preserves today's silence on stdout; the INFO-level summary logged
        # after every solve (status/iterations/gap/wall time) and the
        # per-factorization heartbeat below are independent of this flag and
        # always happen, because a multi-hour solve that prints NOTHING is
        # indistinguishable from a hang - see the module docstring incident
        # where a silent 31.5h run finished 0/90 models.
        self.cvxopt_show_progress = bool(
            self.settings.get("cvxopt_show_progress", False)
        )
        # Heartbeat cadence for the custom kktsolver: log at INFO every Nth
        # factorization. Default 0 = OFF: per-iteration heartbeat floods the
        # log (one line per interior-point iteration). Start + finish are
        # logged by the NNLS-level solver summary regardless. Re-enable with
        # e.g. cvxopt_log_every: 10 in weight_solver_settings if a long solve
        # needs a liveness signal that sparse than start/finish.
        self.cvxopt_log_every = int(self.settings.get("cvxopt_log_every", 0))
        # ADMM (nnls_solver="admm"): fixed-rho splitting on the same Gram
        # problem, reusing the single-equality Schur complement above but
        # factoring ONCE (M = P + rho*I does not depend on the iterate,
        # unlike interior point's P + W^-2) and reusing that factorization
        # for every iteration. Measured at p=45000: factor 24.1s + 400
        # iterations in 499s = 8.72 min total, peak RSS 15.6 GB, vs cvxopt's
        # ~422 GB for the same problem. rho is a pure cost knob: it changes
        # iteration count by up to 3 orders of magnitude but the CONVERGED
        # answer is identical to 1e-15 across 4 decades of rho (verified).
        # Default None means "pick rho = trace(P)/p", a scale-matched guess
        # that is not tuned per-problem; pass a numeric value to override.
        self.admm_rho = self.settings.get("admm_rho", None)
        if self.admm_rho is not None:
            self.admm_rho = float(self.admm_rho)
        # Over-relaxation factor: w_hat = alpha*w + (1-alpha)*z_old is
        # projected instead of w. Alpha=1.0 is exactly the unrelaxed method
        # (bitwise, pinned by test_admm_relaxation); 1.5-1.8 typically cuts
        # 1.2-2x of iterations for no extra memory or refactorization.
        # Range-checked in AdmmNonNegSolver; default 1.0 leaves production
        # behaviour unchanged until explicitly enabled.
        self.admm_alpha = float(self.settings.get("admm_alpha", 1.0))
        # Mixed precision: 'float32' factors M = P + rho*I in f32 (half the
        # factor memory, faster bandwidth-bound triangular solves) while
        # iterates/residuals stay f64. Default 'float64' = today's method.
        self.admm_precision = str(
            self.settings.get("admm_precision", "float64"))
        if self.admm_precision != "float64":
            raise ValueError(
                f"admm_precision: {self.admm_precision!r} is blocked; only "
                "'float64' is allowed (float32 gave chi2 = NaN on the real "
                "omega Cen library, turbo audit 10, weight-solving F3).")
        # ridge_lambda (cvxopt/admm, Gram paths): diagonal ridge applied to the
        # column-normalised P as  P += ridge_lambda * mean(diag(P))  BEFORE
        # solving - Vasiliev Eq. 7 regularisation, dimensionless so a value
        # measured at one p carries to another. chi2 continues to be reported
        # on the UNREGULARISED problem (raw-G quadratic form / C-identity
        # shift bookkeeping handle this automatically). Measured on the real
        # omega Cen problem at p=45000 (_diag_19_ridge_real, 2026-08-26):
        # lambda=10 is the smallest value where two independent solvers agree
        # on the WEIGHT VECTOR to better than 1e-6 (5.4e-07 there; 2.1e-06 at
        # lambda=3), and it collapses ADMM's iteration count from >4000
        # (unconverged cap) to 459. Default 0.0: no ridge, behaviour identical
        # to before this setting existed.
        self.ridge_lambda = float(self.settings.get("ridge_lambda", 0.0))
        # ridge_mode: pearson_kl_mrad (default None = off): chi2 + lambda * sum_j w_j^2 / p_j,
        # p = the luminous M_rad prior per orbit (_ridge_kl_diag). Replaces ridge_lambda.
        self.ridge_kl = _ridge_kl_settings(self.settings, self.ridge_lambda, self.nnls_solver)
        if self.ridge_kl is not None and any(
            getattr(k, "relative", False) or getattr(k, "statistic", "diag") == "laplace"
            for k in self.system.get_unique_triaxial_visible_component().kinematic_data
        ):
            raise ValueError("ridge_mode is implemented for the standard (diag, absolute) solve only")
        # intrinsic_mass_mode: 'legacy' (default, byte-identical to production) or
        # 'shell_plus_outer_polar' (n_r radial shells + outer r > core_r polar cells).
        im_cfg = _intrinsic_mass_settings(self.settings)
        self.intrinsic_mass_mode = im_cfg["mode"]
        self.intrinsic_core_r_arcsec = im_cfg["core_r"]
        self.intrinsic_polar_floor_rel = im_cfg["polar_floor_rel"]
        self.intrinsic_small_shell_thresh = im_cfg["small_shell_thresh"]
        self.intrinsic_small_shell_rel_err = im_cfg["small_shell_rel_err"]
        self.intrinsic_shell_rel_err = im_cfg["shell_rel_err"]
        self._intr_dims = None
        self._intr_k0 = 0
        # absolute per-diagonal shift the last _apply_diagonal_ridge added
        self._ridge_shift = 0.0
        self.admm_max_iters = int(self.settings.get("admm_max_iters", 4000))
        self.admm_tol = float(self.settings.get("admm_tol", 1e-11))
        # admm_polish_gap (chi2 units; default None = off): finish ADMM by a direct solve on
        # the stabilised support, kept only if its KKT gap is <= this (_AdmmPolish, R3).
        pg = self.settings.get("admm_polish_gap", None)
        self.admm_polish_gap = None if pg is None else float(pg)
        # admm_free_p (gram_blockwise only): destroy P inside the solver by
        # factoring M = P + rho*I IN PLACE, then recover chi2's quadratic
        # form from the Cholesky factor alone (see AdmmNonNegSolver.
        # gram_quadratic_form). Cuts the solve's resident big matrices from
        # G+P+C to C. Default off: numerics are identical to rounding, but
        # the input P is consumed and the caller must not reuse it.
        self.admm_free_p = bool(self.settings.get("admm_free_p", False))
        # gram_blockwise (nnls_solver="cvxopt" or "admm" only): accumulate
        # P = A_rest^T A_rest / outer(col,col) and q one row block at a time
        # via NormalEquationAccumulator, instead of materializing A_rest
        # (371212 x 45000 = 124 GiB at float64 for omega Cen, with a second
        # full-size copy currently allocated on the way to P) and reducing
        # it. P itself is only ~15.1 GiB regardless of row count, so this is
        # the difference between a solve that peaks near 431 GB and one that
        # peaks near ~40 GB. Default False: nothing may change silently, and
        # the two paths are algebraically identical (not just "close") -
        # see dev_tests/test_gram_blockwise.py - so turning this on must
        # never change a reference result beyond rounding.
        self.gram_blockwise = bool(self.settings.get("gram_blockwise", False))
        if self.admm_free_p and not self.gram_blockwise:
            self.logger.warning(
                "admm_free_p=True has no effect without gram_blockwise=True; "
                "the materialized-A path needs A after the solve anyway."
            )
        if self.gram_blockwise and nnls_solver not in ("cvxopt", "admm", "wseqp"):
            self.logger.warning(
                f"gram_blockwise=True has no effect for nnls_solver="
                f"'{nnls_solver}' (only 'cvxopt', 'admm', and 'wseqp' use the Gram "
                "path); ignoring."
            )
        # Optional float32 mode: roughly halves the memory of the orbit
        # library data retained for the solve (vel_histograms/intrinsic_masses
        # /projected_masses) and of the NNLS matrix/solve arrays. Validated
        # against float64 on NGC6278 (matrix-only and end-to-end): chi2 agrees
        # to <0.001%, KKT violation stays within the range of previously
        # accepted float64 solutions. Not yet validated on datasets whose
        # constraint-row scaling differs from NGC6278/omega Cen - adelie_mu
        # itself carries the same caveat (see solve_adelie_alm docstring).
        nnls_dtype = self.settings.get("nnls_dtype", "float64")
        assert nnls_dtype in ("float32", "float64"), (
            "nnls_dtype must be 'float32' or 'float64'"
        )
        self.nnls_dtype = np.float32 if nnls_dtype == "float32" else np.float64
        # Solver tolerances are DERIVED FROM THE DTYPE, because a tolerance at
        # or below the dtype's epsilon makes the convergence test unsatisfiable:
        # the solve can then only ever stop by exhausting its iteration budget.
        # This is not hypothetical. A production grid inherited the float64
        # default 1e-10 while running float32 (eps 1.19e-07) and every BVLS call
        # ran to max_iters=2e5. At omega Cen's matrix size that is ~29 h per ALM
        # iterate, x200 iterates: five workers sat in ALM iterate 0 for 31.5 h
        # and finished 0 of 90 models, with flat RSS and nothing in the logs.
        _eps = np.finfo(self.nnls_dtype).eps
        # gap_tol likewise cannot beat the accuracy of the inner solve that
        # produces the weights it measures, so it takes the same default:
        # the historical 1e-10 for float64 so results do not shift, and at
        # float32 a value above eps rather than one that can never be met.
        _tol_default = 1.0e-10 if self.nnls_dtype is np.float64 else 1.0e-6
        self.adelie_tol = float(self.settings.get("adelie_tol", _tol_default))
        self.adelie_gap_tol = float(self.settings.get("adelie_gap_tol", _tol_default))
        for _name, _val in (
            ("adelie_tol", self.adelie_tol),
            ("adelie_gap_tol", self.adelie_gap_tol),
        ):
            if _val <= _eps:
                self.logger.warning(
                    f"{_name}={_val:.1e} is at or below the {nnls_dtype} epsilon "
                    f"({_eps:.2e}), so the test it controls can never be "
                    "satisfied and the solver will run its full iteration "
                    f"budget every time. Raise {_name} above {_eps:.2e} or use "
                    "nnls_dtype 'float64'."
                )
        # Stream orbit-library histogram reads set-by-set in the fused adelie
        # constructor. Pure memory setting: results are bit-identical either
        # way (validated by dev_tests/_real_fused_check.py).
        self.stream_reads = bool(self.settings.get("stream_orblib_reads", False))
        # gram_chunk_rows (gram_blockwise only): how many constraint ROWS of
        # one kinematic set are materialized at a time before being folded
        # into the accumulator. The rank-k update is incremental, so this
        # changes only summation order, never the arithmetic -- see
        # dev_tests/test_gram_blockwise.py::test_different_block_sizes_agree.
        #
        # It exists because a whole-set block is unbounded: omega Cen's
        # hst_pm set is 316125 rows, a 106 GiB float64 block, which is what
        # drives a measured 229 GiB peak against a P of only 16 GiB. At the
        # 8192-row default the block is 2.9 GiB regardless of set size.
        # 0 disables chunking (whole set at once, the pre-existing
        # behaviour). This is a MEMORY control, not a speed one: measurement
        # puts the block build at under 3% of construction.
        self.gram_chunk_rows = int(self.settings.get("gram_chunk_rows", 8192))
        if self.gram_chunk_rows < 0:
            raise ValueError(
                f"gram_chunk_rows must be >= 0, got {self.gram_chunk_rows}"
            )
        # S1: aperture-group read/write for 2D (ProperMotions) sets, 0 = off
        # (whole-set = today). Bounds how many apertures are resident at once
        # in the Gram build (hst_pm is 124.8 GiB at omega Cen); see
        # test_gram_aperture_groups.
        self.gram_aperture_group = int(
            self.settings.get("gram_aperture_group", 0))
        self.gram_active_cols = bool(
            self.settings.get("gram_active_cols", True))
        self.gram_syrk_dtype = str(
            self.settings.get("gram_syrk_dtype", "float64"))
        if self.gram_syrk_dtype != "float64":
            raise ValueError(
                f"gram_syrk_dtype: {self.gram_syrk_dtype!r} is blocked; only "
                "'float64' is allowed (float32 gave chi2 = NaN on the real "
                "omega Cen library, turbo audit 10, weight-solving F3).")
        self.mf_wseqp_tol = float(self.settings.get("mf_wseqp_tol", 1.0e-10))
        self.mf_wseqp_precision = str(self.settings.get("mf_wseqp_precision", "mixed"))
        self.mf_wseqp_max_rounds = int(self.settings.get("mf_wseqp_max_rounds", 40))
        self.mf_wseqp_max_add = int(self.settings.get("mf_wseqp_max_add", -1))
        self.wseqp_tol = float(self.settings.get("wseqp_tol", 1.0e-10))
        self.wseqp_max_rounds = int(self.settings.get("wseqp_max_rounds", 40))
        self.wseqp_max_add = int(self.settings.get("wseqp_max_add", -1))
        self.get_observed_mass_constraints()

    def _solve_mf_wseqp(self, orblib: Any) -> tuple[np.ndarray, float, float]:
        """Solve NNLS via Matrix-Free Compact-A exact-KKT ``MF-WSEQP`` (zero 45k Gram)."""
        from dynamite import _mf_nnls  # noqa: PLC0415

        cfg = _mf_nnls.MfSolverConfig(
            tol=self.mf_wseqp_tol,
            precision=self.mf_wseqp_precision,
            max_rounds=self.mf_wseqp_max_rounds,
            max_add=self.mf_wseqp_max_add,
        )
        res = _mf_nnls.solve_matrix_free(self, orblib, cfg)
        self.logger.info(
            f"MF-WSEQP ({cfg.precision}): certified={res.certified}, "
            f"gap={res.gap:.3e}, nnz={res.nnz}, rounds={res.rounds}, "
            f"load={res.load_s:.2f}s, solve={res.solve_s:.2f}s "
            f"(G={res.gram_sub_s:.2f}s, C={res.chol_sub_s:.2f}s, Sp={res.spmv_s:.2f}s)"
        )
        self.solver_info = {
            "solver": "mf_wseqp",
            "precision": cfg.precision,
            "certified": res.certified,
            "polish_gap": res.gap,
            "rounds": res.rounds,
            "max_support": res.max_support,
            "nnz": res.nnz,
            "load_s": res.load_s,
            "solve_s": res.solve_s,
            "gram_sub_s": res.gram_sub_s,
            "chol_sub_s": res.chol_sub_s,
            "spmv_s": res.spmv_s,
        }
        if not res.certified:
            self.logger.warning(f"MF-WSEQP did NOT certify KKT gap <= {cfg.tol:.1e} (gap={res.gap:.3e}).")
        return res.weights, res.chi2_tot, res.chi2_kin

    def _solve_wseqp(self, orblib: Any) -> tuple[np.ndarray, Any]:
        """Solve Gram-form QP via Cholesky-free exact-KKT ``WSEQP`` (zero 45k Cholesky)."""
        from dynamite import _qp_gram  # noqa: PLC0415

        gram_problem = None
        if self.gram_blockwise:
            gram_problem = self.construct_gram_and_rhs_blockwise(orblib, in_place=False)
            P, q = gram_problem.P, gram_problem.q
            col_norm, b_max = gram_problem.col_norm, gram_problem.b_max
        else:
            A, b = self.construct_nnls_matrix_and_rhs(orblib)
            A_rest, b_rest = A[1:], b[1:]
            col_norm = np.linalg.norm(A_rest, axis=0)
            col_norm[col_norm == 0] = 1.0
            b_max = max(float(np.max(np.abs(b_rest))), 1.0)
            A_norm = A_rest / col_norm
            P = np.dot(A_norm.T, A_norm)
            q = -np.dot(A_norm.T, b_rest / b_max)

        d_reg: np.ndarray | float = 0.0
        if getattr(self, "ridge_kl", None) is not None:
            d_reg = self._ridge_kl_diag(orblib, col_norm)
        elif self.ridge_lambda > 0.0:
            d_reg = float(self.ridge_lambda * np.mean(np.diag(P)))
        self._ridge_shift = d_reg

        cfg = _qp_gram.WseqpConfig(
            tol=self.wseqp_tol,
            max_rounds=self.wseqp_max_rounds,
            max_add=self.wseqp_max_add,
        )
        prob = _qp_gram.WseqpProblem(
            P=P,
            q=q,
            d_reg=d_reg,
            eq_coeff=b_max / col_norm,
            eq_rhs=float(self.total_mass),
            chi2_scale=float(b_max) ** 2,
        )
        res = _qp_gram.solve_gram_wseqp(prob, cfg)
        weights = res.x * b_max / col_norm
        self.logger.info(
            f"WSEQP: certified={res.certified}, gap={res.gap:.3e}, nnz={res.nnz}, "
            f"rounds={res.rounds}, elapsed={res.elapsed_s:.2f}s (chol={res.chol_s:.2f}s)"
        )
        self.solver_info = {
            "solver": "wseqp",
            "certified": res.certified,
            "polish_gap": res.gap,
            "rounds": res.rounds,
            "max_support": res.max_support,
            "nnz": res.nnz,
            "elapsed_s": res.elapsed_s,
            "chol_s": res.chol_s,
        }
        return weights, gram_problem

    def get_observed_mass_constraints(self):
        """Get aperture+intrinsic mass constraints from MGE

        Returns the projected masses of the MGE for the kinematic data
        apertures.

        Returns
        -------
        None
            sets attributes:

                - ``self.intrinsic_masses``
                - ``self.intrinsic_mass_error``
                - ``self.projected_masses``
                - ``self.projected_mass_error``
                - ``self.total_mass``
                - ``self.total_mass_error``
                -   constraint counts ``self.n_intrinsic``, ``self.n_apertures``
                    and ``self.n_mass_constraints``

        """
        if self.system.is_bar_disk_system():
            mge = self.system.get_unique_bar_component().mge_lum_tot
        else:
            mge = self.system.get_unique_triaxial_visible_component().mge_lum
        # intrinsic mass
        self.intrinsic_masses = mge.get_intrinsic_masses(self.model, nocalc=True)[1]
        self.intrinsic_mass_error = self.settings["lum_intr_rel_err"]
        # projected
        self.projected_masses = mge.get_projected_masses(nocalc=True)
        self.projected_mass_error = self.settings["sb_proj_rel_err"]
        # total mass constraint
        self.total_mass = np.sum(self.intrinsic_masses)
        self.total_mass_error = max(abs(1.0 - self.total_mass), 1e-8)
        # enumerate the mass constraints
        con_intr, _ = NNLS._build_intrinsic_mass_obs_and_err(self)
        n_intrinsic = int(con_intr.size)
        n_apertures = len(self.projected_masses)
        self.n_intrinsic = n_intrinsic
        self.n_apertures = n_apertures
        # mass constraints = total mass (1) + intrinsic mass + aperture mass
        self.n_mass_constraints = 1 + n_intrinsic + n_apertures

    def _intrinsic_shell_edges_arcsec(self, n_r: int) -> Float[np.ndarray, " nr1"]:
        """Exact radial shell boundaries in arcsec matching ``mges.py:1057-1062``."""
        oset = self.config.settings.orblib_settings
        rlogmin = float(oset["logrmin"])
        rlogmax = float(oset["logrmax"])
        edges = np.zeros(n_r + 1, dtype=np.float64)
        idx = np.arange(1, n_r, dtype=np.float64)
        edges[1:n_r] = 10.0 ** (rlogmin + (rlogmax - rlogmin + np.log10(0.5)) * idx / n_r)
        edges[n_r] = 10.0 ** (rlogmax + 2.0)
        return edges

    def _build_intrinsic_mass_obs_and_err(
        self,
    ) -> tuple[Float[np.ndarray, " m"], Float[np.ndarray, " m"]]:
        """Observed intrinsic-mass target and error vectors for ``legacy`` or ``shell_plus_outer_polar``."""
        if getattr(self, "intrinsic_mass_mode", "legacy") != "shell_plus_outer_polar":
            obs_f = np.ravel(self.intrinsic_masses).astype(np.float64)
            err_f = np.abs(obs_f * self.intrinsic_mass_error)
            err_f[err_f <= 0.0] = 1.0e-16
            self._intr_dims = None
            self._intr_k0 = 0
            return obs_f, err_f
        oset = self.config.settings.orblib_settings
        n_r, n_th, n_ph = int(oset["quad_nr"]), int(oset["quad_nth"]), int(oset["quad_nph"])
        if n_r * n_th * n_ph != int(self.intrinsic_masses.size):
            msg = f"intrinsic_masses size {self.intrinsic_masses.size} != {n_r}*{n_th}*{n_ph}"
            raise ValueError(msg)
        im_obs = np.asarray(self.intrinsic_masses, dtype=np.float64).ravel().reshape(n_r, n_th, n_ph)
        n_ang = n_th * n_ph
        edges = NNLS._intrinsic_shell_edges_arcsec(self, n_r)
        k0 = max(0, min(int(np.searchsorted(edges[1:], self.intrinsic_core_r_arcsec, side="right")), n_r))
        self._intr_dims = (n_r, n_th, n_ph)
        self._intr_k0 = k0
        shell_obs = im_obs.sum(axis=(1, 2))
        sh_err = getattr(self, "intrinsic_shell_rel_err", None)
        base_sh = self.intrinsic_mass_error if sh_err is None else sh_err
        rel_sh = np.where(shell_obs < self.intrinsic_small_shell_thresh, self.intrinsic_small_shell_rel_err, base_sh)
        sig_sh = np.maximum(np.abs(rel_sh * shell_obs), 1.0e-16)
        if k0 >= n_r:
            return shell_obs, sig_sh
        obs_out = im_obs[k0:].reshape(-1)
        sh_floor = np.repeat(self.intrinsic_polar_floor_rel * shell_obs[k0:] / n_ang, n_ang)
        sig_out = np.maximum(np.hypot(self.intrinsic_mass_error * obs_out, sh_floor), 1.0e-16)
        return np.concatenate([shell_obs, obs_out]), np.concatenate([sig_sh, sig_out])

    def _build_intrinsic_mass_orb_block(self, orblib: Any) -> Float[np.ndarray, "m o"]:
        """Unscaled ``(n_intrinsic, n_orbs)`` float64 orbit intrinsic-mass block."""
        n_orbs = int(orblib.n_orbs)
        if getattr(self, "intrinsic_mass_mode", "legacy") != "shell_plus_outer_polar":
            return np.reshape(orblib.intrinsic_masses, (n_orbs, -1)).T.astype(np.float64, copy=True)
        assert self._intr_dims is not None
        n_r, n_th, n_ph = self._intr_dims
        k0 = self._intr_k0
        im_orb = np.asarray(orblib.intrinsic_masses, dtype=np.float64).reshape(n_orbs, n_r, n_th, n_ph)
        shell_orb = im_orb.sum(axis=(2, 3)).T
        if k0 >= n_r:
            return np.ascontiguousarray(shell_orb, dtype=np.float64)
        orb_out = im_orb[:, k0:, :, :].reshape(n_orbs, -1).T
        return np.ascontiguousarray(np.vstack([shell_orb, orb_out]), dtype=np.float64)

    def construct_nnls_matrix_and_rhs(self, orblib):
        """construct nnls matrix_and rhs

        Parameters
        ----------
        orblib : ``dyn.orblib.OrbitLibrary``
            an orbit library

        Returns
        -------
        tuple
            (orbmat, rhs). ``orbmat`` has shape (n_constraints, n_orbs) and is
            **Fortran-ordered** - see the note below, and keep it that way.

        Notes
        -----
        This assembles the largest array in the run (125 GiB for omega Cen at
        45000 orbits), so it is written to touch that array as few times as
        possible: sizes are computed up front rather than grown by np.vstack,
        the memory order is chosen to match how the blocks arrive and how the
        solvers want to read them, and blocks are written through a reshaped
        view of the destination so no full-size temporary is ever materialised.
        Each of those is commented at its site.

        On the NGC5139 MUSE+HST test library (322403 x 3840, 9.9 GiB) this
        takes 3.9s, against 17.2s before those three changes, and produces a
        bit-identical matrix. dev_tests/_real_orblib_check.py reproduces both
        the timing and the comparison; dev_tests/test_nnls_matrix_assembly.py
        checks the assembly arithmetic without needing a stored orbit library.

        """
        self._lap_acc = None  # statistic: laplace refuses this path (no linear term)
        # construct vector of observed constraints (con), errors (econ) and
        # matrix of orbit propertites (orbmat)
        dtype = self.nnls_dtype
        stars = self.system.get_unique_triaxial_visible_component()
        # Size con/econ/orbmat up front. The observed values depend only on the
        # kinematic data, not on the orbit library, so this pre-pass is cheap -
        # and it avoids growing orbmat by np.vstack per kinematic set, which
        # reallocates and copies the whole matrix each time (~125 GiB for
        # omega Cen). The results are kept and reused in the loop below.
        obs_values = [
            kins.get_observed_values_and_uncertainties(self.settings)
            for kins in stars.kinematic_data
        ]
        n_rows = self.n_mass_constraints + sum(np.size(v) for v, _ in obs_values)
        con = np.zeros(n_rows, dtype=dtype)
        econ = np.zeros(n_rows, dtype=dtype)
        # F order matters here. Each kinematic block arrives as
        # (n_orbs, n_constraints) and is written in transposed; against an
        # F-ordered destination that is a memcpy, against a C-ordered one it is
        # a strided shuffle of the whole matrix (measured 1.00s -> 0.08s per
        # 2.3 GiB block). It also hands the solvers the layout they want:
        # solve_adelie_alm's X is F-contiguous, so building it from A stops
        # being a full reorder (2.38s -> 0.33s). Only the chi2 matvec A @ w is
        # slightly slower (0.04s -> 0.07s), which is noise beside the rest.
        orbmat = np.zeros((n_rows, orblib.n_orbs), dtype=dtype, order="F")
        # total mass
        con[0] = self.total_mass
        econ[0] = self.total_mass_error
        orbmat[0, :] = 1.0
        # intrinsic mass
        idx = slice(1, 1 + self.n_intrinsic)
        con_intr, econ_intr = NNLS._build_intrinsic_mass_obs_and_err(self)
        con[idx] = con_intr
        econ[idx] = econ_intr
        orbmat[idx, :] = NNLS._build_intrinsic_mass_orb_block(self, orblib)
        # projected mass
        idx = slice(1 + self.n_intrinsic, 1 + self.n_intrinsic + self.n_apertures)
        con[idx] = self.projected_masses
        econ[idx] = np.abs(self.projected_masses * self.projected_mass_error)
        orbmat[idx, :] = np.hstack(orblib.projected_masses).T
        # add kinematics to con, econ, orbmat
        kins_and_orb_veldist = zip(
            stars.kinematic_data, orblib.vel_histograms, obs_values
        )
        idx_ap_start = 0
        idx_row = self.n_mass_constraints
        for kins, orb_veldist, tmp in kins_and_orb_veldist:
            # pick out the projected masses for this kinematic set
            n_ap = kins.n_spatial_bins  # OK for all kinematics
            idx_ap_end = idx_ap_start + n_ap
            prj_mass_i = self.projected_masses[idx_ap_start:idx_ap_end]
            idx_ap_start += n_ap
            obs_kins, obs_kins_err, orb_kins = self._prepare_kinematic_block(
                kins, orb_veldist, tmp, prj_mass_i
            )
            # append constraints/errors/orbits to con/econ/orbmat
            n_orb_constraints = orb_kins.size // orblib.n_orbs
            idx_row_end = idx_row + obs_kins.size
            assert n_orb_constraints == obs_kins.size, (
                f"{type(kins).__name__}: orbit library gives "
                f"{n_orb_constraints} constraints per orbit but the "
                f"kinematic data gives {obs_kins.size}"
            )
            # slice assignment casts to dtype in place, no extra full copy
            con[idx_row:idx_row_end] = obs_kins
            econ[idx_row:idx_row_end] = np.ravel(obs_kins_err)
            # orb_kins comes back from transform_orblib_to_observables as a
            # transposed/moveaxis'd view, so np.reshape(orb_kins, (n_orbs, -1))
            # cannot be a view and copies the whole block - 2.1s and a full
            # extra copy of the matrix on NGC5139, so ~100 GiB for omega Cen.
            # Reshaping the *destination* is a view instead, and the write then
            # goes straight from orb_kins with no temporary at all.
            #
            # ndarray.reshape() silently returns a COPY when it cannot return a
            # view. As an assignment target that is a silent no-op: the block
            # would be left as zeros with no error raised anywhere. The assert
            # is what makes that failure loud, so do not drop it. (The .shape=
            # setter raises natively, but is deprecated in numpy 2.5 and we
            # support numpy>=1.26.)
            dest = orbmat[idx_row:idx_row_end, :].T.reshape(orb_kins.shape)
            assert np.shares_memory(dest, orbmat), (
                "orbmat block write got a copy, not a view - block would be silently left at zero"
            )
            dest[...] = orb_kins
            idx_row = idx_row_end
        # divide constraint vector and matrix by errors
        if np.any(con[econ == 0] != 0):
            txt = "Weight solving fail: zero errors for nonzero constraints!"
            self.logger.error(txt)
            raise ValueError(txt)
        # previous statement: rhs = con/econ, np.divide has the "where" clause
        rhs = np.zeros_like(con)
        np.divide(con, econ, out=rhs, where=econ != 0)  # con = econ = 0 is ok
        if np.any(np.ravel(orbmat[econ == 0]) != 0):
            err_loc = np.nonzero(((orbmat != 0).T * (econ == 0)).T)
            txt = (
                f"Weight solving problem in {self.direc_with_ml}: "
                "zero errors for nonzero matrix coefficients at "
                f"[constraint no, orbit no] = {err_loc}! Matrix value(s) "
                f"there ({orbmat[err_loc]}) will be considered zero."
            )
            self.logger.warning(txt)
            orbmat[err_loc] = 0
        # previous statement: orbmat = (orbmat.T/econ).T, np.divide has "where"
        orbmat = orbmat.T
        np.divide(orbmat, econ, out=orbmat, where=econ != 0)
        return orbmat.T, rhs

    def construct_adelie_matrix_and_rhs(self, orblib):
        """Assemble adelie's augmented matrix directly — A never exists.

        Writes the sqrt(mu) penalty row into X row 0, streams every
        constraint block straight into rows 1.., divides by econ, then
        finishes with the SAME col_norm/divide/y steps as
        _build_augmented_X, so X/col_norm/y are bit-identical to the
        two-step construction used by the scipy/cvxopt paths. Saves one full
        matrix of RAM (~125 GiB for omega Cen), which is what lets several
        weight solves share a node.

        Returns an :class:`AdelieProblem`.
        """
        self._lap_acc = None  # statistic: laplace refuses this path (no linear term)
        dtype = self.nnls_dtype
        stars = self.system.get_unique_triaxial_visible_component()
        # observed values depend only on the kinematic data; same pre-pass,
        # kept and reused, as in construct_nnls_matrix_and_rhs
        obs_values = [
            kins.get_observed_values_and_uncertainties(self.settings)
            for kins in stars.kinematic_data
        ]
        n_rows = self.n_mass_constraints + sum(np.size(v) for v, _ in obs_values)
        sqrt_mu = np.sqrt(self.adelie_mu)
        con = np.zeros(n_rows, dtype=dtype)
        econ = np.zeros(n_rows, dtype=dtype)

        if self.stream_reads:
            # Stream one kinematic set at a time: read -> transform -> write
            # its block into X -> free, so only that set's histograms and the
            # accumulated X are ever co-resident.
            orblib.read_vel_histograms(kin_sets=[0], skip_density=False)
            _downcast_orblib(orblib, self.nnls_dtype)
        n_orbs = orblib.n_orbs
        X = np.empty((n_rows, n_orbs), dtype=dtype, order="F")
        # row 0 is the ALM penalty row; it REPLACES A's total-mass row
        X[0, :] = sqrt_mu
        con[0] = self.total_mass
        econ[0] = self.total_mass_error
        # intrinsic mass -> X rows 1..n_intrinsic
        idx = slice(1, 1 + self.n_intrinsic)
        con_intr, econ_intr = NNLS._build_intrinsic_mass_obs_and_err(self)
        con[idx] = con_intr
        econ[idx] = econ_intr
        X[idx, :] = NNLS._build_intrinsic_mass_orb_block(self, orblib)
        # projected mass: the constraint vector is known up front, the matrix
        # rows are filled per set inside the loop below (each set owns a
        # contiguous aperture range, so this is the same content the old
        # np.hstack(projected_masses).T produced, without the full-size
        # temporary it needed to build it).
        idx_prj = slice(1 + self.n_intrinsic, 1 + self.n_intrinsic + self.n_apertures)
        con[idx_prj] = self.projected_masses
        econ[idx_prj] = np.abs(self.projected_masses * self.projected_mass_error)
        # kinematics: identical block sequence in both read modes. Rows are
        # independent, so streaming produces a bit-identical X.
        idx_ap_start = 0
        idx_row = self.n_mass_constraints
        for si, kins in enumerate(stars.kinematic_data):
            if self.stream_reads and si > 0:
                orblib.read_vel_histograms(kin_sets=[si], skip_density=True)
                _downcast_orblib(orblib, self.nnls_dtype)
            orb_veldist = orblib.vel_histograms[si]
            assert orb_veldist is not None, f"no histogram for kinematic set {si}"
            n_ap = kins.n_spatial_bins
            prj_mass_i = self.projected_masses[idx_ap_start : idx_ap_start + n_ap]
            prj_parts_i = orblib.projected_masses[si]
            assert prj_parts_i is not None, (
                f"no projected masses for kinematic set {si}"
            )
            X[
                1 + self.n_intrinsic + idx_ap_start : 1
                + self.n_intrinsic
                + idx_ap_start
                + n_ap,
                :,
            ] = prj_parts_i.T
            obs_kins, obs_kins_err, orb_kins = self._prepare_kinematic_block(
                kins, orb_veldist, obs_values[si], prj_mass_i
            )
            n_orb_constraints = orb_kins.size // n_orbs
            idx_row_end = idx_row + obs_kins.size
            assert n_orb_constraints == obs_kins.size, (
                f"{type(kins).__name__}: orbit library gives "
                f"{n_orb_constraints} constraints per orbit but the "
                f"kinematic data gives {obs_kins.size}"
            )
            con[idx_row:idx_row_end] = obs_kins
            econ[idx_row:idx_row_end] = obs_kins_err
            dest = X[idx_row:idx_row_end, :].T.reshape(orb_kins.shape)
            assert np.shares_memory(dest, X), (
                "X block write got a copy, not a view - block would be silently left at zero"
            )
            dest[...] = orb_kins
            idx_row = idx_row_end
            idx_ap_start += n_ap
            if self.stream_reads:
                # free this set's histograms before reading the next one;
                # glibc returns these mmap-backed pages immediately
                orblib.vel_histograms[si] = None
        # guards: mirror the stock constructor. Row 0 has no econ semantics
        # (it is the penalty row); A's total-mass row becomes row0_vec below.
        if np.any(con[econ == 0] != 0):
            txt = "Weight solving fail: zero errors for nonzero constraints!"
            self.logger.error(txt)
            raise ValueError(txt)
        rhs = np.zeros_like(con)
        np.divide(con, econ, out=rhs, where=econ != 0)  # con = econ = 0 ok
        econ_body = econ[1:]
        # Zero-error guard + divide rows by their errors, on rows 1.. only
        # (row 0 of A becomes row0_vec below, divided elementwise by econ[0]
        # exactly as stock's broadcast divide did to it). X[1:, :] is a
        # basic-slice view, so the helper's in-place writes land in X.
        # _econ_divide_block restricts the guard to the zero-error rows
        # rather than building a (n_rows-1, n_orbs) bool mask, which at
        # production scale would be ~16 GiB with a second ~16 GiB transient,
        # at the exact moment assembly is already at its RSS peak.
        self._econ_divide_block(X[1:, :], econ_body, row_offset=1)
        col_norm, y = _scale_columns(X, rhs[1:], dtype)
        row0_vec = np.full(n_orbs, 1.0, dtype=dtype) / econ[0]
        return AdelieProblem(
            X=X, col_norm=col_norm, y=y, row0_vec=row0_vec, b0=float(rhs[0])
        )

    def _econ_divide_block(self, block, econ_slice, row_offset):
        """Guard + divide one constraint block by its own econ slice, IN
        PLACE, and return it.

        Mirrors the two guards applied to the full matrix in
        ``construct_nnls_matrix_and_rhs`` (around line 1041) and
        ``construct_adelie_matrix_and_rhs`` (around line 1153): zero-error
        rows with nonzero constraints are handled by the caller (checked
        once, up front, on the cheap ``con``/``econ`` vectors before any
        block exists); zero-error rows with nonzero matrix coefficients are
        zeroed and a warning logged. Applied per block instead of once after
        a full-size loop, because on this path there never IS a full-size
        matrix to mask in one shot — each block is discarded once it has
        been folded into the accumulator.

        THIS MUST RUN BEFORE THE BLOCK IS HANDED TO THE ACCUMULATOR. See the
        "ordering trap" note in :meth:`construct_gram_and_rhs_blockwise`.

        Parameters
        ----------
        block : array (rows, n_orbs)
            Modified in place.
        econ_slice : array (rows,)
        row_offset : int
            1-based row index of ``block[0]`` in the full constraint
            ordering (row 0 is the total-mass row, handled separately and
            never passed here), used only for the warning message.

        Returns
        -------
        array
            ``block``, divided by ``econ_slice`` (rows with zero econ are
            left as-is, having just been zeroed by the guard above).
        """
        bad = np.nonzero(econ_slice == 0)[0]
        if bad.size:
            nz_rows, nz_cols = np.nonzero(block[bad])
            if nz_rows.size:
                rr = bad[nz_rows]
                txt = (
                    f"Weight solving problem in {self.direc_with_ml}: "
                    "zero errors for nonzero matrix coefficients at "
                    f"[constraint no, orbit no] = {(rr + row_offset, nz_cols)}! "
                    f"Matrix value(s) there ({block[rr, nz_cols]}) will be "
                    "considered zero."
                )
                self.logger.warning(txt)
                block[rr, nz_cols] = 0
        np.divide(
            block, econ_slice[:, None], out=block, where=(econ_slice != 0)[:, None]
        )
        return block

    def _ridge_kl_diag(self, orblib: Any, col_norm: Float[np.ndarray, " o"]) -> Float[np.ndarray, " o"]:
        """Diagonal to add to the column-normalised P for ``ridge_mode: pearson_kl_mrad``.

        lambda * sum w_j^2 / p_j with w = x b_max / col is b_max^2 * sum x_j^2 lambda / (col_j^2 p_j),
        and chi2 = b_max^2 (x'Px + 2q'x) + const, so P_jj += lambda / (col_j^2 p_j). Sets
        ``_ridge_kl_p`` (physical prior, sums to total_mass) for the penalty on record.
        """
        kl = self.ridge_kl
        if kl is None:
            msg = "_ridge_kl_diag called with ridge_mode off"
            raise RuntimeError(msg)
        st = orblib.settings
        n_ang = int(st["nI2"]) * int(st["nI3"])
        fname = os.path.join(orblib.mod_dir, "datfil", "mass_radmass.ecsv")
        m_rad = np.asarray(table.Table.read(fname, format="ascii.ecsv")["mass_radmass"])
        if m_rad.size != int(st["nE"]) or 3 * m_rad.size * n_ang != col_norm.size:
            msg = f"ridge_mode: {m_rad.size} M_rad shells, nE={st['nE']}, {col_norm.size} orbits do not match"
            raise ValueError(msg)
        self._ridge_kl_p = self.total_mass * _mrad_orbit_prior(m_rad, n_ang, kl["floor"])
        lam = kl["lambda"]
        self.logger.info(f"ridge_mode pearson_kl_mrad: lambda={lam:g}")
        return lam / (col_norm**2 * self._ridge_kl_p)

    def construct_gram_and_rhs_blockwise(self, orblib, in_place=False,
                                         rhs_only=False, chi2_w=None):
        """Assemble cvxopt/ADMM's normal equations ``P``, ``q`` directly
        from the orbit library, one constraint block at a time — ``A``
        never exists.

        Mirrors the streaming loop in :meth:`construct_adelie_matrix_and_rhs`,
        but instead of writing each block into a ``(n_rows, n_orbs)`` matrix
        ``X``, it divides each block by ITS OWN econ slice and feeds it
        straight to a :class:`NormalEquationAccumulator`, which folds it
        into the running Gram matrix ``G = A[1:]^T A[1:]`` and cross term
        ``v = A[1:]^T b[1:]`` via one ``dsyrk`` call per block and then
        discards the block. ``A`` (371212 x 45000, 124 GiB at float64 for
        omega Cen) never exists; the Gram matrix ``G``/``P`` (45000^2,
        15.1 GiB) is the largest thing that does, regardless of how many
        constraint rows there are.

        THE ONE ORDERING TRAP. ``construct_nnls_matrix_and_rhs`` and
        ``construct_adelie_matrix_and_rhs`` both apply econ to ALL body rows
        AT ONCE, AFTER their loop finishes (they can do this because they
        hold the whole matrix). That shortcut is NOT available here: once a
        block is folded into ``G`` by ``dsyrk``, it cannot be rescaled row
        by row afterwards — the information needed to undo a wrong scaling
        is gone. Every block below is therefore divided by its own econ
        slice (via :meth:`_econ_divide_block`) BEFORE ``acc.add()`` is
        called, never after. Getting this wrong does not raise: it silently
        produces a plausible but WRONG ``P``. See
        ``dev_tests/test_gram_blockwise.py::test_econ_before_not_after_accumulation``,
        which is pinned specifically to fail if this ordering is violated.

        Row 0 (total mass) is skipped from the accumulator entirely — as in
        the classic cvxopt/admm branches, it becomes the equality
        constraint (``row0_vec``, ``b0``) rather than a QP row, worth about
        5 orders of magnitude of conditioning.

        The mass-constraint rows (intrinsic + projected masses) are ALSO
        kept as a small materialized array ``A_mass`` — their row count is
        tiny next to the kinematic rows — purely so ``chi2_kin`` can be
        split out of ``chi2_tot`` after solving without a second
        ``n_orbs x n_orbs`` Gram matrix: ``chi2_kin = chi2_rest -
        chi2_mass``, where ``chi2_rest`` (mass + kinematic rows together)
        comes from the single accumulated ``(G, v, b_sq_sum)`` via the
        quadratic form ``w'Gw - 2 w'v + ||b_rest||^2`` (no pass over ``A``
        needed), and ``chi2_mass = ||A_mass @ w - b_mass||^2`` is a cheap
        direct matvec since ``A_mass`` is small.

        Rows of relative ProperMotions sets' :class:`RotationRows` are added
        after the kinematic sets (tag ``rot_<set name>/``).

        ``rhs_only`` (relative-PM driver): no Gram matrix is formed; the
        returned problem has ``P``/``q``/``col_norm``/``G`` = None and only
        ``v``/``b_sq_rest``/``b_max`` plus the mass block. ``chi2_w``: also
        return the squared residuals at these weights per accumulator tag
        (``set<i>/`` includes that set's projected-mass rows) in
        ``chi2_by_tag``.

        Returns a :class:`GramProblem`.
        """
        dtype = self.nnls_dtype
        prof = _make_gram_profiler()
        stars = self.system.get_unique_triaxial_visible_component()
        with _maybe_phase(prof, "obs_values"):
            obs_values = [
                kins.get_observed_values_and_uncertainties(self.settings)
                for kins in stars.kinematic_data
            ]
        n_rows = self.n_mass_constraints + sum(np.size(v) for v, _ in obs_values)
        con = np.zeros(n_rows, dtype=np.float64)
        econ = np.zeros(n_rows, dtype=np.float64)

        if self.stream_reads:
            with _maybe_phase(prof, "set0/read_vel_histograms"):
                orblib.read_vel_histograms(
                    kin_sets=[0], skip_density=False, dtype=self.nnls_dtype
                )
            with _maybe_phase(prof, "set0/downcast"):
                _downcast_orblib(orblib, self.nnls_dtype)
        n_orbs = orblib.n_orbs

        con[0] = self.total_mass
        econ[0] = self.total_mass_error
        idx = slice(1, 1 + self.n_intrinsic)
        con_intr, econ_intr = NNLS._build_intrinsic_mass_obs_and_err(self)
        con[idx] = con_intr
        econ[idx] = econ_intr
        idx_prj = slice(1 + self.n_intrinsic, 1 + self.n_intrinsic + self.n_apertures)
        con[idx_prj] = self.projected_masses
        econ[idx_prj] = np.abs(self.projected_masses * self.projected_mass_error)
        # kinematics con/econ are filled per set inside the loop below, same
        # as the fused adelie constructor; con/econ themselves are cheap
        # (n_rows floats), only the matrix is the expensive part avoided here

        # guard #1: mirrors the check in construct_nnls_matrix_and_rhs /
        # construct_adelie_matrix_and_rhs. Needs con/econ for the KINEMATIC
        # rows too, so it must run after the loop fills them in - moved to
        # just before the accumulator is finalized, below.

        acc = NormalEquationAccumulator(
            n_orbs, dtype=np.float64, profiler=prof, rhs_only=rhs_only, chi2_w=chi2_w,
            cols=None if rhs_only else getattr(self, "_gram_cols", None),
            active_cols=getattr(self, "gram_active_cols", True),
            syrk_dtype=getattr(self, "gram_syrk_dtype", "float64"))
        acc.skip_zero_blocks = getattr(self, "_pm_moments_only", False)
        acc.grad_w = getattr(self, "_vp_grad_w", None)
        acc.line = getattr(self, "_vp_line", None)
        if acc.grad_w is not None or acc.line is not None:
            self._vp_acc = acc  # read back by vp mode (rhs-only: no Gram held)
        self._lap_acc = acc  # statistic: laplace sets add their linear term
        acc.drop_zero_rows = _lap_rowspace_kappa(self) is not None
        n_mass_rest = self.n_intrinsic + self.n_apertures
        A_mass = np.empty((n_mass_rest, n_orbs), dtype=np.float64, order="C")

        # intrinsic masses -> mass rows [0, n_intrinsic)
        econ_intrinsic = econ[idx]
        acc.tag = "intrinsic/"
        with _maybe_phase(prof, "intrinsic/block_astype"):
            orb_int = NNLS._build_intrinsic_mass_orb_block(self, orblib)  # (n_intrinsic, n_orbs)
        with _maybe_phase(prof, "intrinsic/econ_divide"):
            self._econ_divide_block(orb_int, econ_intrinsic, row_offset=1)
        A_mass[0 : self.n_intrinsic, :] = orb_int
        con_intrinsic = con[idx]
        b_intrinsic = np.zeros(self.n_intrinsic, dtype=np.float64)
        np.divide(
            con_intrinsic, econ_intrinsic, out=b_intrinsic, where=econ_intrinsic != 0
        )
        if getattr(self, "intrinsic_mass_mode", "legacy") == "shell_plus_outer_polar":
            assert self._intr_dims is not None
            n_r, n_th, n_ph = self._intr_dims
            n_ang = n_th * n_ph
            acc.add(orb_int[0:n_r, :], b_intrinsic[0:n_r])
            for r0 in range(n_r, self.n_intrinsic, n_ang):
                r1 = min(r0 + n_ang, self.n_intrinsic)
                acc.add(orb_int[r0:r1, :], b_intrinsic[r0:r1])
        else:
            int_shape = getattr(orblib.intrinsic_masses, "shape", ())
            if len(int_shape) >= 2 and int_shape[1] > 1 and self.n_intrinsic % int_shape[1] == 0:
                n_r = int_shape[1]
                shell_rows = self.n_intrinsic // n_r
                for ir in range(n_r):
                    r0 = ir * shell_rows
                    acc.add(orb_int[r0 : r0 + shell_rows, :], b_intrinsic[r0 : r0 + shell_rows])
            else:
                acc.add(orb_int, b_intrinsic)
        del orb_int

        # projected masses + kinematics, per set (projected masses share the
        # set's contiguous aperture range at offset idx_ap_start, exactly as
        # in construct_adelie_matrix_and_rhs)
        idx_ap_start = 0
        idx_row = self.n_mass_constraints
        # fit_exclude_sets: kinematic sets left out of the fit (e.g. LOS only, predict the PMs)
        excluded = set((getattr(self, "settings", None) or {}).get("fit_exclude_sets") or ())
        excl_rows = []
        for si, kins in enumerate(stars.kinematic_data):
            acc.tag = f"set{si}/"
            n_ap = kins.n_spatial_bins
            prj_mass_i = self.projected_masses[idx_ap_start : idx_ap_start + n_ap]
            # 2D (ProperMotions) sets have list-valued hist_bins; 1D have int.
            # getattr: fakes in other suites may not set hist_bins at all, and
            # those must stay whole-set (is_pm2d=False).
            _hb = getattr(kins, "hist_bins", None)
            is_pm2d = bool(_hb is not None and not isinstance(_hb, (int, np.integer)))
            gap = int(getattr(self, "gram_aperture_group", 0) or 0)
            split = bool(gap and is_pm2d and n_ap > gap)
            row0_prj = 1 + self.n_intrinsic + idx_ap_start
            econ_prj_i = econ[row0_prj : row0_prj + n_ap]
            con_prj_i = con[row0_prj : row0_prj + n_ap]
            mass_lo = self.n_intrinsic + idx_ap_start
            b_prj_i = np.zeros(n_ap, dtype=np.float64)
            np.divide(con_prj_i, econ_prj_i, out=b_prj_i, where=econ_prj_i != 0)
            n_cons_ap = obs_values[si][0].shape[1]
            if excluded and kins.name in excluded:  # not read: no kinematic and no projected-mass rows
                A_mass[mass_lo : mass_lo + n_ap, :] = 0.0
                excl_rows.append(slice(mass_lo, mass_lo + n_ap))
                idx_row = idx_row + n_ap * n_cons_ap
                idx_ap_start += n_ap
                continue

            # S1 READ-SIDE: read + process one aperture group at a time, so the
            # 124.8 GiB full set never materializes. Only for streamed 2D sets
            # (si>0; set0 is read fully for density at the top). orblib.
            # projected_masses[si] is a velocity-axis sum of hist.y, so in this
            # mode it is group-sized per read -> accumulate into A_mass/acc per
            # group rather than once whole-set.
            if split and self.stream_reads and si > 0:
                obs_full, err_full = obs_values[si]
                # decompress each pm file once for all groups, not once per group
                # (getattr: test fakes of the orblib have no such method)
                with getattr(orblib, "hold_decompressed", contextlib.nullcontext)():
                    for g0 in range(0, n_ap, gap):
                        g1 = min(g0 + gap, n_ap)
                        with _maybe_phase(prof, f"set{si}/read_group{g0}"):
                            orblib.read_vel_histograms(
                                kin_sets=[si], skip_density=True,
                                dtype=self.nnls_dtype, ap_group=(g0, g1))
                        ghist = orblib.vel_histograms[si]
                        assert ghist is not None, f"group read gave no hist (set {si}, {g0}:{g1})"
                        with _maybe_phase(prof, f"set{si}/prj_group{g0}"):
                            prj_block = np.asarray(
                                np.sum(ghist.y, axis=(1, 2)),
                                dtype=np.float64).T  # (g1-g0, n_orbs)
                            self._econ_divide_block(
                                prj_block, econ_prj_i[g0:g1],
                                row_offset=row0_prj + g0)
                        A_mass[mass_lo + g0 : mass_lo + g1, :] = prj_block
                        acc.add(prj_block, b_prj_i[g0:g1])
                        with _maybe_phase(prof, f"set{si}/prepare_group{g0}"):
                            obs_kins, obs_kins_err, orb_kins = \
                                self._prepare_kinematic_block(
                                    kins, ghist, (obs_full[g0:g1],
                                                  err_full[g0:g1]),
                                    prj_mass_i[g0:g1], ap0=g0,
                                )
                        n_cons_ap = obs_full.shape[1]
                        row_lo = idx_row + g0 * n_cons_ap
                        row_hi = idx_row + g1 * n_cons_ap
                        con[row_lo:row_hi] = obs_kins
                        econ[row_lo:row_hi] = obs_kins_err
                        if orb_kins is None:  # Laplace rows fed by _laplace_pm_block
                            orblib.vel_histograms[si] = None
                            del ghist, prj_block
                            continue
                        econ_kin_i = econ[row_lo:row_hi]
                        con_kin_i = con[row_lo:row_hi]
                        b_kin_i = np.zeros(obs_kins.size, dtype=np.float64)
                        np.divide(con_kin_i, econ_kin_i, out=b_kin_i,
                                  where=econ_kin_i != 0)
                        _feed_kin_chunks(  # orb_kins itself: packed in place, no strided copy
                            self, acc, orb_kins, econ_kin_i, b_kin_i, row_lo,
                            prof=prof, si=si,
                        )
                        # O6 lesson: drop EVERY reference before the next group
                        # read, else the buffer stays resident and the transient
                        # drifts back up.
                        orblib.vel_histograms[si] = None
                        del orb_kins, ghist, prj_block
                idx_row = idx_row + n_ap * n_cons_ap
                idx_ap_start += n_ap
                continue

            if self.stream_reads and si > 0:
                with _maybe_phase(prof, f"set{si}/read_vel_histograms"):
                    orblib.read_vel_histograms(
                        kin_sets=[si], skip_density=True, dtype=self.nnls_dtype
                    )
                with _maybe_phase(prof, f"set{si}/downcast"):
                    _downcast_orblib(orblib, self.nnls_dtype)
            orb_veldist = orblib.vel_histograms[si]
            assert orb_veldist is not None, f"no histogram for kinematic set {si}"
            prj_parts_i = orblib.projected_masses[si]
            assert prj_parts_i is not None, (
                f"no projected masses for kinematic set {si}"
            )

            with _maybe_phase(prof, f"set{si}/prj_block_astype"):
                prj_block = prj_parts_i.T.astype(
                    np.float64, copy=True
                )  # (n_ap, n_orbs)
            with _maybe_phase(prof, f"set{si}/prj_econ_divide"):
                self._econ_divide_block(prj_block, econ_prj_i, row_offset=row0_prj)
            A_mass[mass_lo : mass_lo + n_ap, :] = prj_block
            acc.add(prj_block, b_prj_i)
            del prj_block

            # S1 (prepare-side; read-side handled above): aperture-group
            # streaming of the kinematic prepare for the 2D (ProperMotions)
            # sets. gram_aperture_group bounds how many apertures are fed to
            # each _prepare_kinematic_block / dsyrk group. GH/1D sets stay
            # whole-set. The rebin overlap mapping is aperture-independent, so
            # slicing the aperture axis is bitwise per aperture.
            hist_2d = orb_veldist.y.ndim == 4
            split = bool(gap and hist_2d and n_ap > gap)
            if split:
                obs_full, err_full = obs_values[si]
                for g0 in range(0, n_ap, gap):
                    g1 = min(g0 + gap, n_ap)
                    ghist = dyn_kin.Histogram2D(
                        xedg=orb_veldist.xedg, y=orb_veldist.y[..., g0:g1]
                    )
                    with _maybe_phase(prof, f"set{si}/prepare_group{g0}"):
                        obs_kins, obs_kins_err, orb_kins = \
                            self._prepare_kinematic_block(
                                kins, ghist, (obs_full[g0:g1],
                                              err_full[g0:g1]),
                                prj_mass_i[g0:g1], ap0=g0,
                            )
                    n_cons_ap = obs_full.shape[1]
                    row_lo = idx_row + g0 * n_cons_ap
                    row_hi = idx_row + g1 * n_cons_ap
                    con[row_lo:row_hi] = obs_kins
                    econ[row_lo:row_hi] = obs_kins_err
                    if orb_kins is None:  # Laplace rows fed by _laplace_pm_block
                        continue
                    econ_kin_i = econ[row_lo:row_hi]
                    con_kin_i = con[row_lo:row_hi]
                    b_kin_i = np.zeros(obs_kins.size, dtype=np.float64)
                    np.divide(con_kin_i, econ_kin_i, out=b_kin_i,
                              where=econ_kin_i != 0)
                    _feed_kin_chunks(  # orb_kins itself: packed in place, no strided copy
                        self, acc, orb_kins, econ_kin_i, b_kin_i, row_lo,
                        prof=prof, si=si,
                    )
                    del orb_kins, ghist
                idx_row = idx_row + n_ap * n_cons_ap
                idx_ap_start += n_ap
                continue
            with _maybe_phase(prof, f"set{si}/prepare_kinematic_block"):
                obs_kins, obs_kins_err, orb_kins = self._prepare_kinematic_block(
                    kins, orb_veldist, obs_values[si], prj_mass_i
                )
            if orb_kins is None:  # Laplace rows fed by _laplace_pm_block
                idx_row_end = idx_row + obs_kins.size
                con[idx_row:idx_row_end] = obs_kins
                econ[idx_row:idx_row_end] = obs_kins_err
                del orb_veldist
                if self.stream_reads:
                    orblib.vel_histograms[si] = None
                idx_row = idx_row_end
                idx_ap_start += n_ap
                continue
            n_orb_constraints = orb_kins.size // n_orbs
            idx_row_end = idx_row + obs_kins.size
            assert n_orb_constraints == obs_kins.size, (
                f"{type(kins).__name__}: orbit library gives "
                f"{n_orb_constraints} constraints per orbit but the "
                f"kinematic data gives {obs_kins.size}"
            )
            con[idx_row:idx_row_end] = obs_kins
            econ[idx_row:idx_row_end] = obs_kins_err
            # same reshape identity as the fused adelie constructor's
            # X[idx_row:idx_row_end,:].T.reshape(orb_kins.shape) = orb_kins,
            # solved for the (rows, n_orbs) block directly: kin_block =
            # orb_kins.reshape(n_orbs, -1).T. Unlike the fused constructor,
            # this does NOT need to be a view into anything - the block is
            # fed to the accumulator and discarded, never written back.
            if prof is not None:
                prof.note(
                    f"set{si}/shape",
                    kind=type(kins).__name__,
                    kin_name=str(kins.name),
                    rows=int(orb_kins.size // n_orbs),
                    n_orbs=int(n_orbs),
                    orb_kins_dtype=str(orb_kins.dtype),
                    orb_kins_gib=float(orb_kins.nbytes / 1024**3),
                    block_gib=float(orb_kins.size * 8 / 1024**3),
                )
            econ_kin_i = econ[idx_row:idx_row_end]
            con_kin_i = con[idx_row:idx_row_end]
            b_kin_i = np.zeros(obs_kins.size, dtype=np.float64)
            np.divide(con_kin_i, econ_kin_i, out=b_kin_i, where=econ_kin_i != 0)
            # Feed the set to the accumulator in row chunks rather than as
            # one block. The whole-set block is unbounded -- 106 GiB for
            # omega Cen's hst_pm -- while the rank-k update is incremental,
            # so chunking changes only summation order. Each chunk is made
            # F-contiguous explicitly: dsyrk with trans=1 wants column-major
            # and silently allocates a full copy of anything else, which
            # would reintroduce exactly the temporary being avoided.
            #
            # O6a/O6b: orb_kins comes back from the transform as a
            # non-C-contiguous moveaxis view, so reshaping it here would
            # copy the whole set (124.8 GiB at omega Cen) on top of the
            # histogram + rebinned transform. Contiguate once per set and
            # release the dead histogram around the copy instead; the
            # reshape below is then a view. Chunk contents are
            # byte-identical to the copying path, so P is unaffected.
            # O6a: orb_veldist is dead input from here on (nothing below
            # touches it) -- drop the local reference BEFORE the helper's
            # contiguity copy, not after. Clearing the orblib list entry
            # inside the helper is not enough: this local alone keeps the
            # 124.8 GiB buffer alive through the copy, making it a THIRD
            # full-set resident (measured 392.7 GiB production peak). With
            # the reference dropped first the transient never exceeds the
            # prepare-end level. Harmless otherwise: no-op in non-streamed
            # mode (the orblib list keeps the histogram) and in the no-rebin
            # path (the helper copies first, then releases).
            del orb_veldist
            orb_kins = _contiguate_orb_kins_and_release_hist(
                orblib, si, orb_kins, self.stream_reads
            )
            src = orb_kins.reshape(n_orbs, -1)  # view: orb_kins is C-contiguous
            _feed_kin_chunks(
                self, acc, src, econ_kin_i, b_kin_i, idx_row, prof=prof, si=si
            )
            del src, orb_kins

            idx_row = idx_row_end
            idx_ap_start += n_ap
            # NB: vel_histograms[si] was already released before the chunk
            # loop above (O6a); nothing left to free here.

        if any(getattr(k, "rotation_rows", None) is not None
               for k in stars.kinematic_data):
            for name, A_rot, b_rot in self._rotation_blocks():
                acc.tag = f"rot_{name}/"
                acc.add(np.asfortranarray(A_rot), b_rot)

        # guard #1, now that con/econ are fully populated: zero-error rows
        # with nonzero constraints must never happen (guard #2, the
        # per-block matrix-coefficient check, already ran inside the loop
        # above via _econ_divide_block).
        if np.any(con[econ == 0] != 0):
            txt = "Weight solving fail: zero errors for nonzero constraints!"
            self.logger.error(txt)
            raise ValueError(txt)

        row0_vec = np.full(n_orbs, 1.0, dtype=np.float64) / econ[0]
        b0 = con[0] / econ[0]
        b_mass = np.concatenate(
            [b_intrinsic, np.zeros(self.n_apertures, dtype=np.float64)]
        )
        # fill in the projected-mass part of b_mass (was computed per set
        # above but not retained outside the loop; recompute cheaply here -
        # con/econ for those rows are tiny vectors, not the matrix)
        np.divide(
            con[idx_prj],
            econ[idx_prj],
            out=b_mass[self.n_intrinsic :],
            where=econ[idx_prj] != 0,
        )
        for sl in excl_rows:  # excluded sets' projected-mass rows carry no data either
            b_mass[sl] = 0.0

        acc.tag = ""
        self._lap_acc = None
        if rhs_only:
            return GramProblem(
                P=None, q=None, col_norm=None, b_max=acc.b_max, G=None,
                v=acc.v, b_sq_rest=acc.b_sq_sum, A_mass=A_mass, b_mass=b_mass,
                row0_vec=row0_vec, b0=float(b0), chi2_by_tag=acc.chi2,
            )
        with _maybe_phase(prof, "finalize"):
            P, q, col_norm, b_max = acc.finalize(in_place=in_place)
        if prof is not None:
            prof.write(logger=self.logger)
        return GramProblem(
            P=P,
            q=q,
            col_norm=col_norm,
            b_max=b_max,
            G=acc.G,
            v=acc.v,
            b_sq_rest=acc.b_sq_sum,
            A_mass=A_mass,
            b_mass=b_mass,
            row0_vec=row0_vec,
            b0=float(b0),
            chi2_by_tag=acc.chi2 if chi2_w is not None else None,
            p_diag_mean=acc.p_diag_mean,
        )

    def _prepare_kinematic_block(self, kins, orb_veldist, tmp, prj_mass_i,
                                 ap0=0):
        """Shared by all NNLS constructors.

        Scales the observed kinematics and their errors by this set's
        projected masses, zeroes the first and last point of 1D orbit
        velocity histograms IN PLACE (mimicking ``triaxnnls_CRcut.f90``),
        transforms the orbit library into the observed parameterisation,
        and applies the CRcut if enabled (only has an effect for
        GaussHermite). Returns flat ``(obs_kins, obs_kins_err, orb_kins)``.

        The zeroing is undone before returning: the two edge slices are
        (n_orbs x n_apertures each - tiny), and handing the library back
        exactly as it was received lets callers reuse it instead of paying
        for a second full read, which is by far the most expensive operation
        in a model.

        For a ``relative`` ProperMotions set, see
        :meth:`_relative_pm_block`; ``ap0`` is the index of the first aperture
        in this (possibly aperture-sliced) call.
        """
        hist_dim = len(orb_veldist.y[0, ..., 0].shape)  # 1D or 2D vel hists
        obs_kins, obs_kins_err = tmp
        obs_kins = (obs_kins.T * prj_mass_i).T
        obs_kins_err = (obs_kins_err.T * prj_mass_i).T
        edges_restore = []
        if hist_dim == 1:  # Do we need this for proper motions (2d hists)?
            edges_restore.append(
                (
                    orb_veldist.y,
                    orb_veldist.y[:, 0, :].copy(),
                    orb_veldist.y[:, -1, :].copy(),
                )
            )
            orb_veldist.y[:, 0, :] = 0.0
            orb_veldist.y[:, -1, :] = 0.0
        # transform orblib to same parameterisation as observed kinematics
        orb_kins = kins.transform_orblib_to_observables(orb_veldist, self.settings)
        if self.CRcut:
            orb_kins = self.apply_CR_cut(kins, orb_veldist, orb_kins)
        # put the zeroed velocity-histogram edges back, so orblib is left
        # exactly as it was handed to us (see the note above)
        for hist_y, first, last in edges_restore:
            hist_y[:, 0, :] = first
            hist_y[:, -1, :] = last
        if getattr(kins, "relative", False):
            obs_kins, obs_kins_err, orb_kins = self._relative_pm_block(
                kins, obs_kins, obs_kins_err, orb_kins, ap0, prj_mass_i)
        elif getattr(kins, "statistic", "diag") == "laplace":
            obs_kins, obs_kins_err, orb_kins = self._laplace_pm_block(
                kins, obs_kins, orb_kins, prj_mass_i, ap0)
        return np.ravel(obs_kins), np.ravel(obs_kins_err), orb_kins

    def _laplace_pm_block(  # noqa: C901, PLR0912, PLR0915  # shortcut: numerical kernel, refactor after regression harness exists
        self, kins: Any, obs: np.ndarray, orb: np.ndarray, prj_mass_i: np.ndarray, ap0: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Rows of a ``statistic: laplace`` set (:mod:`dynamite.fitstat_pm`).

        Per aperture a (MGE projected mass M_a): model rows ``H_a Lt_a'``
        (orbit histograms in mass units, unscaled), data ``Lt_a h0_a``,
        errors 1, and the linear term ``2 g_a' H_a w`` added to the
        accumulator's cross term (``NormalEquationAccumulator.add_linear``),
        so the set's chi2 is the offset-free ``Q(h) - Q(h0)``. ``h0_a`` is
        ``PM_lap_h0`` times M_a, or ``self._lap_h0[kins.name][a]`` when a
        re-expansion driver has set it. Returns ``(obs, err, orb)`` in the
        shapes received. Only the blockwise Gram path carries the linear
        term; the materialised-A paths refuse.
        """
        acc = getattr(self, "_lap_acc", None)
        if acc is None:
            raise ValueError(
                f"{kins.name}: statistic 'laplace' needs weight_solver_settings "
                "gram_blockwise: True (its linear term lives in the Gram path)."
            )
        n_orbs, n_ap = orb.shape[:2]
        h0_set = (getattr(self, "_lap_h0", None) or {}).get(kins.name)
        obs_out = np.empty((n_ap, int(np.prod(orb.shape[2:]))))
        lin = np.zeros(n_orbs)
        cap = getattr(self, "_lap_capture", None)
        rx = getattr(self, "_lap_reexpand", None)  # _solve_laplace: fused re-expansion
        kappa = _lap_rowspace_kappa(self)
        reduce = kappa is not None and isinstance(kins, dyn_kin.ProperMotions)
        chi2_w = getattr(acc, "chi2_w", None)
        # cell-space chi2 read only when no gradient / line term needs the rows;
        # _lap_grad (NNLS._lap_working_set): the gradient of the pass about its own h0
        lg = getattr(self, "_lap_grad", None)
        cell = (
            chi2_w is not None
            and getattr(acc, "line", None) is None
            and (getattr(acc, "grad_w", None) is None or lg is not None)
        )
        gvec = np.zeros(n_orbs) if cell and lg is not None else None
        # direct: the rows go to the accumulator from here, compact (row space: the r_a kept
        # rows per aperture; cell read: no rows, only the residual) and the caller gets
        # orb_kins None. The zero-padded (n_orbs, n_ap, K2) block used to be copied to float64,
        # scanned and dropped row by row (s1b profile: 27% of a working-set build).
        direct = cell or (reduce and chi2_w is None)
        if direct:
            put, flush = _row_feeder(acc, n_orbs, int(getattr(self, "gram_chunk_rows", 0) or 8192))
            b_cell = []
        else:
            orb_out = np.empty(orb.shape, dtype=orb.dtype)
        if reduce and chi2_w is None:  # Gram / capture reads: row-space rows
            carry = np.zeros(n_orbs)
        if reduce and chi2_w is not None and ap0 == 0:
            self.laplace_bound = getattr(self, "laplace_bound", None) or {}
            self.laplace_bound[kins.name] = 0.0
        slabs = _aperture_major(orb)
        for a in range(n_ap):
            h0 = None if h0_set is None else h0_set[ap0 + a]
            mass = float(prj_mass_i[a])
            H = np.asarray(slabs[a], dtype=np.float64).reshape(n_orbs, -1)
            if cap is not None:  # _solve_laplace: the model histogram at cap["w"]
                cap["h"].setdefault(kins.name, np.zeros((kins.n_spatial_bins, H.shape[1])))[ap0 + a] = cap["w"] @ H
            if rx is not None and h0_set is None:  # expand about mix(w_prev @ H_a) M_a
                h0 = laplace_reexpand_mix((rx["w"] @ H)[None], rx["floor"])[0] * mass
                rx["h0"].setdefault(kins.name, np.zeros((kins.n_spatial_bins, H.shape[1])))[ap0 + a] = h0
            if reduce and chi2_w is None:
                R, g, h0, Vd, mu_d, delta = kins.laplace_rowspace_terms(ap0 + a, mass, kappa, h0=h0)
                HV = H @ kins.laplace_rowspace_basis(ap0 + a)
                # rounded to the library dtype as the padded block stored them
                put((H @ R.T).astype(orb.dtype, copy=False), R @ h0)
                # Gram diagonal of the left-out part: delta |H (I - V V')|^2 + dropped eigen-directions
                c = delta * (np.einsum("ij,ij->i", H, H) - np.einsum("ij,ij->i", HV, HV))
                if mu_d.size:
                    c += (H @ Vd) ** 2 @ mu_d
                carry += c
                lin += H @ g
                continue
            Lt, g, h0 = kins.laplace_terms(ap0 + a, mass, h0=h0)
            lin += H @ g
            if chi2_w is not None:
                d = chi2_w @ H - h0
                r = Lt @ d
                if reduce:  # E(w) = |Lt d|^2 - |R d|^2 >= 0
                    R = kins.laplace_rowspace_terms(ap0 + a, mass, kappa, h0=h0)[0]
                    self.laplace_bound[kins.name] += float(r @ r - np.sum((R @ d) ** 2))
            if cell:  # A w - b = 0 - (-Lt d) = Lt d: the full statistic without forming H Lt'
                b_cell.append(-r)
                if gvec is not None:  # H (C'C d2 + g2) about the pass's h0, C = R or Lt
                    h02 = lg["h0"].get(kins.name)
                    h02 = None if h02 is None else h02[ap0 + a]
                    if reduce:
                        C2, g2, h02 = kins.laplace_rowspace_terms(ap0 + a, mass, kappa, h0=h02)[:3]
                    else:
                        C2, g2, h02 = kins.laplace_terms(ap0 + a, mass, h0=h02)
                    gvec += H @ (C2.T @ (C2 @ (chi2_w @ H - h02)) + g2)
                continue
            orb_out[:, a] = (H @ Lt.T).reshape(orb.shape[0], *orb.shape[2:])
            obs_out[a] = Lt @ h0
        if reduce and chi2_w is None:
            acc.add_diag_carry(carry)
        if direct:
            flush()
            if b_cell:
                acc.add_b_only(np.concatenate(b_cell))
        acc.add_linear(lin)
        if gvec is not None:  # the gradient takes the pass's linear term, not the data h0's
            acc.g += gvec - lin
        if direct:  # rows already fed: con 0, econ 1 for the set's (unused) cell rows
            return np.zeros(np.shape(obs)), np.ones(np.size(obs)), None
        return (np.reshape(obs_out, np.shape(obs)), np.ones(np.size(obs)), orb_out)

    def _solve_laplace(self, orblib: Any) -> tuple[np.ndarray, float, float, list[tuple[str, float, int]]]:
        """Driver for ``statistic: laplace`` sets (blockwise Gram path).

        Pass 1 expands each set's per-star likelihood about the veldist
        ``PM_lap_h0``. Each of ``pm_laplace_reexpand`` (setting, default 1)
        further passes re-expands about the previous pass's model: the
        pass's build forms ``h_a = w @ H_a`` from the H_a it reads (no separate
        capture read), the new expansion point is
        ``((1 - f) h_a / sum(h_a) + f / K2) * M_a`` with ``f`` the setting ``pm_laplace_reexpand_floor``
        (default ``LAPLACE_REEXPAND_FLOOR`` = 1e-3; the uniform part keeps
        every star's probability positive), then a full rebuild and solve.
        veldist C1c: one re-expansion lands within ~0.03 km/s of the exact
        (sharpened) likelihood's fit and is calibrated.

        The final chi2 read works in cell space (no ``H Lt'`` rows).
        The chi2 reported for a Laplace set is always the offset-free
        Laplace statistic about the DATA h0 at the final weights, so it is
        comparable across models. Returns ``(w, chi2_tot, chi2_kin, chi2)``
        as ``_solve_relative``; ``self.laplace_info`` holds ``reexpand`` and
        the weights of every pass, ``w_pass``, and each re-expansion's
        points per set, ``h0_pass``.
        """
        n_re = int(self.settings.get("pm_laplace_reexpand", 1))
        floor = float(self.settings.get("pm_laplace_reexpand_floor", LAPLACE_REEXPAND_FLOOR))
        consume = self.nnls_solver == "admm" and getattr(self, "admm_precision", "float64") == "float64"
        frac = self.settings.get("pm_laplace_working_set")  # None: off
        self._lap_h0 = self._lap_capture = self._lap_reexpand = None
        w_pass, h0_pass, chi2, ws_rounds = [], [], None, None
        # one decompression of each archive for the whole solve (every pass and
        # working-set round), not per set and build; held files: ~12 GB at omega Cen
        hold = contextlib.ExitStack()
        hold.enter_context(getattr(orblib, "hold_decompressed", contextlib.nullcontext)())
        try:
            prob = self._relative_build(orblib, gram=True)
            w, solver = self._relative_qp(prob, consume_p=consume)
            w_pass.append(w)
            for k in range(n_re):
                # keep only the warm start: the solver's factor is p x p
                warm = (
                    SimpleNamespace(z_exit=solver.z_exit, u_exit=solver.u_exit) if hasattr(solver, "z_exit") else None
                )
                solver = None
                # the build computes each aperture's expansion point from the H_a it
                # holds (_laplace_pm_block), so no separate capture read
                self._lap_reexpand = {"w": w, "floor": floor, "h0": {}}
                if frac is not None and k == n_re - 1:
                    w, chi2, h0, ws_rounds = self._lap_working_set(orblib, w, warm, float(frac), consume)
                    h0_pass.append(h0)
                    w_pass.append(w)
                    break
                prob = self._relative_build(orblib, gram=True)
                h0_pass.append(self._lap_reexpand["h0"])
                self._lap_reexpand = None
                w, solver = self._relative_qp(prob, warm=warm, consume_p=consume)
                w_pass.append(w)
            if chi2 is None:
                chi2 = self._relative_chi2(orblib, prob, gram=True, w=w)  # about the data h0
        finally:
            self._lap_h0 = self._lap_capture = self._lap_reexpand = None
            hold.close()
        self.laplace_info = {"reexpand": n_re, "w_pass": w_pass, "h0_pass": h0_pass, "working_set": ws_rounds}
        chi2_tot = sum(c[1] for c in chi2)
        return w, chi2_tot, chi2_tot - chi2[0][1], chi2

    def _lap_working_set(  # noqa: PLR0915  # shortcut: numerical kernel, refactor after regression harness exists
        self,
        orblib: Any,
        w_prev: Float[np.ndarray, " o"],
        warm: Any,
        frac: float,
        consume: bool,  # noqa: FBT001  # signature frozen
    ) -> tuple[np.ndarray, list[tuple[str, float, int]], Any, int]:
        """The last re-expansion pass on a working set of orbits (``pm_laplace_working_set``).

        S = the previous pass's support plus the zero orbits nearest activation (largest
        ADMM dual ``u``), ``ceil(frac * n)`` orbits in all (never fewer than the support).
        The pass is built (G over S only; column scaling and ridge scale from all orbits)
        and solved on S. The final chi2 read also returns the half-gradient ``g`` of THIS
        pass's objective for every orbit (``_lap_grad``, cell space). KKT for
        ``min f(w), w >= 0, sum w = M``: ``gamma = g + ridge - nu >= 0`` off the support,
        nu from the support; ``gap`` (chi2 units) is the smaller of the strong-convexity bound from the
        ridge and ``2 M max(-gamma)_+`` (:func:`_kkt_gap_bounds`).
        Above ``pm_laplace_working_set_gap`` (default 0.01) the violators outside S are
        added and the pass repeated (at most 4 rounds). The caller has set
        ``_lap_reexpand``. Returns ``(w, chi2, h0, rounds)``.
        """
        n = w_prev.size
        on = w_prev > 0
        u = np.zeros(n) if warm is None else warm.u_exit
        m = max(int(np.ceil(frac * n)), int(on.sum()))
        order = np.argsort(-np.where(on, np.inf, u), kind="stable")
        rank = np.empty(n, int)
        rank[order] = np.arange(n)  # selection rank: how far a violator sat from the cut m
        S = np.sort(order[:m])
        tol = float(self.settings.get("pm_laplace_working_set_gap", 0.01))
        z = None if warm is None else warm.z_exit
        h0, rounds = None, []
        for _ in range(4):
            self._gram_cols, self._lap_h0 = S, h0
            try:
                prob = self._relative_build(orblib, gram=True)
            finally:
                self._gram_cols = self._lap_h0 = None
            if h0 is None:
                h0, self._lap_reexpand = self._lap_reexpand["h0"], None
            col = prob["col"]
            ws_warm = None if z is None else SimpleNamespace(z_exit=z[S], u_exit=u[S])
            wS, solver = self._relative_qp(dict(prob, q=prob["q"][S], col=col[S]), warm=ws_warm, consume_p=consume)
            w = np.zeros(n)
            w[S] = wS
            if hasattr(solver, "z_exit"):
                z, u = np.zeros(n), np.zeros(n)
                z[S], u[S] = solver.z_exit, solver.u_exit
            solver = prob = None
            self._lap_grad, self._vp_grad_w = {"h0": h0}, w
            try:
                chi2 = self._relative_chi2(orblib, None, gram=True, w=w)
                g = self._vp_acc.g
            finally:
                self._lap_grad = self._vp_grad_w = self._vp_acc = None
            gr = g + self._ridge_shift * w * col**2  # half-gradient incl. the ridge
            act = w > 0
            nu = float(np.median(gr[act]))
            gam = gr - nu
            gap_sc, gap_lin = _kkt_gap_bounds(g, w, col, self._ridge_shift, self.total_mass)
            gap = min(gap_sc, gap_lin)
            out = np.ones(n, bool)
            out[S] = False
            viol = np.flatnonzero(out & (gam < 0))
            p10, p90 = np.percentile(gr[act], [10, 90])
            rounds.append(
                {
                    "m": int(S.size),
                    "gap": gap,
                    "gap_sc": gap_sc,
                    "gap_lin": gap_lin,
                    "n_viol": int(viol.size),
                    "nu": nu,
                    "viol_rank": np.sort(rank[viol])[:100].tolist(),  # capped for the log
                    "viol_gam_min": float(gam[viol].min()) if viol.size else 0.0,
                    "nu_spread": float(p90 - p10),
                }
            )
            self.logger.info(f"working set: {rounds[-1]}")
            if gap <= tol or not viol.size:
                break
            S = np.union1d(S, viol)
        if gap > tol:
            self.logger.warning(f"working set: KKT gap {gap:.3g} > {tol:.3g} after {len(rounds)} rounds")
        return w, chi2, h0, rounds

    def _relative_pm_block(  # noqa: C901, PLR0912, PLR0915  # shortcut: numerical kernel, refactor after regression harness exists
        self,
        kins: Any,
        obs: np.ndarray,
        err: np.ndarray,
        orb: np.ndarray,
        ap0: int,
        prj_mass: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project a free per-aperture mean shift out of a relative PM set.

        1. Stores the per-orbit, per-aperture moments of the rebinned,
           UNSHIFTED orbit histograms in ``self.pm_moments[kins.name]``:
           ``n`` = sum of H_oa, ``mu`` = sum of v H_oa (2D), so the model mean
           is m_a(w) = w @ mu[:, a] / w @ n[:, a]. ``ap0`` places this call's
           apertures; a call with ap0 == 0 starts a new set.
        2. Whitens data and orbit rows by the errors and applies
           P_a = I - G (G'G)^-1 G' per aperture, G_a = smooth shift basis of
           the (shifted) data (``kinematics.pm_shift_basis``) / errors. The
           chi2 then ignores any shift of aperture a's mean (to first order).

        Returns ``(obs, err, orb)`` in the shapes received, err = 1.

        ``statistic: laplace`` (vp mode only; ``prj_mass`` = the apertures'
        MGE masses): the MODEL is shifted by the aperture's centre as for
        the diagonal statistic, the rows are ``Lt S H`` against ``Lt h0``
        and the linear term ``2 g' S H w`` goes to the accumulator. With
        ``vp["w_proj"]`` set the shift derivative ``D`` of the current model
        is profiled out (:func:`fitstat_pm.project_shift`): rows projected
        by ``P = I - G G^+``, ``G = Lt D``, and ``g`` replaced by ``gt``.

        Driver state (``NNLS._solve_relative``): with ``_pm_moments_only``
        only step 1 runs and the rows come back as zeros (pass 0); with
        ``_pm_freeze`` the whitened basis ``G`` and errors ``e`` stored by
        the previous projecting call are reused, so the orbit rows are
        bitwise those of that call and only the data rows change. With
        ``_pm_freeze_e`` only the errors ``e`` are reused and ``G`` is
        rebuilt from the current data (rebuild mode). Every
        projecting call also stores, per aperture, ``ghat`` = pinv(G) @ the
        unprojected whitened orbit rows (n_orbs, 2) and ``dhat`` = pinv(G) @
        the whitened data, so m-hat_a(w) = w @ ghat[:, a] - dhat[a].
        """
        n_orbs, n_ap, nvx, nvy = orb.shape
        vx, vy = kins.as_histogram2d().x
        moments_only = getattr(self, "_pm_moments_only", False)
        freeze = getattr(self, "_pm_freeze", False)
        freeze_e = getattr(self, "_pm_freeze_e", False)
        profile = getattr(self, "_pm_profile", False)
        w_prev = getattr(self, "_pm_profile_w", None)
        vp = getattr(self, "_pm_vp", None)
        xedg = kins.as_histogram2d().xedg
        if ap0 == 0 and not (freeze or freeze_e):
            n_all = kins.n_spatial_bins
            self.pm_moments[kins.name] = {
                "n": np.zeros((n_orbs, n_all)),
                "mu": np.zeros((n_orbs, n_all, 2)),
                "G": np.zeros((n_all, nvx * nvy, 2)),
                "e": np.ones((n_all, nvx * nvy)),
                "ghat": np.zeros((n_orbs, n_all, 2)),
                "dhat": np.zeros((n_all, 2)),
                "s": np.zeros((n_all, 2)),
            }
        mom = self.pm_moments[kins.name]
        obs = np.reshape(obs, (n_ap, nvx, nvy))
        err = np.reshape(err, (n_ap, nvx, nvy))
        # pass 0 returns zero rows (np.zeros pages stay unbacked until used)
        alloc = np.zeros if moments_only else np.empty
        obs_out = alloc((n_ap, nvx * nvy))
        # new array (orb may be a view of the orbit library); keep its dtype
        dt = orb.dtype
        orb_out = alloc((n_orbs, n_ap, nvx * nvy), dtype=dt)
        # One aperture at a time, so every array op sees the same shapes and
        # layout however the caller grouped the apertures: numpy reductions
        # and BLAS are not bitwise stable across shapes, and the five read
        # paths must agree exactly.
        lap = kins.statistic == "laplace"
        if lap and (vp is None and not moments_only):
            raise ValueError(f"{kins.name}: statistic 'laplace' with relative: True needs pm_recentre_mode: vp.")
        if lap and not moments_only:
            acc = getattr(self, "_lap_acc", None)
            if acc is None:
                raise ValueError(
                    f"{kins.name}: statistic 'laplace' needs weight_solver_settings "
                    "gram_blockwise: True (its linear term lives in the Gram path)."
                )
            lin = np.zeros(n_orbs)
        for a in range(n_ap):
            h = np.ascontiguousarray(orb[:, a])  # (o, vx, vy), unshifted
            sx = h.sum(axis=2, dtype=np.float64)  # (o, vx)
            sy = h.sum(axis=1, dtype=np.float64)  # (o, vy)
            mom["n"][:, ap0 + a] = sx.sum(axis=1)
            mom["mu"][:, ap0 + a, 0] = sx @ vx
            mom["mu"][:, ap0 + a, 1] = sy @ vy
            if moments_only:
                continue
            if vp is not None:
                # vp mode: the MODEL is shifted by the aperture's centre, the
                # data and errors stay on their own grid, so these rows are
                # exactly those of the objective the centres are fitted to
                n = kins.n_spatial_bins
                e = err[a].ravel()
                for key, wv in vp["capture"].items():
                    vp["H"].setdefault((kins.name, key), np.zeros((n, nvx, nvy)))[ap0 + a] = (
                        wv @ h.reshape(n_orbs, -1)
                    ).reshape(nvx, nvy)
                vp["D"].setdefault(kins.name, np.zeros((n, nvx, nvy)))[ap0 + a] = obs[a]
                vp["E"].setdefault(kins.name, np.zeros((n, nvx, nvy)))[ap0 + a] = err[a]
                if vp.get("lib") is not None:
                    # keep the unshifted orbit histograms, sparse (cells, orbits)
                    hT = h.reshape(n_orbs, -1).T
                    cell, o = np.nonzero(hT)
                    vp["lib"][(kins.name, ap0 + a)] = (
                        hT[cell, o],
                        o.astype(np.int32),
                        np.bincount(cell, minlength=hT.shape[0]),
                    )
                cx, cy = vp["centre"][kins.name][ap0 + a]
                Sx = dyn_kin.pm_shift_matrix(xedg[0], cx)
                Sy = dyn_kin.pm_shift_matrix(xedg[1], cy)
                # two plain GEMMs over all orbits (a broadcast matmul of 23x23
                # matrices is ~10x slower at 45k orbits)
                hs = (
                    (Sx.astype(dt) @ h.transpose(1, 0, 2).reshape(nvx, -1))
                    .reshape(nvx, n_orbs, nvy)
                    .transpose(1, 0, 2)
                    .reshape(-1, nvy)
                )
                hs = (hs @ Sy.T.astype(dt)).reshape(n_orbs, -1)
                D = None
                if vp.get("w_proj") is not None:
                    # curvature rebuild: the shift derivative of the current
                    # model at this centre (variable projection), cells x 2
                    Ha = (vp["w_proj"] @ h.reshape(n_orbs, -1)).reshape(nvx, nvy)
                    dc = 0.01 * min(np.diff(xedg[0]).min(), np.diff(xedg[1]).min())
                    D = np.stack(
                        [
                            (dyn_kin.pm_shift_matrix(xedg[0], cx + dc) - dyn_kin.pm_shift_matrix(xedg[0], cx - dc))
                            @ Ha
                            @ Sy.T,
                            Sx
                            @ Ha
                            @ (dyn_kin.pm_shift_matrix(xedg[1], cy + dc) - dyn_kin.pm_shift_matrix(xedg[1], cy - dc)).T,
                        ],
                        -1,
                    ).reshape(-1, 2) / (2 * dc)
                if kins.statistic == "laplace":
                    Lt, g, h0 = kins.laplace_terms(ap0 + a, float(prj_mass[a]))
                    o = Lt @ h0
                    rows = hs.astype(np.float64) @ Lt.T
                    if D is not None:
                        G, Gp, g = fitstat_pm.project_shift(Lt, g, D)
                        rows = fitstat_pm.project_rows(rows, G, Gp)
                        o = o - G @ (Gp @ o)
                    lin += hs @ g
                    obs_out[a] = o
                    orb_out[:, a] = rows
                    continue
                hs = hs / e.astype(dt)
                o = obs[a].ravel() / e
                if D is not None:
                    Q = np.linalg.qr(D / e[:, None])[0]
                    hs -= (hs @ Q.astype(dt)) @ Q.T.astype(dt)
                    o = o - Q @ (Q.T @ o)
                obs_out[a] = o
                orb_out[:, a] = hs
                continue
            if profile:
                # no projection: whitened rows at frozen errors, so the Gram
                # stays fixed; the centre is fitted per aperture instead
                e = mom["e"][ap0 + a] if freeze else err[a].ravel()
                mom["e"][ap0 + a] = e
                if w_prev is not None:
                    o = obs[a]
                    H = (w_prev @ h.reshape(n_orbs, -1)).reshape(nvx, nvy)
                    s = self._pm_fit_shift(kins, H, o, e.reshape(nvx, nvy))
                    mom["s"][ap0 + a] = s
                    if self._pm_profile_move:
                        # a shift reversing the last move is a 2-cycle (seen
                        # in ~1% of central i44 bins): move half-way instead
                        sp = self._pm_s_prev.get(kins.name)
                        if sp is not None and s @ sp[ap0 + a] < 0:
                            s = 0.5 * s
                        c = self._pm_centre[kins.name][ap0 + a] + s
                        self._pm_centre[kins.name][ap0 + a] = c
                        d0 = kins.data_unshifted["PM_2dhist"][ap0 + a]
                        new = kins.shift_histograms(d0[None], xedg, -c[None])[0]
                        tot = new.sum()
                        if tot > 0:  # data scaled by projected mass, as obs
                            o = new * (o.sum() / tot)
                    obs[a] = o
                obs_out[a] = obs[a].ravel() / e
                orb_out[:, a] = h.reshape(n_orbs, -1) / e.astype(dt)
                continue
            if freeze:
                e, G = mom["e"][ap0 + a], mom["G"][ap0 + a]
            else:
                e = mom["e"][ap0 + a] if freeze_e else err[a].ravel()
                G = dyn_kin.pm_shift_basis(obs[a][None], vx, vy)[0]
                G = G.reshape(-1, 2) / e[:, None]
                mom["e"][ap0 + a], mom["G"][ap0 + a] = e, G
            G_pinv = np.linalg.pinv(G)  # (2, k); rank-safe (G'G)^-1 G'
            d = obs[a].ravel() / e
            gd = G_pinv @ d
            mom["dhat"][ap0 + a] = gd
            obs_out[a] = d - G @ gd
            h = h.reshape(n_orbs, -1) / e.astype(dt)
            gh = h @ G_pinv.T.astype(dt)
            mom["ghat"][:, ap0 + a] = gh
            h -= gh @ G.T.astype(dt)
            orb_out[:, a] = h
        if lap and not moments_only:
            acc.add_linear(lin)
        return obs_out, np.ones_like(obs_out), orb_out.reshape(n_orbs, n_ap, nvx, nvy)

    def _rotation_blocks(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """``[(set name, A, b)]``: whitened :class:`RotationRows` rows of the
        relative PM sets. Uses ``self.pm_moments``, so it must run after the
        sets' reads in the same build."""
        out = []
        ap0 = 0
        stars = self.system.get_unique_triaxial_visible_component()
        for kins in stars.kinematic_data:
            n_ap = kins.n_spatial_bins
            rot = getattr(kins, "rotation_rows", None)
            if rot is not None:
                A, b = rot.rows(self.pm_moments[kins.name]["mu"], self._rotation_mass(kins, ap0))
                out.append((kins.name, A, b))
            ap0 += n_ap
        return out

    def _rotation_mass(self, kins: Any, ap0: int) -> np.ndarray:
        """M_a (n_ap,) normalising ``kins.rotation_rows``: the frozen pass-0
        model mass once ``_solve_relative`` has set it (normalisation
        'pass0'), else the MGE projected mass (pass 0, or 'mge')."""
        m = getattr(self, "_rot_mass", {}).get(kins.name)
        if m is None or kins.rotation_rows.normalisation == "mge":
            m = self.projected_masses[ap0 : ap0 + kins.n_spatial_bins]
        return m

    def _pm_model_mean(self, name: str, w: Float[np.ndarray, " o"]) -> Float[np.ndarray, "a 2"]:
        """m_a(w) = w @ mu_a / w @ n_a, (n_ap, 2); 0 where w @ n_a = 0"""
        mom = self.pm_moments[name]
        num = np.einsum("o,oak->ak", w, mom["mu"])
        den = (w @ mom["n"])[:, None]
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    @staticmethod
    def _pm_dsq_over_sigsq(kins: Any, delta: Float[np.ndarray, "a 2"]) -> Float[np.ndarray, " a"]:
        """delta' C^-1 delta per aperture, C = covariance of the set's
        current (shifted) data histogram; for an isotropic C, |delta|^2 /
        sigma^2. The shift's second-order bias on sigma^2 is ~delta^2."""
        h = np.clip(np.asarray(kins.data["PM_2dhist"], dtype=float), 0, None)
        vx, vy = kins.as_histogram2d().x
        v = np.stack(np.meshgrid(vx, vy, indexing="ij"), -1)
        n = h.sum(axis=(1, 2))
        n = np.where(n > 0, n, 1.0)
        mu = np.einsum("axy,xyk->ak", h, v) / n[:, None]
        dv = v[None] - mu[:, None, None]
        cov = np.einsum("axy,axyk,axyl->akl", h, dv, dv) / n[:, None, None]
        return np.einsum("ak,akl,al->a", delta, np.linalg.pinv(cov), delta)

    @staticmethod
    def _vp_fit_centres(
        xedg: tuple[np.ndarray, np.ndarray],
        H: Float[np.ndarray, "a x y"],
        D: Float[np.ndarray, "a x y"],
        E: Float[np.ndarray, "a x y"],
        c0: Float[np.ndarray, "a 2"],
        scan: bool,  # noqa: FBT001  # signature frozen
    ) -> tuple[Float[np.ndarray, "a 2"], Float[np.ndarray, " a"]]:
        """Per aperture a, the centre c minimising
        f_a(c) = sum(((H_a shifted by -c) - D_a) / E_a)^2: the MODEL is shifted,
        the data D and errors E stay on their own grid. Nelder-Mead from
        c0[a]; with ``scan`` also from the best point of a +-3-cell grid
        around c0[a] (half-cell steps), since chi2_a(c) can have a side
        minimum about one cell off. Returns (c (n_ap, 2), f (n_ap,))."""
        ex, ey = xedg
        dv = min(np.diff(ex).min(), np.diff(ey).min())
        grid = np.arange(-6, 7) * 0.5 * dv
        S = dyn_kin.pm_shift_matrix
        c_out, f_out = np.empty_like(c0, dtype=float), np.empty(len(c0))
        for a in range(len(c0)):
            Ha, Da, inv = H[a], D[a], 1.0 / E[a]

            def f(c: np.ndarray) -> float:
                return float((((S(ex, c[0]) @ Ha @ S(ey, c[1]).T - Da) * inv) ** 2).sum())  # noqa: B023  # used within this iteration

            starts = [np.asarray(c0[a], float)]
            if scan:
                Sy = [S(ey, c0[a][1] + g).T for g in grid]
                fg = np.array(
                    [
                        [float((((SxH @ sy - Da) * inv) ** 2).sum()) for sy in Sy]
                        for SxH in (S(ex, c0[a][0] + g) @ Ha for g in grid)
                    ]
                )
                i, j = np.unravel_index(fg.argmin(), fg.shape)
                starts.append(starts[0] + np.array([grid[i], grid[j]]))
            best = (np.inf, None)
            for s in starts:
                d = 0.1 * dv
                r = optimize.minimize(
                    f,
                    s,
                    method="Nelder-Mead",
                    options={
                        "xatol": 1e-4,
                        "fatol": 1e-8,
                        "initial_simplex": np.array([s, s + [d, 0.0], s + [0.0, d]]),  # noqa: RUF005  # s is an ndarray: elementwise +
                    },
                )
                fs = f(s)
                cand = (r.fun, r.x) if r.fun < fs else (fs, s)
                if cand[0] < best[0]:
                    best = cand
            f_out[a], c_out[a] = best
        return c_out, f_out

    def _solve_relative_vp(  # noqa: C901, PLR0913, PLR0915  # shortcut: numerical kernel, refactor after regression harness exists
        self,
        orblib: Any,
        gram: bool,  # noqa: FBT001  # signature frozen
        prob: dict[str, Any],
        solver: Any,
        w: Float[np.ndarray, " o"],
        c0: dict[str, np.ndarray],
        rel: list[Any],
        max_rounds: int,
        chi2_tol: float,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any], str]:
        """``pm_recentre_mode: vp``: minimise one objective over the weights
        and every relative aperture's centre c,
        Phi(w) = min_c chi2(w, c) + ridge(w), where chi2(w, c) has the MODEL
        histograms shifted by c and the data and errors fixed on their own
        grid (no frame dependence, no regridding of noisy data). Variable
        projection with the curvature frozen at the start: from the pass-0
        weights ``w`` the centres are fitted (one read), then one full build
        gives P at those weights and centres with the shift derivative of
        the current model projected out (so the centres are eliminated); P
        is the fixed Hessian. Each step takes the exact gradient at (w, c)
        from one rhs-only read, solves the QP with that P, reads the model
        histograms of the step direction and the exact chi2 along it, and
        line-searches Phi on [0, 1] with the centres refitted at every trial.
        Phi can only fall; the limit is a stationary point of Phi whatever
        the curvature, so it does not depend on when the iteration stops.
        Stops when a step lowers Phi by less than ``chi2_tol`` and so does
        the geometric tail estimated from the last two gains, when the line
        search finds no descent, or after ``max_rounds`` steps.
        (A P frozen at a data-template projection about the start centres,
        as in pass 1 of the other modes, made the steps shrink only ~x0.75
        each at full scale; built at the fitted centres it converges in 2-3
        steps on the toy from every start.) ``prob``: pass 0's problem, the
        base of the rhs-only reads and of the in-memory objective below;
        ``solver``: None.

        The first read also keeps the relative sets' orbit histograms in
        memory (:mod:`dynamite.vp_polish`, ~7 GB at full omega Cen scale).
        From them Phi's ridge lam ||w col0||^2 is taken from the data alone
        (:meth:`vp_polish.VPPolish.data_ridge`: pass 1's col0 and lam), so
        Phi does not depend on the start. With ``pm_recentre_max_rounds: 0``
        no vp step is taken and the 80-min curvature build is skipped. With
        ``pm_vp_polish_maxfun`` > 0, L-BFGS-B on the in-memory Phi follows
        (seconds per evaluation instead of a library read per step); it stops
        when the best Phi falls by less than ``pm_vp_polish_tol`` (default
        0.1) over ``pm_vp_polish_window`` (default 20) evaluations; the
        history is ``polish_phi``, the stop reason ``polish_<reason>``.

        Returns (w, c {set: (n_ap, 2)}, history dict, stop reason).
        """
        cur = {"prob": prob}  # pass 0's problem: the base of rhs-only reads
        c = {k.name: np.array(c0[k.name], float) for k in rel}
        xedg = {k.name: k.as_histogram2d().xedg for k in rel}
        for k in rel:  # data back on their own grid; the model moves instead
            k.shift_data(np.zeros((k.n_spatial_bins, 2)))
        vp = self._pm_vp = {"centre": c, "capture": {}, "H": {}, "D": {}, "E": {}}

        def read(
            capture: dict[str, np.ndarray] | None = None,
            grad_w: np.ndarray | None = None,
            line: tuple[np.ndarray, np.ndarray] | None = None,
        ) -> tuple[dict[str, dict[str, Any]], np.ndarray | None, np.ndarray | None]:
            vp["capture"], vp["H"] = capture or {}, {}
            self._vp_grad_w, self._vp_line = grad_w, line
            p = self._relative_build(orblib, gram, rhs_from=cur["prob"])
            self._vp_grad_w = self._vp_line = None
            H = {k.name: {key: vp["H"][(k.name, key)] for key in vp["capture"]} for k in rel}
            if gram:
                acc, self._vp_acc = getattr(self, "_vp_acc", None), None
                if acc is None:  # neither gradient nor line asked for
                    return H, None, None
                return H, acc.g, acc.line_q
            A, b = p["A"][1:], p["b"][1:]  # row 0 is the QP's equality
            g = None if grad_w is None else A.T @ (A @ grad_w - b)
            q = None
            if line is not None:
                r, d = A @ line[0] - b, A @ line[1]
                q = np.array([r @ r, r @ d, d @ d])
            return H, g, q

        def fit(
            Hm: dict[str, np.ndarray],
            cs: dict[str, np.ndarray],
            scan: bool,  # noqa: FBT001  # local helper, as written
        ) -> tuple[float, dict[str, np.ndarray]]:  # profiled PM chi2 at model histograms Hm
            out, tot = {}, 0.0
            for nm in Hm:  # noqa: PLC0206  # as written
                out[nm], f = self._vp_fit_centres(xedg[nm], Hm[nm], vp["D"][nm], vp["E"][nm], cs[nm], scan)
                tot += float(f.sum())
            return tot, out

        def ridge(wv: np.ndarray) -> float:
            return lam * float(((wv * col0) ** 2).sum())

        vp["lib"] = {}  # the first read also keeps the orbit histograms
        H, _, _ = read(capture={"w": w})
        Hk = {nm: h["w"] for nm, h in H.items()}
        pm, c = fit(Hk, c, scan=True)
        vp["centre"] = c
        pol = self._vp_polish_problem(prob, gram, vp.pop("lib"), vp["D"], vp["E"], xedg)
        try:  # hand the read's freed heap (~5 GB at omega Cen) back to the OS  # noqa: SIM105  # as written
            ctypes.CDLL(None).malloc_trim(0)
        except (OSError, AttributeError):  # not glibc
            pass
        # Phi's ridge lam ||w col0||^2 from the data alone, so Phi is the same
        # function whatever the start (it used to come from the curvature
        # build below, at the pass-0 weights and their fitted centres)
        if self.ridge_lambda > 0:
            pol.lam, pol.col0 = pol.data_ridge(c0, self.ridge_lambda, self.nnls_dtype)
        lam, col0 = pol.lam, pol.col0
        hist = {"phi": [], "t": [], "gain": [], "c": [c]}
        stop = "max_rounds"
        if max_rounds > 0:  # P at these weights and centres: one full build
            cur["prob"] = None
            vp["capture"], vp["w_proj"] = {}, w
            cur["prob"] = self._relative_build(orblib, gram)
            vp["w_proj"] = None
        else:
            hist["phi"].append(pol.phi(w, c, scan=False, grad=False)["phi"])
        for it in range(1, max_rounds + 1):
            p = cur["prob"]
            _, g, _ = read(grad_w=w)
            # QP = 1/2 (b - b_k)'P(b - b_k) + grad'(b - b_k), b = w col / b_max:
            # P (its own ridge included) is only the metric; grad is Phi's
            beta = w * p["col"] / p["b_max"]
            q = (g + lam * col0**2 * w) / (p["col"] * p["b_max"]) - p["P"] @ beta
            wn, solver = self._relative_qp(dict(p, q=q), warm=solver)
            dw = wn - w
            H, _, lq = read(capture={"dw": dw}, line=(w, dw))
            Hd = {nm: h["dw"] for nm, h in H.items()}
            # exact chi2 of the non-PM rows along t: all rows at fixed c minus
            # the PM rows at fixed c (both quadratic in t)
            pq = np.zeros(3)
            for nm in Hk:
                ex, ey = xedg[nm]
                for a, (cx, cy) in enumerate(c[nm]):
                    Sx, Sy = (dyn_kin.pm_shift_matrix(ex, cx), dyn_kin.pm_shift_matrix(ey, cy))
                    inv = 1.0 / vp["E"][nm][a]
                    r = (Sx @ Hk[nm][a] @ Sy.T - vp["D"][nm][a]) * inv
                    d = (Sx @ Hd[nm][a] @ Sy.T) * inv
                    pq += ((r * r).sum(), (r * d).sum(), (d * d).sum())
            other = lq - pq
            cache = {}

            def phi(t: float) -> float:
                t = float(t)
                if t not in cache:  # noqa: B023  # phi is only called within this iteration
                    f, cs = fit({nm: Hk[nm] + t * Hd[nm] for nm in Hk}, c, scan=False)  # noqa: B023  # phi is only called within this iteration
                    cache[t] = (other[0] + 2 * t * other[1] + t * t * other[2] + f + ridge(w + t * dw), cs)  # noqa: B023  # phi is only called within this iteration
                return cache[t][0]  # noqa: B023  # phi is only called within this iteration

            if it == 1:
                hist["phi"].append(phi(0.0))
            r = optimize.minimize_scalar(phi, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-3})
            t = min((1.0, float(r.x)), key=phi)
            if phi(t) >= hist["phi"][-1]:
                stop = "no_descent"
                break
            w = w + t * dw
            Hk = {nm: Hk[nm] + t * Hd[nm] for nm in Hk}
            pm, c = fit(Hk, cache[t][1], scan=True)
            vp["centre"] = c
            phi_new = other[0] + 2 * t * other[1] + t * t * other[2] + pm + ridge(w)
            gain = hist["phi"][-1] - phi_new
            hist["phi"].append(phi_new)
            hist["t"].append(t)
            hist["gain"].append(gain)
            hist["c"].append(c)
            # gains shrinking by rho per step leave ~gain rho / (1 - rho) to
            # gain: a small step on a slow tail is not convergence
            g_prev = hist["gain"][-2] if len(hist["gain"]) > 1 else np.inf
            rho = gain / g_prev if g_prev > 0 else 0.0
            tail = gain * rho / (1 - rho) if rho < 1 else np.inf
            self.logger.info(
                f"relative PM: vp step {it}: t {t:.3f}, Phi {phi_new:.8g}, gain {gain:.4g}, tail ~{tail:.3g}"
            )
            if gain < chi2_tol and tail < chi2_tol:
                stop = "chi2_tol"
                break
        maxfun = int(self.settings.get("pm_vp_polish_maxfun", 0))
        if maxfun > 0:
            cur["prob"] = None  # the QP's P is not needed any more
            r = pol.phi(w, c, scan=False, grad=False)
            self.logger.info(f"relative PM: vp polish from Phi {r['phi']:.8g} (vp's {hist['phi'][-1]:.8g})")
            w, c, ph, pstop = pol.run(
                w,
                c,
                maxfun,
                float(self.settings.get("pm_vp_polish_tol", 0.1)),
                int(self.settings.get("pm_vp_polish_window", 20)),
            )
            vp["centre"] = c
            hist["polish_phi"] = ph["phi"]
            hist["c"].append(c)
            stop = f"polish_{pstop}"
        return w, c, hist, stop

    def _solve_relative_vp_laplace(  # noqa: PLR0913  # signature frozen (behaviour-preserving lint pass)
        self,
        orblib: Any,
        gram: bool,  # noqa: FBT001  # signature frozen
        prob: dict[str, Any],
        solver: Any,
        w: Float[np.ndarray, " o"],
        c0: dict[str, np.ndarray],
        rel: list[Any],
        max_rounds: int,
        chi2_tol: float,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any], str]:
        """``pm_recentre_mode: vp`` for ``statistic: laplace`` sets.

        Same model-shifting frame as :meth:`_solve_relative_vp` (data and
        stars fixed on their own grid, centres ``c`` on the model), but a
        plain alternation instead of its exact-gradient line search, which
        is written for the diagonal statistic: each round fits every
        aperture's centre to the model at ``w`` (one rhs-only read, then
        ``_vp_fit_centres``: the DIAGONAL chi2 of the veldist histogram
        against the shifted model, not the Laplace statistic), rebuilds
        the rows with the shift derivative of that model projected out
        (:func:`fitstat_pm.project_shift`, ``vp["w_proj"] = w``) and
        re-solves. Stops when a round changes the total chi2 by less than
        ``chi2_tol`` or after ``max_rounds`` rounds. The projection is
        linearised at ``w``, so the phi of different rounds are not strictly
        comparable and need not fall monotonically. Each round is a full
        library read and Gram build. No re-expansion of h0 and no
        in-memory polish (refused). The final chi2 read (unprojected rows
        at the fitted centres) is the Laplace statistic of the model
        shifted to c. Returns ``(w, c, history, stop)`` as the diagonal one.
        """
        if int(self.settings.get("pm_vp_polish_maxfun", 0)) > 0:
            raise ValueError("pm_vp_polish_maxfun needs the diagonal statistic.")
        c = {k.name: np.array(c0[k.name], float) for k in rel}
        xedg = {k.name: k.as_histogram2d().xedg for k in rel}
        for k in rel:  # data back on their own grid; the model moves instead
            k.shift_data(np.zeros((k.n_spatial_bins, 2)))
        vp = self._pm_vp = {"centre": c, "capture": {}, "H": {}, "D": {}, "E": {}}
        hist = {"phi": [], "c": [c]}
        stop = "max_rounds"
        for it in range(max_rounds + 1):
            vp["capture"], vp["H"], vp["w_proj"] = {"w": w}, {}, None
            self._relative_build(orblib, gram, rhs_from=prob)  # captures H(w)
            c = {
                nm: self._vp_fit_centres(xedg[nm], vp["H"][(nm, "w")], vp["D"][nm], vp["E"][nm], c[nm], scan=True)[0]
                for nm in c
            }
            vp["centre"] = c
            vp["capture"], vp["w_proj"] = {}, w
            p = self._relative_build(orblib, gram)
            w_new, solver = self._relative_qp(p, warm=solver)
            phi = self._relative_chi2_total(p, w_new)
            self.logger.info(f"relative PM: vp-laplace round {it}: chi2 {phi:.8g}")
            gain = hist["phi"][-1] - phi if hist["phi"] else np.inf
            hist["phi"].append(phi)
            hist["c"].append(c)
            w = w_new
            if abs(gain) < chi2_tol:
                stop = "chi2_tol"
                break
        vp["w_proj"] = None  # the final chi2 read: unprojected, at the fitted c
        return w, c, hist, stop

    def _vp_polish_problem(
        self,
        prob: dict[str, Any],
        gram: bool,  # noqa: FBT001  # signature frozen
        lib: dict[tuple[str, int], Any],
        D: dict[str, np.ndarray],
        E: dict[str, np.ndarray],
        xedg: dict[str, Any],
    ) -> Any:
        """:class:`vp_polish.VPPolish` from vp's first read (``lib``: per
        (set, aperture) the sparse unshifted orbit histograms) and pass 0's
        problem ``prob``, whose rows are all but the relative PM rows, with
        the rotation rows at the MGE mass: those are swapped for vp's."""
        from dynamite.vp_polish import VPPolish  # noqa: PLC0415  # lazy import, as written

        if gram:
            gp = prob["gp"]
            G, v, b_sq = gp.G, gp.v, gp.b_sq_rest
        else:
            A, b = prob["A"][1:], prob["b"][1:]
            G, v, b_sq = A.T @ A, A.T @ b, float(b @ b)
        sets = {}
        for nm in D:  # noqa: PLC0206  # as written
            n_ap, nvx, nvy = D[nm].shape
            indptr = np.zeros(n_ap * nvx * nvy + 1, dtype=np.int64)
            np.cumsum(np.concatenate([lib[(nm, a)][2] for a in range(n_ap)]), out=indptr[1:])
            # filled piece by piece as the pieces are freed: np.empty pages
            # only become resident when written, so there is never a second
            # full copy (no concatenate)
            data = np.empty(indptr[-1], dtype=np.float64)
            idx = np.empty(indptr[-1], dtype=np.int32)
            k = nvx * nvy
            for a in range(n_ap):
                val, o, _ = lib.pop((nm, a))
                i0, i1 = indptr[a * k], indptr[(a + 1) * k]
                data[i0:i1], idx[i0:i1] = val, o
                del val, o
            if indptr[-1] < np.iinfo(np.int32).max:
                indptr = indptr.astype(np.int32)
            L = sparse.csc_matrix((data, idx, indptr), shape=(len(v), indptr.size - 1))
            sets[nm] = {"L": L, "D": D[nm], "E": E[nm], "xedg": xedg[nm]}
        rot_mass, self._rot_mass = self._rot_mass, {}
        old = self._rotation_blocks()
        self._rot_mass = rot_mass
        rot = [(A_old, A_new, b) for (_, A_old, _), (_, A_new, b) in zip(old, self._rotation_blocks(), strict=False)]
        return VPPolish(sets, G, v, b_sq, rot, self.total_mass, self.logger)

    @staticmethod
    def _pm_fit_shift(
        kins: Any, H: Float[np.ndarray, "x y"], obs: Float[np.ndarray, "x y"], e: Float[np.ndarray, "x y"]
    ) -> Float[np.ndarray, " 2"]:
        """s (2,) minimising sum(((H shifted by -s) - obs) / e)^2: the exact
        (not linearised) offset of model histogram ``H`` from data ``obs``,
        so data at centre c + s match H. Local search from s = 0 (the current
        centre), capped at half a velocity cell: in apertures where the chi2
        is flat in s (the centre, where nothing else pins the mean) a global
        start (the mean difference) lands on a different far minimum each
        round and the rounds never settle."""
        xedg = kins.as_histogram2d().xedg
        cap = 0.5 * min(np.diff(xedg[0]).min(), np.diff(xedg[1]).min())
        ok = e > 0
        inv = np.where(ok, 1.0 / np.where(ok, e, 1.0), 0.0)

        def f(s: np.ndarray) -> float:
            Hs = kins.shift_histograms(H[None], xedg, s[None])[0]
            return float((((Hs - obs) * inv) ** 2).sum())

        d = 0.1 * cap
        r = optimize.minimize(
            f,
            np.zeros(2),
            method="Nelder-Mead",
            options={"xatol": 1e-5, "fatol": 1e-9, "initial_simplex": np.array([[0.0, 0.0], [d, 0.0], [0.0, d]])},
        )
        s = r.x if r.fun < f(np.zeros(2)) else np.zeros(2)
        n = np.hypot(*s)
        return s * (cap / n) if n > cap else s

    def _pm_shift_factor(self, rel: list[Any]) -> np.ndarray:
        """``U'`` (2 n_ap, n_orbs), F-order, over the relative sets ``rel``:
        U U' = sum_a ghat_a (G_a'G_a) ghat_a' = sum_a h_a' G_a G_a^+ h_a,
        the part of the unprojected (whitened) Gram that the last projecting
        build removed (``pm_moments`` ``ghat`` and ``G``)."""
        parts = []
        for k in rel:
            mom = self.pm_moments[k.name]
            lam, V = np.linalg.eigh(np.einsum("akc,akd->acd", mom["G"], mom["G"]))
            R = V * np.sqrt(np.clip(lam, 0, None))[:, None, :]  # R R' = G'G
            parts.append(np.einsum("oac,acd->ado", mom["ghat"], R).reshape(-1, mom["ghat"].shape[0]))
        return np.asfortranarray(np.concatenate(parts))

    def _relative_rank_update(self, orblib: Any, prob: dict[str, Any], rel: list[Any]) -> dict[str, Any]:
        """Gram-path build at a new centre without a new dsyrk over the rows.

        With the relative sets' errors frozen (``_pm_freeze_e``), the
        unprojected Gram K does not depend on the centre and the projected
        Gram is K - U U' (:meth:`_pm_shift_factor`). So the new raw Gram is
        the previous one (``prob``, which must carry ``U``) + U_old U_old' -
        U_new U_new': two rank-(2 n_ap) updates, done in place in the old raw
        Gram's buffer. The rows are read once, rhs-only, for v, b and the new
        G and ghat. ``prob`` is emptied (its P is dropped before the new one
        is formed). Returns a problem dict as :meth:`_relative_build`.
        """
        gp = self.construct_gram_and_rhs_blockwise(orblib, rhs_only=True)
        U = self._pm_shift_factor(rel)
        G, U_old = prob["gp"].G, prob["U"]
        prob.clear()  # drops the old P (the caller holds no other reference)
        G = dsyrk(1.0, U_old, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
        del U_old
        G = dsyrk(-1.0, U, beta=1.0, c=G, trans=1, lower=0, overwrite_c=1)
        acc = NormalEquationAccumulator(G.shape[0], rhs_only=True)
        acc.G, acc.v, acc.b_max = G, gp.v, gp.b_max
        P, q, col, b_max = acc.finalize()
        self._ridge_shift = _apply_diagonal_ridge(P, self.ridge_lambda)
        gp = gp._replace(P=P, q=q, col_norm=col, b_max=b_max, G=G)
        return {"gp": gp, "P": P, "q": q, "col": col, "b_max": b_max, "U": U}

    def _relative_build(
        self,
        orblib: Any,
        gram: bool,  # noqa: FBT001  # signature frozen
        rhs_from: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """One build of the relative-PM problem (plus rotation rows).

        Returns a dict: ``A``/``b`` (materialized path) and/or ``P``/``q``/
        ``col``/``b_max`` (QP solvers), ``gp`` (Gram path). With
        ``rhs_from`` (a previous build, under ``_pm_freeze``) only the
        right-hand side is rebuilt; ``P``, ``col`` and ``b_max`` are reused,
        so the QP matrix is unchanged.
        """
        if gram:
            gp = self.construct_gram_and_rhs_blockwise(orblib, rhs_only=rhs_from is not None)
            if rhs_from is None:
                self._ridge_shift = _apply_diagonal_ridge(gp.P, self.ridge_lambda, gp.p_diag_mean)
                return {"gp": gp, "P": gp.P, "q": gp.q, "col": gp.col_norm, "b_max": gp.b_max}
            col, b_max = rhs_from["col"], rhs_from["b_max"]
            q = -gp.v / (col * b_max)
            return dict(rhs_from, q=q, gp=rhs_from["gp"]._replace(q=q, v=gp.v, b_sq_rest=gp.b_sq_rest))
        A, b = self.construct_nnls_matrix_and_rhs(orblib)
        rot = self._rotation_blocks()
        if rot:
            A = np.vstack([A] + [r[1] for r in rot])
            b = np.concatenate([b] + [r[2] for r in rot])
        prob = {"A": A, "b": b}
        if self.nnls_solver == "scipy":
            return prob
        # QP from the materialized A, scaled as in solve()
        if rhs_from is None:
            col = np.linalg.norm(A[1:], axis=0)
            col[col == 0] = 1.0
            b_max = np.max(np.abs(b[1:])) or 1.0
            An = A[1:] / col
            P = An.T @ An
            self._ridge_shift = _apply_diagonal_ridge(P, self.ridge_lambda)
        else:
            P, col, b_max = (rhs_from[k] for k in ("P", "col", "b_max"))
        q = -((A[1:] / col).T @ (b[1:] / b_max))
        return dict(prob, P=P, q=q, col=col, b_max=b_max)

    @staticmethod
    def _relative_chi2_total(prob: dict[str, Any], w: Float[np.ndarray, " o"]) -> float:
        """Total chi2 of all rows at ``w`` for the problem's current right-hand
        side: ``||A w - b||^2``, or on the Gram path ``w'Gw - 2 w'v + ||b||^2``
        plus the total-mass row (``G``, ``v`` raw, as in :class:`GramProblem`)."""
        if "A" in prob:
            r = prob["A"] @ w - prob["b"]
            return float(r @ r)
        gp = prob["gp"]
        return float(w @ (gp.G @ w) - 2 * w @ gp.v + gp.b_sq_rest + (gp.row0_vec @ w - gp.b0) ** 2)

    def _relative_qp(
        self,
        prob: dict[str, Any],
        warm: Any = None,
        consume_p: bool = False,  # noqa: FBT001, FBT002  # signature frozen
    ) -> tuple[np.ndarray, Any]:
        """Solve one built problem; returns ``(weights, solver or None)``.

        ``warm``: the solver of the previous pass. ADMM restarts from its
        (z, u); scipy's nnls and cvxopt's coneqp take no warm start here and
        re-solve from scratch. ``consume_p`` (float64 ADMM only): factor P
        in its own buffer (no second p x p copy); P is garbage afterwards,
        so its references in ``prob`` are dropped and the buffer is freed
        with the solver.
        """
        if "P" not in prob:  # scipy, as in solve()
            A, b = prob["A"], prob["b"]
            A_max = np.max(np.abs(A), axis=0)
            b_max = np.max(np.abs(b))
            x, _ = optimize.nnls(A / A_max, b / b_max)
            return x * b_max / A_max, None
        eq = {"eq_coeff": prob["b_max"] / prob["col"], "eq_rhs": self.total_mass, "logger": self.logger}
        if self.nnls_solver == "admm":
            solver = AdmmNonNegSolver(
                prob["P"],
                prob["q"],
                rho=self.admm_rho,
                alpha=self.admm_alpha,
                max_iters=self.admm_max_iters,
                tol=self.admm_tol,
                precision=self.admm_precision,
                z0=None if warm is None else warm.z_exit,
                u0=None if warm is None else warm.u_exit,
                factor_in_place=consume_p,
                polish_tol=getattr(self, "admm_polish_gap", None),
                chi2_scale=float(prob["b_max"]) ** 2,
                ridge_shift=self._ridge_shift,
                **eq,
            )
            if consume_p:
                prob["P"] = None
                if "gp" in prob:
                    prob["gp"] = prob["gp"]._replace(P=None)
        else:  # cvxopt: untested here (not installed in the dev env)
            solver = CvxoptNonNegSolver(
                prob["P"],
                prob["q"],
                tol=self.cvxopt_tol,
                maxiters=self.cvxopt_maxiters,
                kktsolver=self.cvxopt_kktsolver,
                show_progress=self.cvxopt_show_progress,
                log_every=self.cvxopt_log_every,
                **eq,
            )
        if self.nnls_solver == "admm":
            self.solver_info = _admm_info(solver)  # multi-pass: the last pass's
        if not solver.success:
            self.logger.warning(f"{self.nnls_solver} QP did NOT converge (status '{solver.status}').")
        return solver.beta * prob["b_max"] / prob["col"], solver

    def _relative_chi2(
        self,
        orblib: Any,
        prob: dict[str, Any] | None,
        gram: bool,  # noqa: FBT001  # signature frozen
        w: Float[np.ndarray, " o"],
    ) -> list[tuple[str, float, int]]:
        """chi2 per dataset at ``w``: ``[(name, chi2, N)]``.

        Datasets are 'mass' (total, intrinsic and projected masses), each
        kinematic set, and 'rot_<set>' per RotationRows. A relative set has
        N - 2 per aperture (the projected-out shift). The Gram path re-reads
        the library once (rhs-only build with residuals, no dsyrk).
        """
        stars = self.system.get_unique_triaxial_visible_component()
        kin = stars.kinematic_data
        n_rows = [np.size(k.get_observed_values_and_uncertainties(self.settings)[0]) for k in kin]
        n_dof = [
            n - (2 * k.n_spatial_bins if getattr(k, "relative", False) else 0)
            for k, n in zip(kin, n_rows, strict=False)
        ]
        rot = {f"rot_{k.name}": len(k.rotation_rows) for k in kin if getattr(k, "rotation_rows", None) is not None}
        n_mass = self.n_mass_constraints
        if not gram:
            r2 = (prob["A"] @ w - prob["b"]) ** 2
            edges = np.cumsum([n_mass, *n_rows, *list(rot.values())])
            parts = np.split(r2, edges[:-1])
            names = ["mass"] + [k.name for k in kin] + list(rot)
            return [
                (nm, float(p.sum()), n)
                for nm, p, n in zip(names, parts, [n_mass, *n_dof, *list(rot.values())], strict=False)
            ]
        gp = self.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w)
        tags = gp.chi2_by_tag
        mass_r2 = (gp.A_mass @ w - gp.b_mass) ** 2
        out = [("mass", float((gp.row0_vec @ w - gp.b0) ** 2 + mass_r2.sum()), n_mass)]
        ap0 = self.n_intrinsic
        for si, k in enumerate(kin):
            prj = mass_r2[ap0 : ap0 + k.n_spatial_bins].sum()
            out.append((k.name, tags.get(f"set{si}/", 0.0) - prj, n_dof[si]))
            ap0 += k.n_spatial_bins
        out += [(nm, tags.get(f"{nm}/", 0.0), n) for nm, n in rot.items()]
        return out

    def _solve_relative(self, orblib: Any) -> tuple[np.ndarray, float, float, list[tuple[str, float, int]]]:  # noqa: C901, PLR0912, PLR0915  # shortcut: numerical kernel, refactor after regression harness exists
        """Pass 0 / pass 1 / delta-check driver for relative PM sets.

        Design: docs plan 2026-10-16-relative-pm-point-symmetrize §11.2.

        0. Build without the relative sets' rows (their read still runs, to
           fill ``pm_moments``) but with the rotation rows; solve -> w0.
           m_ref,a = w0 @ mu_a / w0 @ n_a. Rotation rows with normalisation
           'pass0' then take M_a = w0 @ n_a, frozen for every later pass
           (the extra pass reuses the QP matrix, so its rows must not move).
           Pass 0 itself uses the MGE mass, the only one available, and is
           not iterated: w0 enters later passes only through M_a and m_ref,
           both pinned to w0's own aperture masses whatever normalised its
           rows, and any residual error in m_ref is what the delta check
           below measures and the extra pass removes. An iterated pass 0
           would cost another library read and solve for no such guarantee.
        1. Shift each relative set's data to mean m_ref (into the model's
           absolute frame), build with the projected rows, solve -> w1.
           With a set's ``start_mean`` (``ProperMotions``), m_ref is that
           field instead of the pass-0 model mean.
        2. ``pm_recentre_mode: rebuild``: re-centre on c = m(w), rebuild
           G and P at c (errors e stay as placed at the pass-1 centre) and
           re-solve, until the rms over
           apertures and both axes of m(w) - c is below
           ``pm_recentre_step_tol`` (default 0.05, in the set's units) for
           every set, or after ``pm_recentre_max_rounds`` (default 6)
           rebuilt rounds. Freezing G at the pass-1 centre (below) pins the
           solution near that centre; rebuilding it gives one fixed point
           whatever the start. On the Gram path with
           ``pm_recentre_rank_update`` (default True) a round is one
           rhs-only read plus two rank-(2 n_ap) updates
           (:meth:`_relative_rank_update`); otherwise a full build.
        2''. ``pm_recentre_mode: profile``: no shift projection. The rows
           are whitened by the pass-1 errors only, so P never changes. Each
           round is one rhs-only read that fits every aperture's centre
           exactly to the model histogram at the current w
           (:meth:`_pm_fit_shift`; data at c + s match the model; local
           search, at most half a velocity cell per round), moves the
           data there and re-solves; stop when the rms fitted shift is below
           ``pm_recentre_step_tol``, or after ``pm_recentre_max_rounds``.
           This is alternating minimisation of the HST chi2 over w and the
           per-aperture centres, so the centre is the best-fit offset, not
           the model mean, and the chi2 is exact rather than linearised.
           The total chi2 after every centre move and re-solve is logged and
           saved; with ``pm_recentre_chi2_tol`` the rounds also stop when a
           round lowers it by less than that (``pm_recentre_info['stop']``).
        2'. ``pm_recentre_mode: frozen`` (default):
           delta_a = m_a(w1) - m_ref,a. If delta' C^-1 delta >
           ``pm_recentre_delta_tol`` (default 0.01) in more than
           ``pm_recentre_frac_tol`` (default 0.05) of a set's apertures,
           shift the data to m_ref + delta and re-solve with G, e and P from
           pass 1 frozen: only the right-hand side is rebuilt.

        Writes ``recentre_shifts.npz`` to the model directory, in each set's
        own histogram frame and units:

        - ``extra_pass`` (bool); ``recentre_mode``; ``n_rounds``, the solves
          after pass 1; ``step_rms`` (n_rounds + 1,), max over sets of the
          rms of m(w) - m_ref after pass 1 and each later solve;
          ``converged``, step_rms[-1] < ``pm_recentre_step_tol``;
          ``chi2_names``, ``chi2``, ``chi2_n``
          (n_datasets,): chi2 and N per dataset, see :meth:`_relative_chi2`
        - per relative set ``<name>_``: ``m_ref_pass1`` (n_ap, 2), the pass-1
          centre (``start_mean``, else the pass-0 model mean); ``m_ref`` (n_ap, 2), the mean the data were shifted to
          in the final pass; ``m_model`` (n_ap, 2), m_a(w); ``mhat`` (n_ap,
          2) = pinv(G)(A_a w - d_a) in whitened space, to first order
          m_ref - m_model (the residual shift the projection absorbed);
          ``dsq_over_sigsq_pass1`` and ``dsq_over_sigsq`` (n_ap,), delta' C^-1
          delta after pass 1 and for the final weights; ``mass_ratio``
          (n_ap,) = w @ n_a / M_a(MGE); ``mass_mge`` and ``mass_pass0``
          (n_ap,), the MGE and pass-0 model (w0 @ n_a) aperture masses;
          with rotation rows, ``rot_mass`` (n_ap,), the M_a the final rows
          used, and ``rot_normalisation`` ('pass0' or 'mge').

        The relative sets' data are restored to their unshifted values on
        exit. ``self.pm_recentre_info`` holds ``recentre_mode``,
        ``n_rounds`` and ``converged``. Returns
        ``(weights, chi2_tot, chi2_kin, chi2_by_dataset)``.
        """
        if self.nnls_solver == "adelie":
            txt = "relative ProperMotions sets need nnls_solver scipy, admm or cvxopt, not adelie"
            self.logger.error(txt)
            raise NotImplementedError(txt)
        stars = self.system.get_unique_triaxial_visible_component()
        rel = [k for k in stars.kinematic_data if getattr(k, "relative", False)]
        gram = self.gram_blockwise and self.nnls_solver in ("cvxopt", "admm")
        d_tol = float(self.settings.get("pm_recentre_delta_tol", 0.01))
        f_tol = float(self.settings.get("pm_recentre_frac_tol", 0.05))
        mode = self.settings.get("pm_recentre_mode", "frozen")
        step_tol = float(self.settings.get("pm_recentre_step_tol", 0.05))
        max_rounds = int(self.settings.get("pm_recentre_max_rounds", 6))
        chi2_tol = self.settings.get("pm_recentre_chi2_tol")  # profile only
        rank = gram and bool(self.settings.get("pm_recentre_rank_update", True))
        if mode not in ("frozen", "rebuild", "profile", "vp"):
            txt = f"pm_recentre_mode must be 'frozen', 'rebuild', 'profile' or 'vp', not {mode!r}"
            self.logger.error(txt)
            raise ValueError(txt)
        if mode != "vp" and any(getattr(k, "statistic", "diag") == "laplace" for k in rel):
            txt = "relative ProperMotions sets with statistic 'laplace' need pm_recentre_mode 'vp'"
            self.logger.error(txt)
            raise ValueError(txt)
        if mode == "vp" and self.nnls_solver not in ("admm", "cvxopt"):
            txt = "pm_recentre_mode 'vp' needs nnls_solver admm or cvxopt"
            self.logger.error(txt)
            raise ValueError(txt)
        if (
            self.nnls_solver == "admm" and getattr(self, "admm_free_p", False) and mode != "vp"
        ):  # vp consumes pass 0's P regardless
            # the extra pass reuses P, so it must survive the factorization
            self.logger.info("relative PM: admm_free_p ignored (P is kept for the extra pass)")
        self.pm_moments, self._rot_mass = {}, {}
        hold = contextlib.ExitStack()
        try:
            # decompress each pm/losvd archive once for all passes and the
            # chi2 read, not once per pass (~11.6 GB of datfil per model; the
            # files are removed in the finally below). getattr: test fakes
            # of the orblib have no such method
            hold.enter_context(getattr(orblib, "hold_decompressed", contextlib.nullcontext)())
            self._pm_moments_only, self._pm_freeze = True, False
            self._pm_profile = mode == "profile"
            prob = self._relative_build(orblib, gram)
            self._pm_moments_only = False
            # vp never reuses pass 0's P (its reads need only G, v, col and
            # b_max): factor it in place and drop it, -16 GB at omega Cen
            w = self._relative_qp(
                prob, consume_p=(mode == "vp" and self.nnls_solver == "admm" and self.admm_precision == "float64")
            )[0]  # not ``w, _``: a
            # bound ``_`` kept the solver and its 15 GB factor alive to the end
            m_ref = {k.name: self._pm_model_mean(k.name, w) if k.start_mean is None else k.start_mean for k in rel}
            mass0 = {k.name: w @ self.pm_moments[k.name]["n"] for k in rel}
            self._rot_mass = dict(mass0)
            for k in rel:
                k.shift_data(-m_ref[k.name])  # shift_data(m) moves by -m
            if mode == "vp":  # no projected pass 1: vp builds its own P
                solver = None  # prob stays pass 0's, the base of vp's reads
            else:
                prob = self._relative_build(orblib, gram)
                w, solver = self._relative_qp(prob)
            self._pm_freeze = True
            ratio1 = {k.name: self._pm_dsq_over_sigsq(k, self._pm_model_mean(k.name, w) - m_ref[k.name]) for k in rel}
            frac = {n: float(np.mean(r > d_tol)) for n, r in ratio1.items()}
            extra = any(f > f_tol for f in frac.values())
            self.logger.info(
                f"relative PM: fraction of apertures with delta^2/sigma^2 > {d_tol}: {frac}; extra pass: {extra}"
            )
            m_used = m_ref

            def step(w: np.ndarray) -> float:  # max over sets of rms(m(w) - centre)
                return max(float(np.sqrt(np.mean((self._pm_model_mean(k.name, w) - m_used[k.name]) ** 2))) for k in rel)

            steps = [step(w)]

            def fitted_step() -> float:  # max over sets of rms(fitted centre shift)
                return max(float(np.sqrt(np.mean(self.pm_moments[k.name]["s"] ** 2))) for k in rel)

            if mode == "profile":
                extra = False
                self._pm_centre = {k.name: np.array(m_ref[k.name], float) for k in rel}
                self._pm_s_prev = {}
                steps, n_solves, s_rounds = [], 0, []
                # total chi2 (all rows, rotation rows included) after each
                # centre move and each re-solve; alternating minimisation, so
                # it should only fall
                chi2_moved, chi2_solved = [], [self._relative_chi2_total(prob, w)]
                stop = "max_rounds"
                self._pm_profile_move = True
                for r in range(1, max_rounds + 1):
                    # one rhs-only read: fit each aperture's centre to the
                    # model at w and move its data there (P is unchanged)
                    self._pm_profile_w = w
                    prob = self._relative_build(orblib, gram, rhs_from=prob)
                    m_used = {n: c.copy() for n, c in self._pm_centre.items()}
                    for k in rel:
                        k.shift_data(-m_used[k.name])
                    steps.append(fitted_step())
                    s_rounds.append({k.name: self.pm_moments[k.name]["s"].copy() for k in rel})
                    self._pm_s_prev = s_rounds[-1]
                    chi2_moved.append(self._relative_chi2_total(prob, w))
                    if steps[-1] < step_tol:
                        stop = "step_tol"
                        self.logger.info(
                            f"relative PM: profile round {r}: rms "
                            f"centre shift {steps[-1]:.4g}; "
                            f"chi2 {chi2_moved[-1]:.8g}"
                        )
                        break
                    w, solver = self._relative_qp(prob, warm=solver)
                    n_solves += 1
                    chi2_solved.append(self._relative_chi2_total(prob, w))
                    gain = chi2_solved[-2] - chi2_solved[-1]
                    self.logger.info(
                        f"relative PM: profile round {r}: rms centre shift "
                        f"{steps[-1]:.4g}; chi2 {chi2_solved[-2]:.8g} -> "
                        f"{chi2_moved[-1]:.8g} (centres) -> "
                        f"{chi2_solved[-1]:.8g} (weights), gain {gain:.4g}"
                    )
                    if chi2_tol is not None and gain < float(chi2_tol):
                        stop = "chi2_tol"
                        break
                # the chi2 read below fits the final w's centre (no move)
                self._pm_profile_w, self._pm_profile_move = w, False
                if not gram:  # its chi2 reuses A: fit with an explicit read
                    prob = self._relative_build(orblib, gram, rhs_from=prob)
            elif mode == "vp":
                extra = False
                solve_vp = (
                    self._solve_relative_vp_laplace
                    if any(getattr(k, "statistic", "diag") == "laplace" for k in rel)
                    else self._solve_relative_vp
                )
                w, c, vp_hist, stop = solve_vp(
                    orblib, gram, prob, solver, w, m_ref, rel, max_rounds, 1.0 if chi2_tol is None else float(chi2_tol)
                )
                m_used = c
                if not gram:  # the chi2 read below uses a matrix A
                    prob = self._relative_build(orblib, gram)
            elif mode == "rebuild":
                extra = False
                if rank:
                    prob["U"] = self._pm_shift_factor(rel)
                for r in range(1, max_rounds + 1):
                    if steps[-1] < step_tol:
                        break
                    m_used = {k.name: self._pm_model_mean(k.name, w) for k in rel}
                    for k in rel:
                        k.shift_data(-m_used[k.name])
                    # keep only ADMM's (z, u): drop the old P and factor
                    # (~8 GB each at n ~ 45000) before the next build
                    warm = (
                        SimpleNamespace(z_exit=solver.z_exit, u_exit=solver.u_exit)
                        if hasattr(solver, "z_exit")
                        else None
                    )
                    solver = None
                    self._pm_freeze, self._pm_freeze_e = False, True
                    if rank:
                        prob = self._relative_rank_update(orblib, prob, rel)
                    else:
                        prob = None
                        prob = self._relative_build(orblib, gram)
                    self._pm_freeze, self._pm_freeze_e = True, False
                    w, solver = self._relative_qp(prob, warm=warm)
                    steps.append(step(w))
                    self.logger.info(f"relative PM: rebuilt round {r}: rms step {steps[-1]:.4g}")
            elif extra:
                m_used = {k.name: self._pm_model_mean(k.name, w) for k in rel}
                for k in rel:
                    k.shift_data(-m_used[k.name])
                prob = self._relative_build(orblib, gram, rhs_from=prob)
                w = self._relative_qp(prob, warm=solver)[0]
                steps.append(step(w))
            chi2 = self._relative_chi2(orblib, prob, gram, w)
            if mode == "profile":
                steps.append(fitted_step())
            if mode == "vp":
                converged = stop in ("chi2_tol", "polish_tol", "polish_lbfgsb_0")
                n_rounds = len(vp_hist["phi"]) - 1
                n_polish = len(vp_hist.get("polish_phi", []))
            else:
                converged = bool(steps[-1] < step_tol)
                n_rounds = n_solves if mode == "profile" else len(steps) - 1
            self.pm_recentre_info = {"recentre_mode": mode, "converged": converged, "n_rounds": n_rounds}
            if mode == "vp":
                self.pm_recentre_info["stop"] = stop
                self.pm_recentre_info["n_polish"] = n_polish
            if mode == "profile":
                # chi2_tol stops on a stable chi2 even if a few centres still
                # move; 'converged' keeps meaning the step criterion
                self.pm_recentre_info["stop"] = stop
            if mode == "vp" and not converged:
                self.logger.warning(
                    f"relative PM: vp stopped ({stop}) after {n_rounds} steps, {n_polish} polish evaluations"
                )
            elif mode != "frozen" and not converged:
                self.logger.warning(
                    f"relative PM: NOT converged after {max_rounds} {mode} "
                    f"rounds (rms step {steps[-1]:.4g} >= {step_tol})"
                )
            for name, c2, n in chi2:
                self.logger.info(f"chi2/N {name}: {c2:.6g}/{n} = {c2 / max(n, 1):.4g}")
            if mode == "profile":
                diag_extra = {"chi2_total_moved": np.array(chi2_moved), "chi2_total_solved": np.array(chi2_solved)}
            elif mode == "vp":
                diag_extra = {f"vp_{key}": np.array(val) for key, val in vp_hist.items() if key != "c"}
                diag_extra.update({f"{nm}_centre_steps": np.array([x[nm] for x in vp_hist["c"]]) for nm in m_used})
            else:
                diag_extra = {}
            diag = dict(
                extra_pass=extra,
                step_rms=np.array(steps),
                **diag_extra,
                **self.pm_recentre_info,
                chi2_names=np.array([c[0] for c in chi2]),
                chi2=np.array([c[1] for c in chi2]),
                chi2_n=np.array([c[2] for c in chi2]),
            )
            ap0 = 0
            for k in stars.kinematic_data:
                n_ap = k.n_spatial_bins
                if k in rel:
                    mom, nm = self.pm_moments[k.name], k.name
                    m_model = self._pm_model_mean(nm, w)
                    diag[f"{nm}_m_ref_pass1"] = m_ref[nm]
                    diag[f"{nm}_m_ref"] = m_used[nm]
                    diag[f"{nm}_m_model"] = m_model
                    if mode == "profile":
                        diag[f"{nm}_s_final"] = mom["s"]
                        # (rounds, n_ap, 2): each round's fitted centre shift
                        diag[f"{nm}_s_rounds"] = np.array([x[nm] for x in s_rounds] + [mom["s"]])
                    diag[f"{nm}_mhat"] = np.einsum("o,oak->ak", w, mom["ghat"]) - mom["dhat"]
                    diag[f"{nm}_dsq_over_sigsq_pass1"] = ratio1[nm]
                    diag[f"{nm}_dsq_over_sigsq"] = self._pm_dsq_over_sigsq(k, m_model - m_used[nm])
                    mge = self.projected_masses[ap0 : ap0 + n_ap]
                    diag[f"{nm}_mass_ratio"] = (w @ mom["n"]) / mge
                    diag[f"{nm}_mass_mge"] = mge
                    diag[f"{nm}_mass_pass0"] = mass0[nm]
                    if k.rotation_rows is not None:
                        diag[f"{nm}_rot_mass"] = self._rotation_mass(k, ap0)
                        diag[f"{nm}_rot_normalisation"] = k.rotation_rows.normalisation
                ap0 += n_ap
            np.savez(f"{self.direc_with_ml}recentre_shifts.npz", **diag)
        finally:
            hold.close()
            self._pm_moments_only = self._pm_freeze = False
            self._pm_freeze_e = self._pm_profile = False
            self._pm_profile_w, self._pm_centre, self._pm_s_prev = None, {}, {}
            self._pm_vp = self._vp_grad_w = self._vp_line = self._vp_acc = None
            self._rot_mass = {}
            for k in rel:
                if k.data_unshifted is not None:
                    for key, val in k.data_unshifted.items():
                        k.data[key] = val.copy()
        chi2_tot = sum(c[1] for c in chi2)
        chi2_kin = chi2_tot - chi2[0][1]
        return w, chi2_tot, chi2_kin, chi2

    def apply_CR_cut(self, kins, orb_losvd, orb_gh):
        r"""apply `CRcut`

        to solve the `counter rotating orbit problem`. This cuts orbits which
        have :math:`|V - V_\mathrm{obs}|> 3\sigma_\mathrm{obs}`. See
        Zhu+2018 MNRAS 2018 473 3000 for details

        Parameters
        ----------
        kins : a ``dyn.kinematics.Kinematic`` object
        orb_losvd : ``dyn.kinematics.Histogram``
            historgram of orblib losvds
        orb_gh : array
            array of input gh expansion coefficients, before the CRcut

        Returns
        -------
        array
            array of input gh expansion coefficients, after the CRcut

        """
        if type(kins) is not dyn_kin.GaussHermite:
            return orb_gh
        orb_mu_v = orb_losvd.get_mean()
        kins_data = kins.get_data()
        obs_mu_v = kins_data["v"]
        obs_sig_v = kins_data["sigma"]
        delta_v = np.abs(orb_mu_v - obs_mu_v)
        condition1 = np.abs(obs_mu_v) / obs_sig_v > 1.5
        condition2 = delta_v / obs_sig_v > 3.0
        condition3 = obs_mu_v * orb_mu_v < 0
        idx_cut = np.where(condition1 & condition2 & condition3)
        cut = np.zeros_like(orb_mu_v, dtype=bool)
        cut[idx_cut] = True
        naperture_cut = np.sum(cut, 1)
        # orbit 'j' is "bad" in naperture_cut[j] apertures
        # if an orbit is bad in 0 or 1 apertures, then we ignore this
        cut[naperture_cut < 1, :] = False
        # to cut an orbit, replace it's h1 by 3.0/dvhist(i)
        idx_cut = np.where(cut)
        dvhist = kins.hist_width / kins.hist_bins
        dvhist = np.max(dvhist)
        orb_gh[idx_cut[0], idx_cut[1], 0] = 3.0 / dvhist
        return orb_gh

    @staticmethod
    def kkt_violation(A, b, weights):
        r"""Optimality certificate for the NNLS solution.

        NNLS is convex, so the Karush-Kuhn-Tucker conditions are necessary
        **and sufficient**: a point satisfying them is a global optimum. With
        :math:`g = A^T(Aw-b)` they read, per orbit,

        - :math:`w_j > 0 \Rightarrow g_j = 0`
        - :math:`w_j = 0 \Rightarrow g_j \geq 0`   (adding weight cannot help)

        Two numbers are returned: the largest violation itself, and that
        violation scaled by ``||A_col|| * ||r||`` where ``r = Aw - b`` is the
        residual. By Cauchy-Schwarz :math:`|g_j| \leq \|A_{\cdot j}\|\,\|r\|`,
        so the scaled value lies in [0, 1] and measures how strongly the worst
        orbit is still aligned with the residual.

        The residual, not ``b``, is the correct denominator. Scaling by
        ``||b||`` was tried first and is unusable here: ``b[0] = 1e8`` makes the
        factor ~1e16, so a raw violation of 3.9e3 was reported as 3.9e-13 and a
        clearly unconverged solution looked optimal. That is the same failure
        mode as adelie's ``y_var``. ``||r||`` is a property of the solution and
        shrinks as it converges, which is what a convergence measure requires.

        Measured on solutions whose status is known independently:

        =========================== ========= ========== ==========
        solution                    chi2      raw        scaled
        =========================== ========= ========== ==========
        synthetic, exact            1.4e-32   1.1e-16    9.0e-09
        synthetic, scipy exact      9.2e-30   8.5e-15    2.8e-08
        synthetic, ALM unconverged  8.5e+00   4.0e+03    1.4e-05
        omega Cen, stored scipy     9.1e+09   7.1e+16    1.0e+00
        omega Cen, ALM              1.2e+04   4.5e+13    5.7e-03
        =========================== ========= ========== ==========

        The omega Cen scipy solution scores 1.0, the maximum: 27568 of its
        36000 orbits sit at zero while their gradients are negative, yet scipy
        reported convergence. chi2 cannot detect this, since comparing two
        solutions does not establish that either is optimal.

        Note what the table also shows: omega Cen's good solution (5.7e-03)
        scores WORSE than the synthetic unconverged one (1.4e-05). Being
        bounded in [0, 1] does not make the value comparable across problems,
        because what counts as small depends on the conditioning. Use it to
        rank solutions of one problem, and to catch gross failures near 1; do
        not read a fixed threshold as a convergence criterion.

        Parameters
        ----------
        A : array (n_constraints, n_orbits)
        b : array (n_constraints,)
        weights : array (n_orbits,)

        Returns
        -------
        tuple of float
            ``(scaled, raw)``. ``scaled`` is in [0, 1] and is comparable across
            problems; ``raw`` is dimensional and comparable only within one.
            Report both.

        References
        ----------
        Boyd, S. & Vandenberghe, L. 2004, Convex Optimization (Cambridge Univ.
            Press), Sect. 5.5.3 -- KKT conditions are sufficient, not only
            necessary, for a convex problem such as this one

        """
        resid = A @ weights - b
        grad = A.T @ resid
        viol = np.where(weights > 0, np.abs(grad), np.maximum(-grad, 0.0))
        raw = float(np.max(viol))
        # Cauchy-Schwarz denominator: |g_j| <= ||A_.j|| ||r||, so this is in
        # [0, 1]. An exactly-fitting solution has ||r|| -> 0 and the ratio is
        # then 0/0; guard it and report 0, which is the correct verdict.
        # Exact fit -> 0/0. See _residual_is_all_noise for why this is a
        # per-row floor and not a test against zero or against ||b||.
        row_scale = _matvec_f64(A, np.abs(weights), absolute=True) + np.abs(b)
        if _residual_is_all_noise(resid, row_scale, np.finfo(A.dtype).eps):
            return 0.0, raw
        scale = np.linalg.norm(A, axis=0) * np.linalg.norm(resid)
        if not np.any(scale > 0):
            return 0.0, raw
        scale = np.where(scale > 0, scale, np.inf)
        return float(np.max(viol / scale)), raw

    @staticmethod
    def _build_augmented_X(A_rest, b_rest, sqrt_mu, dtype):
        """Build adelie's augmented, column-scaled matrix from A's body.

        Unit-L2 column scaling is an exact change of variable, since positive
        diagonal scaling preserves w >= 0, and the column norms span about 15
        orders of magnitude. The array is F-contiguous because coordinate
        descent accesses one column at a time.

        Bitwise identical to the inline construction this was extracted from
        (solve_adelie_alm, pre-2026-08-21); dev_tests/test_augmented_build.py
        pins that. Kept as a named step so the fused constructor
        (construct_adelie_matrix_and_rhs) shares the same finishing moves."""
        n_orbs = A_rest.shape[1]
        # Filled in place into an F-ordered buffer: np.vstack + `X / col_norm`
        # + np.asfortranarray would each allocate a full copy of X, so the
        # naive version peaks at 4x the matrix (~500 GiB for omega Cen).
        X = np.empty((A_rest.shape[0] + 1, n_orbs), dtype=dtype, order="F")
        X[0, :] = sqrt_mu
        X[1:, :] = A_rest
        col_norm, y = _scale_columns(X, b_rest, dtype)
        return X, col_norm, y

    @staticmethod
    def kkt_violation_augmented(
        row0_vec, b0, X_scaled, col_norm, resid_full, weights, mu
    ):
        r"""Optimality certificate computed from the augmented matrix alone.

        Same semantics as :meth:`kkt_violation` — returns ``(scaled, raw)``
        with scaled in [0, 1] — but expressed through the fused augmented
        matrix so A never has to exist:

            A[1:, j]   = col_norm[j] * X_scaled[1:, j]
            grad[j]    = row0_vec[j]*r0 + col_norm[j]*(X_scaled[1:]^T r)[j]
            ||A_.j||^2 = row0_vec[j]^2 + col_norm[j]^2 - mu

        where ``r`` is the plain residual ``Aw - b`` aligned to A's rows
        (slot 0 = the total-mass row) and col_norm includes the penalty row.
        Two passes over X instead of three over A.

        Algebraically identical to kkt_violation(A, b, w); differs in rounding
        only. dev_tests/test_surrogate_chi2_kkt.py checks agreement to rtol
        1e-10 and the exact-fit / degenerate-column guards.
        """
        r0 = float(row0_vec @ weights) - float(b0)
        r_rest = np.asarray(resid_full, dtype=np.float64).ravel()[1:]
        resid = np.concatenate(([r0], r_rest))
        grad = row0_vec.astype(np.float64) * r0 + col_norm.astype(np.float64) * (
            _matvec_f64(X_scaled[1:, :], r_rest, transpose=True)
        )
        viol = np.where(weights > 0, np.abs(grad), np.maximum(-grad, 0.0))
        raw = float(np.max(viol))
        # Cauchy-Schwarz denominator as in kkt_violation, rebuilt through the
        # identities above; round-off can make the expression dip below zero,
        # hence the clip. An exactly-fitting solution reports 0 like the stock
        # version's 0/0 guard.
        col_sq = np.maximum(
            col_norm.astype(np.float64) ** 2 - mu + row0_vec.astype(np.float64) ** 2,
            0.0,
        )
        # Same per-row exact-fit guard as kkt_violation, expressed through
        # the augmented matrix: A[1:, j] = col_norm[j] * X_scaled[1:, j], so
        # |A_i| . |w| is |X_scaled[1:]| against col_norm * |w| (blockwise, so
        # |X| is never materialized). b is not passed here, but
        # |b_i| = |A_i w - r_i| <= |A_i| . |w| + |r_i|, which bounds the
        # missing term without it. Row 0 uses row0_vec and b0 directly.
        abs_w = np.abs(np.asarray(weights, dtype=np.float64))
        aw_rest = _matvec_f64(
            X_scaled[1:, :], col_norm.astype(np.float64) * abs_w, absolute=True
        )
        row_scale = np.empty(resid.size, dtype=np.float64)
        row_scale[0] = float(np.abs(row0_vec).astype(np.float64) @ abs_w) + abs(
            float(b0)
        )
        row_scale[1:] = 2.0 * aw_rest + np.abs(r_rest)
        if _residual_is_all_noise(resid, row_scale, np.finfo(X_scaled.dtype).eps):
            return 0.0, raw
        scale = np.sqrt(col_sq) * np.linalg.norm(resid)
        if not np.any(scale > 0):
            return 0.0, raw
        scale = np.where(scale > 0, scale, np.inf)
        return float(np.max(viol / scale)), raw

    def solve_adelie_alm(self, problem):
        r"""Solve the NNLS problem with adelie BVLS + an augmented Lagrangian.

        Consumes an :class:`AdelieProblem` built by
        :meth:`construct_adelie_matrix_and_rhs` (or
        :meth:`_build_augmented_X` from a classic A, b pair) and returns
        ``(best_w, resid_full)``: the best weights and the plain residual
        ``A @ w - b`` aligned to A's rows (slot 0 = total-mass row), so the
        caller can compute chi2 without A.

        **Why an augmented Lagrangian.** Row 0 enforces
        :math:`\sum_j w_j = M_{tot}` with ``econ[0] = 1e-8``, so it contributes
        :math:`\tfrac{1}{2}\,10^{16}(\mathbf{1}^Tw-1)^2`. That is the
        :math:`\mu\to\infty` limit of a quadratic penalty, i.e. a hard equality
        constraint imposed by brute force. On omega Cen the row raises the
        condition number to 5e22. It also inflates adelie's convergence
        threshold: the stopping test is ``convg_measure <= tol * y_var`` with
        ``y_var = ||b||^2/n``, and ``b[0] = 1e8`` gives ``y_var = 1.04e12``, so
        the threshold becomes ~1e5 instead of ~1e-7. adelie then reports
        convergence after 2 iterations at ``sum(w) = 0``.

        ALM imposes the same constraint with a moderate ``mu`` by carrying a
        multiplier, so the matrix passed to adelie stays well scaled::

            row     = sqrt(mu) * 1',   target = sqrt(mu) * (1 + lam/mu)
            lam    <- lam - mu * (1'w - 1)

        A fixed penalty alone would leave a biased optimum. Updating the target
        through ``lam`` removes that bias without raising ``mu``: on omega Cen
        the constraint gap reaches 6e-11 with ``mu = 1e7``.

        Three implementation details are needed for this to be practical:

        1. ``mu`` is fixed. Raising it when convergence stalls restores the
           original scaling problem; one such attempt reached ``mu = 5.3e11``
           and stalled at a gap of 2e-4.
        2. With ``mu`` fixed the augmented matrix does not change between
           iterations (only the scalar target does), so it is built and
           column-scaled once.
        3. Each subproblem is warm-started from the previous adelie state.
           Consecutive subproblems differ by one number and converge in 1 to 2
           inner iterations.

        4. chi2 for the iterate is taken from ``state.resid`` rather than
           recomputed as ``A @ w - b``. The column scaling is exact, so
           ``X[1:] @ beta == A[1:] @ w`` and adelie's residual already holds
           everything except row 0 of A, which is one dot product over the
           orbits. Evaluating ``A @ w`` instead costs a full pass over the
           matrix (125 GiB for omega Cen) on every multiplier update.

        Items 2 and 3 reduced the per-iteration cost from 18.2 s to 0.6 s on
        NGC6278, which is what makes several hundred multiplier updates
        affordable. Item 4 matters on omega Cen rather than NGC6278: it is
        proportional to the size of the matrix, not to the solve.

        The inner solves are inexact, so the multiplier oscillates about its
        fixed point and the final iterate is arbitrary within that spread. The
        iterate with the lowest chi2 is returned instead.

        .. warning::
           **Known limitation: ``adelie_mu`` is an absolute constant but should
           be relative to the matrix scale.** The default 1e7 was validated on
           omega Cen and NGC6278, where the non-total-mass rows have column
           norms of order 1e4 to 1e5, so ``sqrt(mu) ~ 3e3`` is comparable to
           them. On a synthetic problem whose other rows are of order 1, the
           same mu leaves chi2 = 8.5 where 0 is attainable, while mu = 1e2
           reaches 1.6e-4. A galaxy whose constraint magnitudes differ from
           omega Cen's may therefore sit off the validated plateau, and the
           failure is silent. Until mu is set from the data, check the logged
           chi2 against a scipy solve on any new dataset.

        Parameters
        ----------
        problem : AdelieProblem

        Returns
        -------
        tuple (array, array)
            ``(best_w, resid_full)``: orbit weights and the plain residual
            aligned to A's rows.

        References
        ----------
        Hestenes, M. R. 1969, J. Optim. Theory Appl., 4, 303 -- augmented
            Lagrangian method (independently of Powell)
        Powell, M. J. D. 1969, in Optimization, ed. R. Fletcher (Academic
            Press), 283
        Nocedal, J. & Wright, S. J. 2006, Numerical Optimization, 2nd edn.
            (Springer), Chap. 17 -- standard treatment, including why the
            multiplier update removes the bias of a fixed finite penalty
        Yang, J. & Hastie, T. 2024a, arXiv:2410.03014 -- the BVLS coordinate
            descent solver called here
        Yang, J. & Hastie, T. 2024b, arXiv:2405.08631 -- the adelie package

        """
        n_threads = int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))
        mu = self.adelie_mu
        sqrt_mu = np.sqrt(mu)
        X, col_norm, y = problem.X, problem.col_norm, problem.y
        dtype = X.dtype
        n_orbs = X.shape[1]

        lower = np.zeros(n_orbs, dtype=dtype)
        upper = np.full(n_orbs, np.inf, dtype=dtype)
        # adelie's bvls() infers a state dtype from X but defaults `weights`
        # to np.full(n, 1/n) (always float64); when X is float32 that
        # mismatch makes an internal `np.array(..., copy=False)` raise under
        # numpy>=2.0. Passing weights explicitly in X's dtype avoids it.
        weights_arr = np.full(X.shape[0], 1 / X.shape[0], dtype=dtype)
        # Hand adelie a matrix OBJECT rather than the raw ndarray, built once
        # outside the loop. Given an ndarray, bvls() recomputes
        #     X_vars = np.sum(weights[:, None] * X**2, axis=0)
        # on EVERY call, which materialises a full-size temporary - ~67 GiB per
        # ALM iterate at omega Cen in float32, times adelie_alm_iters. The
        # matrix object takes bvls()'s other branch, where the same quantity
        # comes from the compiled X.sq_mul() with no allocation at all.
        # matrix.dense wraps the existing buffer (verified: np.shares_memory),
        # so this costs nothing and the two X_vars agree to ~1e-15.
        X_solver = _adelie_matrix.dense(X, method="naive", n_threads=n_threads)

        lam = 0.0
        state = None
        best_chi2, best_w, best_it = np.inf, None, -1
        best_gap = np.nan
        # adelie returns an unconverged iterate WITHOUT raising when the inner
        # solve exhausts its budget, so the caller has to look. Tracked here
        # because a silently unconverged w becomes a silently wrong chi2 in
        # all_models.ecsv, indistinguishable from a real one.
        bvls_max_iters = self.adelie_bvls_max_iters
        inner_iters_max = 0
        n_saturated = 0
        for it in range(self.adelie_alm_iters):
            y[0] = sqrt_mu * (1.0 + lam / mu)
            state = _adelie_solver.bvls(
                X_solver,
                np.ascontiguousarray(y),
                lower,
                upper,
                weights=weights_arr,
                n_threads=n_threads,
                tol=self.adelie_tol,
                max_iters=bvls_max_iters,
                warm_start=state,
            )
            # state.iters counts coordinate descents for THIS call; the counter
            # restarts on every warm-started call, so compare it per call.
            inner_iters = int(state.iters)
            inner_iters_max = max(inner_iters_max, inner_iters)
            if inner_iters >= bvls_max_iters:
                n_saturated += 1
                if n_saturated == 1:  # once per solve, not once per iterate
                    self.logger.warning(
                        f"adelie ALM: BVLS reached max_iters={bvls_max_iters} at "
                        f"ALM iterate {it} - the inner solve did NOT converge and "
                        f"its weights are being used regardless. adelie_tol="
                        f"{self.adelie_tol:.1e} against {np.dtype(dtype).name} eps="
                        f"{np.finfo(dtype).eps:.1e}; a tolerance at or below eps "
                        "cannot be reached at this dtype."
                    )
            w = (np.asarray(state.beta).ravel() / col_norm).astype(np.float64)
            gap = float(w.sum() - 1.0)
            lam -= mu * gap
            # chi2 without touching A at all. X[1:] is A[1:] with unit-L2
            # column scaling and w = beta/col_norm, so X[1:] @ beta is exactly
            # A[1:] @ w, and adelie already returns resid = y - X @ beta from
            # the solve we just did. Only row 0 of A needs evaluating here,
            # because X replaces it with the ALM penalty row. This drops a full
            # pass over A (~125 GiB for omega Cen) from every iteration.
            # The astype is a no-op at the default nnls_dtype and a deliberate
            # 3 MB upcast at float32, where summing 371212 float32 terms would
            # lose precision that the old float64 accumulation had.
            resid = np.asarray(state.resid).ravel()[1:]
            resid = resid.astype(np.float64, copy=False)
            # row0_vec is bitwise A[0], so this equals the old float(A[0]@w)
            row0 = float(problem.row0_vec @ w) - problem.b0
            chi2 = row0 * row0 + float(resid @ resid)
            if chi2 < best_chi2:
                best_chi2, best_w, best_it = chi2, w.copy(), it
                best_gap = gap
            if abs(gap) < self.adelie_gap_tol:
                break

        self.logger.info(
            f"adelie ALM: {it + 1} iterations, mu={mu:.1e}, "
            f"final gap={gap:.2e}, best iterate {best_it}, "
            f"chi2={best_chi2:.4f}, sum(w)={best_w.sum():.10f}"
        )
        # The line above reports the FINAL gap, but the weights returned are
        # best_w, from iterate best_it. Those are different iterates whenever
        # the ALM is still oscillating, and best_w is selected on chi2 alone -
        # which measures ||Aw - b|| and says nothing about sum(w) = 1. So report
        # the feasibility of the iterate actually being returned, plus how hard
        # the inner solves had to work to produce it.
        self.logger.info(
            f"adelie ALM: returned iterate {best_it} has gap={best_gap:.2e} "
            f"(adelie_gap_tol={self.adelie_gap_tol:.1e}), "
            f"adelie_tol={self.adelie_tol:.1e} vs {np.dtype(dtype).name} eps="
            f"{np.finfo(dtype).eps:.1e}, peak BVLS iters in any "
            f"ALM iterate {inner_iters_max}/{bvls_max_iters}"
            + (
                f", {n_saturated} of {it + 1} ALM iterates UNCONVERGED"
                if n_saturated
                else ""
            )
        )
        # plain residual at the returned weights, aligned to A's rows, built
        # from X: rows 1.. via the exact column scaling (round-off-level
        # difference vs a gemv over A), row 0 via row0_vec. Serves both the
        # surrogate KKT below and solve()'s final chi2_vector.
        r0 = float(problem.row0_vec @ best_w) - problem.b0
        r_rest = y[1:].astype(np.float64) - _matvec_f64(
            X[1:, :], col_norm.astype(np.float64) * best_w
        )
        resid_full = np.concatenate(([r0], r_rest))
        kkt, kkt_raw = self.kkt_violation_augmented(
            problem.row0_vec, problem.b0, X, col_norm, resid_full, best_w, mu
        )
        self.logger.info(
            f"adelie ALM: KKT violation scaled={kkt:.3e} (in [0,1]), raw={kkt_raw:.3e}"
        )
        # A fixed threshold cannot separate converged from unconverged across
        # datasets: omega Cen's good solution scores 5.7e-03 while a known
        # UNCONVERGED synthetic one scores 1.4e-05. What counts as small is
        # problem dependent. 0.1 therefore only catches unambiguous failures
        # (the stored omega Cen scipy solution scores 1.0, the maximum).
        # For a real convergence check, compare chi2 against a scipy solve.
        if kkt > 0.1:
            self.logger.warning(
                f"adelie ALM: scaled KKT violation {kkt:.3e} is close to the "
                "maximum of 1 - the solution is far from optimal. Check "
                "adelie_mu against a scipy solve on this dataset."
            )
        return best_w, resid_full

    @_solve_watchdog
    def solve(self, orblib, ignore_existing_weights=False):
        """Solve for orbit weights

        **Note:** the returned chi2 values are not the same as
        ``LegacyWeightSolver.read_chi2`` - see the docstring for more info

        Apart from weight solving, the attributes ``orblib.intrinsic_masses``,
        ``orblib.projected_masses``, and ``orblib.vel_histograms`` are set
        via calling ``orblib.read_vel_histograms()``.

        Parameters
        ----------
        orblib : dyn.OrbitLibrary
        ignore_existing_weights : bool, optional
            If True, do not check for already existing weights and solve again.
            Default is False.

        Returns
        -------
        tuple
            (weights, chi2_all, chi2_kin, chi2_kinmap) where:
                -   weights : array, of orbit weights
                -   chi2_all : float, sum of squared residuals for intrinsic
                    masses, projected_masses and GH coefficients from h_1 to h_n
                -   chi2_kin : float sum of squared residuals for GH
                    coefficients h_1 to h_n
                -   chi2_kinmap : directly calculates the chi2 from the
                    kinematic maps

        """
        self.logger.info(f"Using WeightSolver: {__class__.__name__}/{self.nnls_solver}")
        self.solver_info = {}  # ADMM outcome, written to the weight file's meta
        if (not ignore_existing_weights) and self.weight_file_exists():
            results = ascii.read(self.weight_file, format="ecsv")
            self.logger.info("NNLS solution read from existing output")
            weights = results["weights"]
            chi2_tot = results.meta["chi2_tot"]
            chi2_kin = results.meta["chi2_kin"]
            chi2_kinmap = results.meta["chi2_kinmap"]
        elif any(getattr(k, "relative", False) for k in
                 self.system.get_unique_triaxial_visible_component(
                 ).kinematic_data):
            # relative PM sets: multi-pass driver (_solve_relative)
            if not (self.stream_reads and self.gram_blockwise
                    and self.nnls_solver in ("cvxopt", "admm")):
                orblib.read_vel_histograms()
                _downcast_orblib(orblib, self.nnls_dtype)
            try:
                weights, chi2_tot, chi2_kin, _ = self._solve_relative(orblib)
            except Exception as e:
                weights = _nan_weights_after_solver_error(
                    e, orblib, f"relative-PM {self.nnls_solver}", self.logger)
                chi2_tot = chi2_kin = chi2_kinmap = np.nan
            else:
                chi2_kinmap = self.chi2_kinmap(weights)  # nan: PM sets
                results = table.Table()
                results["weights"] = weights
                results.meta = {"chi2_tot": chi2_tot, "chi2_kin": chi2_kin,
                                "chi2_kinmap": chi2_kinmap,
                                **{f"pm_{k}": v for k, v in
                                   self.pm_recentre_info.items()},
                                **self.solver_info}
                results.write(self.weight_file, format="ascii.ecsv",
                              overwrite=True)
            self.config.copy_config_file(self.direc_with_ml)
        elif any(getattr(k, "statistic", "diag") == "laplace" for k in
                 self.system.get_unique_triaxial_visible_component(
                 ).kinematic_data):
            # per-star likelihood sets: pass 1 + re-expansion (_solve_laplace)
            if not self.stream_reads:
                orblib.read_vel_histograms()
                _downcast_orblib(orblib, self.nnls_dtype)
            try:
                weights, chi2_tot, chi2_kin, _ = self._solve_laplace(orblib)
            except Exception as e:
                weights = _nan_weights_after_solver_error(
                    e, orblib, f"laplace-PM {self.nnls_solver}", self.logger)
                chi2_tot = chi2_kin = chi2_kinmap = np.nan
            else:
                chi2_kinmap = self.chi2_kinmap(weights)  # nan: PM sets
                results = table.Table()
                results["weights"] = weights
                results.meta = {"chi2_tot": chi2_tot, "chi2_kin": chi2_kin,
                                "chi2_kinmap": chi2_kinmap,
                                "pm_laplace_reexpand": self.laplace_info["reexpand"],
                                **self.solver_info}
                results.write(self.weight_file, format="ascii.ecsv",
                              overwrite=True)
            self.config.copy_config_file(self.direc_with_ml)
        else:
            # On the fused+streaming path the constructor drives per-set reads
            # itself (freeing each set after use), so no eager full read here.
            adelie_streaming = self.nnls_solver == "adelie" and self.stream_reads
            # Same deal for the blockwise Gram path: construct_gram_and_rhs_
            # blockwise drives its own per-set reads (freeing each set after
            # it is folded into the accumulator), so no eager full read here
            # either.
            gram_streaming = (
                self.gram_blockwise
                and self.nnls_solver in ("cvxopt", "admm", "wseqp")
                and self.stream_reads
            )
            mf_streaming = self.nnls_solver == "mf_wseqp"
            # chi2_kinmap needs the library exactly as assembly received it.
            # Assembly restores the edge bins it zeroes, but streaming frees
            # each set's histograms and float32 rewrites hist.y in place.
            orblib_reusable = (
                not adelie_streaming
                and not gram_streaming
                and not mf_streaming
                and self.nnls_dtype != np.float32
            )
            if not adelie_streaming and not gram_streaming and not mf_streaming:
                orblib.read_vel_histograms()  # sets orblib.vel_histograms,
                # orblib.intrinsic_masses, and
                # orblib.projected_masses
                # downcast the retained orbit-library data before building the
                # NNLS matrix (no-op unless nnls_dtype is float32)
                _downcast_orblib(orblib, self.nnls_dtype)
            if self.nnls_solver == "adelie":
                # The fused constructor assembles adelie's augmented matrix X
                # directly from the orbit library - A is never built on this
                # path, which halves the resident set during the solve.
                if not _ADELIE_AVAILABLE:
                    text = (
                        "nnls_solver 'adelie' is not installed. Run: pip install adelie"
                    )
                    self.logger.error(text)
                    raise ImportError(text)
                try:
                    problem = self.construct_adelie_matrix_and_rhs(orblib)
                    weights, resid_full = self.solve_adelie_alm(problem)
                except Exception as e:
                    weights = _nan_weights_after_solver_error(
                        e, orblib, "adelie ALM", self.logger
                    )
            elif self.nnls_solver == "scipy":
                # scipy/cvxopt keep the classic A-based path. The adelie
                # branch above builds its augmented matrix directly instead.
                A, b = self.construct_nnls_matrix_and_rhs(orblib)
                # Normalize the data: building it on the adelie path would
                # hold a second full copy of A (~125 GiB for omega Cen).
                A_max = np.max(np.abs(A), axis=0)
                A_normalized = A / A_max
                b_max = np.max(np.abs(b))
                b_normalized = b / b_max
                try:
                    # Solve the NNLS problem with normalized data
                    x_normalized, rnorm = optimize.nnls(A_normalized, b_normalized)
                    # Scale the solution back to the original scale
                    weights = x_normalized * b_max / A_max

                except Exception as e:
                    # sized from A, not orblib.n_orbs, so this one cannot use
                    # _nan_weights_after_solver_error; same reporting though -
                    # the exception class and traceback are what distinguish
                    # a MemoryError (what this handler is for) from a bug.
                    self.logger.warning(
                        f"Orblib {orblib.mod_dir}, "
                        f"ml={orblib.parset['ml']}: SciPy solver error "
                        f"occured: {type(e).__name__}: {e}. All weights and "
                        "chi2 set to nan. Consider trying cvxopt."
                        + (
                            ""
                            if isinstance(e, MemoryError)
                            else " NOTE: this is not a MemoryError, i.e. not the "
                            "allocation failure this handler exists for - "
                            "treat it as a bug."
                        ),
                        exc_info=True,
                    )
                    weights = np.full(A.shape[1], np.nan)
            elif self.nnls_solver == "cvxopt":
                # Row 0 is the total-mass constraint: orbmat[0,:] is all ones
                # and econ[0] = max(|1 - total_mass|, 1e-8), which for a
                # normalised MGE lands on the 1e-8 FLOOR. So A[0,:] = 1e8 in
                # EVERY column - one constant row, six orders above the rest.
                # As a least-squares row it costs ~5 orders of magnitude of
                # conditioning, and P = An^T An squares that, putting the QP
                # past float64's limit (measured kappa(P) ~ 3e14, at which
                # cvxopt returns 'optimal' on a badly wrong answer).
                # cvxopt takes equality constraints natively, so state
                # sum(w) = total_mass exactly and drop the row.
                try:
                    # inside the try: assembling the matrix and forming P are
                    # the two biggest allocations in the whole run (~16 GB each
                    # at p=45000), so a MemoryError here must mark THIS model
                    # nan like any other solver failure, not abort the grid.
                    if self.gram_blockwise:
                        # P, q accumulated one row block at a time - A never
                        # exists. See construct_gram_and_rhs_blockwise's
                        # docstring for the ordering trap this must get right.
                        gram_problem = self.construct_gram_and_rhs_blockwise(orblib)
                        P, q = gram_problem.P, gram_problem.q
                        col_norm, b_max = gram_problem.col_norm, gram_problem.b_max
                    else:
                        A, b = self.construct_nnls_matrix_and_rhs(orblib)
                        A_rest, b_rest = A[1:], b[1:]
                        # Unit-L2 column scaling (marginally better conditioned
                        # than the max-abs scaling the scipy path uses, and it
                        # matches the adelie path's _scale_columns). Null orbits
                        # give a zero norm; leave those columns unscaled rather
                        # than dividing by zero.
                        col_norm = np.linalg.norm(A_rest, axis=0)
                        col_norm[col_norm == 0] = 1.0
                        b_max = np.max(np.abs(b_rest))
                        if b_max == 0:
                            b_max = 1.0
                        A_normalized = A_rest / col_norm
                        b_normalized = b_rest / b_max
                        P = np.dot(A_normalized.T, A_normalized)
                        q = -1.0 * np.dot(A_normalized.T, b_normalized)
                    # Vasiliev Eq. 7 diagonal ridge on the normalised P (no-op at
                    # ridge_lambda=0). chi2 is still reported on the UNREGULARISED
                    # problem - the raw-G quadratic form below never sees it.
                    self._ridge_shift = _apply_diagonal_ridge(P, self.ridge_lambda)
                    if self._ridge_shift > 0:
                        self.logger.info(
                            f"ridge: lambda={self.ridge_lambda:g}, absolute shift "
                            f"{self._ridge_shift:.6e} added to diag(P)"
                        )
                    if getattr(self, "ridge_kl", None) is not None:  # per-column diagonal, x-space
                        self._ridge_shift = self._ridge_kl_diag(orblib, col_norm)
                        P.flat[:: P.shape[0] + 1] += self._ridge_shift
                    # w = x * b_max / col_norm, so the mass constraint
                    # sum(w) = total_mass becomes (b_max/col_norm) . x = total_mass
                    self.logger.info(
                        f"cvxopt QP: starting (p={P.shape[0]}, "
                        f"maxiters={self.cvxopt_maxiters}, "
                        f"tol={self.cvxopt_tol:.1e}, "
                        f"kktsolver={self.cvxopt_kktsolver})"
                    )
                    solver = CvxoptNonNegSolver(
                        P,
                        q,
                        eq_coeff=b_max / col_norm,
                        eq_rhs=self.total_mass,
                        tol=self.cvxopt_tol,
                        maxiters=self.cvxopt_maxiters,
                        kktsolver=self.cvxopt_kktsolver,
                        show_progress=self.cvxopt_show_progress,
                        log_every=self.cvxopt_log_every,
                        logger=self.logger,
                    )
                    x_normalized = solver.beta
                    # Scale the solution back to the original scale
                    weights = x_normalized * b_max / col_norm
                    self.logger.info(
                        f"cvxopt QP: status={solver.status}, "
                        f"{solver.iterations} iterations, tol={self.cvxopt_tol:.1e}, "
                        f"gap={solver.gap}, elapsed={solver.elapsed:.2f}s, "
                        f"kktsolver={solver.kktsolver_used}, "
                        f"sum(w)={weights.sum():.10f} (target {self.total_mass:.10f})"
                    )
                    if not solver.success:
                        # 'unknown' means the iteration limit was reached or the
                        # search stalled; cvxopt still returns iterates, and
                        # without this they would become a chi2 like any other.
                        self.logger.warning(
                            f"cvxopt QP did NOT converge (status "
                            f"'{solver.status}' after {solver.iterations} "
                            f"iterations, maxiters={self.cvxopt_maxiters}). The "
                            "returned weights are the last iterate, not a "
                            "verified optimum."
                        )
                except Exception as e:
                    weights = _nan_weights_after_solver_error(
                        e, orblib, "CVXOPT", self.logger
                    )
            elif self.nnls_solver == "admm":
                # Same equality-drop scaling as the cvxopt path above (row 0
                # is the 1e8 total-mass row; see the comment there).
                free_p = self.admm_free_p and self.gram_blockwise
                try:
                    # inside the try for the same reason as the cvxopt branch:
                    # a MemoryError while assembling A or forming P must nan
                    # this model, not abort the grid.
                    gram_problem = None
                    if self.gram_blockwise:
                        gram_problem = self.construct_gram_and_rhs_blockwise(
                            orblib, in_place=free_p)
                        P, q = gram_problem.P, gram_problem.q
                        col_norm, b_max = gram_problem.col_norm, gram_problem.b_max
                    else:
                        A, b = self.construct_nnls_matrix_and_rhs(orblib)
                        A_rest, b_rest = A[1:], b[1:]
                        col_norm = np.linalg.norm(A_rest, axis=0)
                        col_norm[col_norm == 0] = 1.0
                        b_max = np.max(np.abs(b_rest))
                        if b_max == 0:
                            b_max = 1.0
                        A_normalized = A_rest / col_norm
                        b_normalized = b_rest / b_max
                        P = np.dot(A_normalized.T, A_normalized)
                        q = -1.0 * np.dot(A_normalized.T, b_normalized)
                    # same ridge as the cvxopt branch above; no-op at 0.0
                    self._ridge_shift = _apply_diagonal_ridge(P, self.ridge_lambda)
                    if self._ridge_shift > 0:
                        self.logger.info(
                            f"ridge: lambda={self.ridge_lambda:g}, absolute shift "
                            f"{self._ridge_shift:.6e} added to diag(P)"
                        )
                    if getattr(self, "ridge_kl", None) is not None:  # per-column diagonal, x-space
                        self._ridge_shift = self._ridge_kl_diag(orblib, col_norm)
                        P.flat[:: P.shape[0] + 1] += self._ridge_shift
                    rho_str = (f"{self.admm_rho:.6e}" if self.admm_rho
                               is not None else "default(trace/p)")
                    self.logger.info(
                        f"ADMM QP: starting (p={P.shape[0]}, "
                        f"rho={rho_str}, alpha={self.admm_alpha}, "
                        f"max_iters={self.admm_max_iters}, "
                        f"tol={self.admm_tol:.1e}, free_p={free_p})"
                    )
                    solver = AdmmNonNegSolver(
                        P,
                        q,
                        eq_coeff=b_max / col_norm,
                        eq_rhs=self.total_mass,
                        rho=self.admm_rho,
                        alpha=self.admm_alpha,
                        max_iters=self.admm_max_iters,
                        tol=self.admm_tol,
                        logger=self.logger,
                        factor_in_place=free_p,
                        precision=self.admm_precision,
                        polish_tol=getattr(self, "admm_polish_gap", None),
                        chi2_scale=float(b_max) ** 2,
                        ridge_shift=self._ridge_shift,
                    )
                    # With factor_in_place, C IS the old P buffer: every
                    # other reference to P must die NOW or nothing is freed.
                    if free_p:
                        # keep only what chi2 needs (all O(p) or tiny), then
                        # drop the NamedTuple so P has no live reference left
                        gp_b_sq_rest = gram_problem.b_sq_rest
                        gp_A_mass = gram_problem.A_mass
                        gp_b_mass = gram_problem.b_mass
                        gp_row0_vec = gram_problem.row0_vec
                        gp_b0 = gram_problem.b0
                        del gram_problem, P
                    x_normalized = solver.beta
                    weights = x_normalized * b_max / col_norm
                    self.logger.info(
                        f"ADMM QP: status={solver.status}, "
                        f"{solver.iterations} iterations, rho={solver.rho:.6e}, "
                        f"pri_resid={solver.r_pri:.3e}, dual_resid={solver.r_dual:.3e}, "
                        f"elapsed={solver.elapsed:.2f}s, "
                        f"sum(w)={weights.sum():.10f} (target {self.total_mass:.10f})"
                    )
                    self.solver_info = _admm_info(solver)
                    if not solver.success:
                        self.logger.warning(
                            f"ADMM QP did NOT converge (status '{solver.status}' "
                            f"after {solver.iterations} iterations, "
                            f"max_iters={self.admm_max_iters}, tol={self.admm_tol:.1e}). "
                            "The returned weights are the last iterate, not a "
                            "verified optimum."
                        )
                except Exception as e:
                    weights = _nan_weights_after_solver_error(
                        e, orblib, "ADMM", self.logger
                    )
            elif self.nnls_solver == "mf_wseqp":
                mf_chi2_tot, mf_chi2_kin = np.nan, np.nan
                try:
                    weights, mf_chi2_tot, mf_chi2_kin = self._solve_mf_wseqp(orblib)
                except Exception as e:
                    weights = _nan_weights_after_solver_error(
                        e, orblib, "MF-WSEQP", self.logger
                    )
            elif self.nnls_solver == "wseqp":
                gram_problem = None
                try:
                    weights, gram_problem = self._solve_wseqp(orblib)
                except Exception as e:
                    weights = _nan_weights_after_solver_error(
                        e, orblib, "WSEQP", self.logger
                    )
            else:
                text = "Unknown nnls_solver"
                self.logger.error(text)
                raise ValueError(text)
            if getattr(self, "ridge_kl", None) is not None and not np.isnan(weights[0]):  # on record, as ADMM's status
                self.solver_info["ridge_kl_lambda"] = self.ridge_kl["lambda"]
                self.solver_info["ridge_kl_penalty"] = float(self.ridge_kl["lambda"] * np.sum(weights**2 / self._ridge_kl_p))
            if getattr(self, "intrinsic_mass_mode", "legacy") != "legacy" and not np.isnan(weights[0]):
                self.solver_info["intrinsic_mass_mode"] = self.intrinsic_mass_mode
            if not np.isnan(weights[0]):
                # calculate chi2s
                if self.nnls_solver == "adelie":
                    # chi2 without A: the plain residual at the returned
                    # weights, aligned to A's rows, plus the total-mass row
                    # term. Algebraically identical to (A@w - b)**2; differs
                    # only in gemv rounding (quantified in the perf notes).
                    row0_resid = float(problem.row0_vec @ weights) - problem.b0
                    chi2_vector = chi2_vector_from_residuals(
                        resid_full, row0_resid * row0_resid
                    )
                    chi2_tot = np.sum(chi2_vector)
                    chi2_kin = np.sum(chi2_vector[self.n_mass_constraints :])
                    # X is dead from here on, and chi2_kinmap below may read a
                    # fresh orbit library (~165 GiB at production scale). Drop
                    # X first so the two peaks do not stack - glibc unmaps
                    # numpy's buffers at `del`, measured at 100% reclaim.
                    del problem, resid_full
                elif self.nnls_solver == "admm" and free_p:
                    # chi2 from C alone: P was CONSUMED by the in-place
                    # factorization. Quadratic form via the Cholesky identity
                    # w'Gw - 2w'v == b_max^2 * (x'Px + 2x'q), with x'Px from
                    # solver.gram_quadratic_form (no production path pre-ridges
                    # P today, so extra_shift=0; pass lam*mean_diag(P) if that
                    # ever changes). Splitting chi2_mass via A_mass as in the
                    # raw-G branch below. Equivalence with that branch is
                    # algebraic, not approximate; pinned in
                    # dev_tests/test_admm_free_p.py.
                    row0_resid = float(gp_row0_vec @ weights) - gp_b0
                    # extra_shift = the ridge the caller pre-added to P, so
                    # the identity recovers the UNREGULARISED quadratic form
                    g_pp = solver.gram_quadratic_form(
                        x_normalized, extra_shift=self._ridge_shift
                    )
                    chi2_rest = (
                        b_max**2 * (g_pp + 2.0 * float(x_normalized @ q)) + gp_b_sq_rest
                    )
                    mass_resid = gp_A_mass @ weights - gp_b_mass
                    chi2_mass = float(np.dot(mass_resid, mass_resid))
                    chi2_kin = chi2_rest - chi2_mass
                    chi2_tot = row0_resid * row0_resid + chi2_rest
                    # solver.chol_factor IS the old P buffer (~16 GB at
                    # production). It is dead from here on, and chi2_kinmap
                    # below may read a fresh orbit library (~165 GiB), so drop
                    # it rather than letting the two peaks stack - the adelie
                    # branch drops `problem` for exactly this reason.
                    del mass_resid, solver
                elif self.nnls_solver == "mf_wseqp":
                    chi2_tot = float(mf_chi2_tot)
                    chi2_kin = float(mf_chi2_kin)
                elif self.nnls_solver in ("cvxopt", "admm", "wseqp") and self.gram_blockwise:
                    # chi2 from the Gram form, no pass over A: chi2_rest =
                    # w'Gw - 2 w'v + ||b_rest||^2 (mass + kinematic rows
                    # together, raw scale - NOT the column-normalized P/q),
                    # split into chi2_mass/chi2_kin via the small
                    # materialized A_mass block, since chi2_kin (unlike
                    # chi2_tot) excludes the mass rows. See
                    # construct_gram_and_rhs_blockwise and
                    # dev_tests/test_gram_blockwise.py::test_chi2_matches_residual.
                    row0_resid = (
                        float(gram_problem.row0_vec @ weights) - gram_problem.b0
                    )
                    Gw = gram_problem.G @ weights
                    chi2_rest = (
                        float(weights @ Gw)
                        - 2.0 * float(weights @ gram_problem.v)
                        + gram_problem.b_sq_rest
                    )
                    mass_resid = gram_problem.A_mass @ weights - gram_problem.b_mass
                    chi2_mass = float(np.dot(mass_resid, mass_resid))
                    chi2_kin = chi2_rest - chi2_mass
                    chi2_tot = row0_resid * row0_resid + chi2_rest
                    # P (~16 GB) and the solver's own copy of it (cvxopt's
                    # column-major matrix, or ADMM's Cholesky factor - another
                    # ~16 GB) are both dead here, while chi2_kinmap below may
                    # read a fresh orbit library (~165 GiB at production).
                    # Drop them so the peaks do not stack.
                    del gram_problem, Gw, mass_resid, P, solver
                else:
                    chi2_vector = (np.dot(A, weights) - b) ** 2.0
                    chi2_tot = np.sum(chi2_vector)
                    chi2_kin = np.sum(chi2_vector[self.n_mass_constraints :])
                chi2_kinmap = self.chi2_kinmap(
                    weights, orblib=orblib if orblib_reusable else None
                )
                # save the output
                results = table.Table()
                results["weights"] = weights
                # add chi2 to meta data
                results.meta = {
                    "chi2_tot": chi2_tot,
                    "chi2_kin": chi2_kin,
                    "chi2_kinmap": chi2_kinmap,
                    **self.solver_info,
                }
                results.write(self.weight_file, format="ascii.ecsv", overwrite=True)
                self.logger.info("NNLS problem solved and chi2 calculated.")
            else:
                chi2_tot = chi2_kin = chi2_kinmap = np.nan
            # delete existing .yaml files and copy current config file
            # into model directory
            self.config.copy_config_file(self.direc_with_ml)
        return weights, chi2_tot, chi2_kin, chi2_kinmap


def _make_cvxopt_kktsolver(P_np, a_np, logger=None, log_every=1):
    """Build a custom KKT solver for cvxopt's coneqp, routed through scipy's
    LAPACK instead of cvxopt's own vendored (single-threaded) OpenBLAS.

    cvxopt's generic KKT path does not exploit the structure of our problem:
    G = -I (diagonal) and A is a SINGLE dense row (the total-mass equality).
    Eliminating the z-block gives K = P + W^-2, and the equality row
    eliminates by a scalar Schur complement, i.e. ONE Cholesky per interior
    point iteration plus one triangular solve for K^-1 a^T. cvxopt's own
    generic path costs ~12-15 dpotrf-equivalents per iteration instead of
    one, on top of running through BLAS that is stuck at 0.06 Tflop/s at any
    thread count (measured; scipy's dpotrf/dpotrs hit 0.93-1.33 Tflop/s at
    p=12000-16000). Net measured speedup: 1.76x (p=2000) to 5.95x
    (p=12000), with iterates identical to the default path to ~1e-15.

    SIGN CONVENTION (got this wrong twice - preserve the comment): cvxopt
    solves for (ux, uy, uz) satisfying
        G.ux + uz_scaled = bz    with   G = -I,
    and the f() callback must OVERWRITE bz with W.uz on return (not uz
    itself). With G = -I this makes K = P + W^-2, the reduced right-hand
    side is rx = bx - d*bz (d = di**2, di = W["di"]), and the returned
    bz must be -di*(ux + z). Getting either sign wrong produces
    "ValueError: domain error" plus overflow warnings deep in coneqp, not a
    clean traceback at the call site.

    MEMORY: one extra p x p float64 array is allocated per factorization
    (a copy of P with d added to the diagonal, since dpotrf overwrites its
    input and P must survive to the next iteration) - 16.2 GB at omega
    Cen's p=45000. This is on top of P itself, which coneqp already holds.

    Parameters
    ----------
    P_np : ndarray (p, p)
        Quadratic part of the objective, as a plain numpy array (not a
        cvxopt.matrix). Not modified.
    a_np : ndarray (p,)
        The single equality row's coefficients.
    logger : logging.Logger, optional
        If given, a heartbeat is logged at INFO every `log_every`
        factorizations - the only way to distinguish a slow solve from a
        hung one, since cvxopt's own progress printout goes to stdout (and
        is off by default here).
    log_every : int
        Heartbeat cadence in factorizations. 1 logs every factorization.

    Returns
    -------
    callable
        A function F(W) -> f(bx, by, bz), matching cvxopt's kktsolver
        protocol (see cvxopt.solvers.coneqp docs, "Providing a custom KKT
        solver").
    """
    p = P_np.shape[0]
    a_col = a_np.reshape(p, 1)
    state = {"n": 0, "t0": time.time()}

    def F(W):
        di = np.asarray(W["di"]).ravel()
        d = di * di
        K = np.array(P_np, order="F", copy=True)  # the ONE extra p x p
        K.flat[:: p + 1] += d
        C, info = dpotrf(K, lower=1, clean=0, overwrite_a=1)
        if info:
            raise ArithmeticError(f"P + W^-2 not PD (info={info})")
        Ka = dpotrs(C, a_col, lower=1)[0].ravel()
        s = float(a_np @ Ka)
        state["n"] += 1
        if logger is not None and log_every > 0 and state["n"] % log_every == 0:
            logger.info(
                f"cvxopt custom kktsolver: factorization {state['n']}, "
                f"{time.time() - state['t0']:.1f}s elapsed"
            )

        def f(bx, by, bz):
            x = np.array(bx).ravel()
            y = float(by[0])
            z = np.array(bz).ravel()
            Kr = dpotrs(C, (x - d * z).reshape(p, 1), lower=1)[0].ravel()
            uy = (float(a_np @ Kr) - y) / s
            ux = Kr - uy * Ka
            bx[:] = cvxopt.matrix(ux)
            by[:] = cvxopt.matrix([uy])
            bz[:] = cvxopt.matrix(-di * (ux + z))

        return f

    return F


class CvxoptNonNegSolver:
    """Solver for NNLS problem using CVXOPT

    Solves the QP problem:
        argmin (1/2 beta^T P beta + q beta T)
        subject to (component-wise) beta > 0
        and, optionally, a single linear equality eq_coeff . beta = eq_rhs

    By default (``kktsolver="custom"``) this routes the interior-point KKT
    reduction through scipy's LAPACK rather than cvxopt's own vendored
    OpenBLAS, which is built single-threaded (measured 0.06 Tflop/s at any
    thread count, vs scipy's 0.93-1.33 Tflop/s). At omega Cen's p=45000 the
    default path burned 4262s of wall time in ONE Cholesky factorization in
    a production run (py-spy: stuck in cvxopt/misc.py:factor while 46 other
    threads idled); the custom path finishes the equivalent solve in
    minutes. See ``_make_cvxopt_kktsolver`` for the algorithm and the sign
    convention that took two attempts to get right. The custom solver is
    only valid for exactly one equality row; with zero or more than one it
    is not used, and why is logged at INFO.

    A multi-hour cvxopt solve prints NOTHING to stdout by default
    (``show_progress=False``, preserved here) - the same failure class as a
    previous incident where a silent 31.5h run finished 0/90 models. To
    make that impossible: the status/iteration count/gap/wall time are
    always logged at INFO after the solve regardless of ``show_progress``,
    the custom kktsolver logs a heartbeat every ``log_every``
    factorizations, and a non-``optimal`` status is logged at WARNING
    rather than silently treated as a converged answer.

    Parameters
    ----------
    P : array (p, p)
        quadratic part of objective function
    q : array (p,)
        linear part of objective function
    eq_coeff : array (p,), optional
        coefficients of a single linear equality constraint
    eq_rhs : float, optional
        right-hand side of the equality constraint
    tol : float
        shared value for cvxopt's abstol/reltol/feastol
    maxiters : int
        cvxopt's interior-point iteration cap
    kktsolver : str
        "custom" (default) to use the scipy-LAPACK KKT reduction described
        above when there is exactly one equality row, "default" to always
        use cvxopt's own KKT solver.
    show_progress : bool
        forwarded to cvxopt.solvers.options["show_progress"]; controls
        cvxopt's own stdout printout only. Default False, matching prior
        behaviour. Independent of the INFO-level logging described above,
        which always happens.
    log_every : int
        heartbeat cadence (in factorizations) for the custom kktsolver.
        Only has an effect when the custom kktsolver is actually used.
    logger : logging.Logger, optional
        logger used for the heartbeat and the WARNING on non-convergence.
        If None, a module-level logger is used.

    Attributes
    ----------
    success : bool
        whether solver was successful (status == "optimal")
    status : str
        cvxopt's reported status ("optimal", "unknown", ...)
    iterations : int
        number of interior-point iterations
    gap : float
        final duality gap reported by cvxopt
    elapsed : float
        wall time of the cvxopt.solvers.qp call, in seconds
    kktsolver_used : str
        "custom" or "default", whichever was actually used (may differ
        from the requested ``kktsolver`` if the fallback triggered)
    beta : array (p,)
        solution

    """

    def __init__(
        self,
        P=None,
        q=None,
        eq_coeff=None,
        eq_rhs=None,
        tol=1e-9,
        maxiters=200,
        kktsolver="custom",
        show_progress=False,
        log_every=1,
        logger=None,
    ):
        p = P.shape[0]
        log = logger or logging.getLogger(f"{__name__}.CvxoptNonNegSolver")
        # -I as a SPARSE matrix. The dense np.identity(p) this replaces is
        # p**2 doubles - 16.2 GiB at omega Cen's 45000 orbits - to express a
        # constraint with p nonzeros, and it costs per-iteration work too.
        G = cvxopt.spmatrix(-1.0, range(p), range(p))
        h = cvxopt.matrix(np.zeros(p))
        kwargs = {}
        n_eq_rows = 0
        if eq_coeff is not None:
            # A single linear equality, e.g. total mass. cvxopt handles this
            # natively; expressing it instead as a heavily weighted ROW of the
            # least-squares matrix is what destroys the conditioning of P.
            eq_coeff_arr = np.asarray(eq_coeff, dtype=float)
            n_eq_rows = 1 if eq_coeff_arr.ndim == 1 else eq_coeff_arr.shape[0]
            kwargs["A"] = cvxopt.matrix(eq_coeff_arr.reshape(n_eq_rows, p))
            kwargs["b"] = cvxopt.matrix(np.atleast_1d(np.asarray(eq_rhs, dtype=float)))
        self.kktsolver_used = "default"
        if kktsolver == "custom":
            if n_eq_rows == 1:
                kwargs["kktsolver"] = _make_cvxopt_kktsolver(
                    np.asarray(P, dtype=float),
                    np.asarray(eq_coeff, dtype=float).reshape(p),
                    logger=log,
                    log_every=log_every,
                )
                self.kktsolver_used = "custom"
            else:
                log.info(
                    "cvxopt_kktsolver='custom' requested but there "
                    f"{'is no equality row' if n_eq_rows == 0 else f'are {n_eq_rows} equality rows'} "
                    "(the custom KKT reduction is only valid for exactly "
                    "one); falling back to cvxopt's default KKT solver."
                )
        elif kktsolver != "default":
            raise ValueError(f"Unknown kktsolver {kktsolver!r}")
        # cvxopt.solvers.options is module-global state; leave it as found.
        saved = dict(cvxopt.solvers.options)
        cvxopt.solvers.options.update(
            {
                "abstol": tol,
                "reltol": tol,
                "feastol": tol,
                "maxiters": int(maxiters),
                "show_progress": bool(show_progress),
            }
        )
        t0 = time.time()
        try:
            sol = cvxopt.solvers.qp(cvxopt.matrix(P), cvxopt.matrix(q), G, h, **kwargs)
        finally:
            cvxopt.solvers.options.clear()
            cvxopt.solvers.options.update(saved)
        self.elapsed = time.time() - t0
        self.status = sol["status"]
        self.success = self.status == "optimal"
        self.iterations = sol.get("iterations")
        self.gap = sol.get("gap")
        self.beta = np.squeeze(np.array(sol["x"]))
        log.info(
            f"cvxopt coneqp done: status={self.status}, "
            f"iterations={self.iterations}, gap={self.gap}, "
            f"elapsed={self.elapsed:.2f}s, kktsolver={self.kktsolver_used}"
        )
        if not self.success:
            log.warning(
                f"cvxopt coneqp returned non-optimal status "
                f"'{self.status}' after {self.iterations} iterations; "
                "the returned iterate is NOT a verified optimum."
            )


class AdmmNonNegSolver:
    """Solver for the same NNLS QP as CvxoptNonNegSolver, using ADMM with a
    FIXED penalty rho instead of cvxopt's interior point method.

    Solves:
        argmin 0.5 beta^T P beta + q^T beta
        subject to beta >= 0  and  eq_coeff . beta = eq_rhs   (optional)

    via the splitting (w = z, non-negativity on z, equality kept on w)::

        w-update:  min .5 w'Pw + q'w + (rho/2)||w - z + u||^2  s.t. a'w = M
        z-update:  z = max(w + u, 0)
        u-update:  u += w - z

    The w-update is the same single-equality KKT system as
    ``_make_cvxopt_kktsolver``, but here the matrix being factored,
    M = P + rho*I, does NOT depend on the iterate (rho is fixed) - so it is
    factored ONCE, up front, and every iteration is two triangular solves
    against that one Cholesky factor. This is the entire point of ADMM over
    interior point for this problem: interior point must refactor
    P + W^-2 every iteration because W changes.

    Measured at p=45000 (synthetic P): factor 24.1s at 1.263 Tflop/s, 400
    iterations in 499s, total 8.72 min, peak RSS 15.6 GB (vs ~422 GB for
    the production cvxopt path at the same p). Final residuals reached
    pri=2.4e-10, dual=5.1e-08.

    KNOWN BEHAVIOURS (documented, not bugs):

    - rho changes the ITERATION COUNT by up to 3 orders of magnitude but not
      the converged answer - verified identical to 1e-15 across 4 decades
      of rho. It is a pure cost knob, not a modelling choice. The default
      (``rho=None``) picks ``trace(P) / p``, which matches P's scale.
    - ADMM produces EXACT ZEROS (from the z-update's clip to 0), so its
      support is genuinely sparse. cvxopt's interior point does NOT do
      this - measured 1000/1000 nonzero weights at almost every problem
      scale. Neither is a defect: they are different optima of the same
      convex problem seen through different stopping rules, and ADMM's
      sparsity is a legitimate property of the fixed-point iterate, not
      thresholding applied after the fact.
    - A diagonal ridge added to P (P.flat[::p+1] += lam*scale) both
      improves conditioning and collapses the ADMM iteration count
      sharply (measured 3335 -> 30 iterations at lam=10, p=8000). This
      solver does not add a ridge itself, but a caller doing so gets a
      compounding benefit, not just a conditioning one.

    Parameters
    ----------
    P : array (p, p)
        quadratic part of the objective
    q : array (p,)
        linear part of the objective
    eq_coeff : array (p,), optional
        coefficients of a single linear equality constraint (e.g. total
        mass). Required in practice for this problem's use in dynamite,
        but the algebra tolerates it being all-ones etc.
    eq_rhs : float, optional
        right-hand side of the equality constraint
    rho : float, optional
        fixed ADMM penalty. If None, defaults to trace(P)/p (see above).
    alpha : float, optional
        over-relaxation factor in (0, 2). The z- and u-updates use the
        extrapolated ``w_hat = alpha*w + (1-alpha)*z_old`` instead of ``w``.
        1.0 is exactly the unrelaxed method; 1.5-1.8 typically converges in
        1.2-2x fewer iterations with no extra memory or refactorization.
    max_iters : int
        iteration cap
    tol : float
        convergence tolerance on the normalised primal and dual residuals
        (see ``r_pri``/``r_dual`` below); both must be below ``tol``.
    logger : logging.Logger, optional
        used only if the caller wants heartbeats in the future; currently
        unused internally beyond being accepted (kept symmetric with
        CvxoptNonNegSolver's signature).
    polish_tol : float, optional
        None (default): plain ADMM. Otherwise finish by a certified direct
        solve on the stabilised support (:class:`_AdmmPolish`), accepted when
        its KKT gap is <= polish_tol in chi2 units, chi2 = chi2_scale *
        (x'Px + 2q'x) + const; ridge_shift = the diagonal ridge already in P.
        float64 only.

    Attributes
    ----------
    success : bool
        whether both residuals were below tol within max_iters
    status : str
        "optimal" or "unknown" (mirrors cvxopt's vocabulary so callers can
        treat the two solvers uniformly)
    iterations : int
        number of ADMM iterations run
    rho : float
        the rho actually used (resolved from None if applicable)
    alpha : float
        the over-relaxation factor actually used
    precision : str
        'float64' (default) factors M in f64; 'float32' factors in f32
        (half the factor memory, faster bandwidth-bound solves) with
        f64 iterates. No refinement step, by design — see the comment
        at the factor branch.
    r_pri, r_dual : float
        final normalised primal/dual residuals
    elapsed : float
        wall time of factorization + iteration, in seconds
    beta : array (p,)
        solution: the z-iterate (which carries the exact zeros), rescaled by
        a positive scalar onto the equality hyperplane so that both
        constraints hold exactly at the returned point (see solve loop)
    eq_residual : float
        |eq_coeff @ beta - eq_rhs| at the returned iterate; ~0 by
        construction, kept as a check

    """

    def __init__(
        self,
        P=None,
        q=None,
        eq_coeff=None,
        eq_rhs=None,
        rho=None,
        alpha=1.0,
        max_iters=4000,
        tol=1e-11,
        logger=None,
        factor_in_place=False,
        precision="float64",
        z0=None,
        u0=None,
        polish_tol=None,
        chi2_scale=1.0,
        ridge_shift=0.0,
    ):
        if precision not in ("float64", "float32"):
            raise ValueError(
                f"ADMM precision must be 'float64' or 'float32', got {precision!r}"
            )
        if factor_in_place and precision != "float64":
            raise ValueError(
                "factor_in_place consumes the caller's f64 P buffer; "
                "it cannot produce an f32 factor. Pass precision='float64'."
            )
        self.precision = precision
        p = P.shape[0]
        a_np = np.asarray(eq_coeff, dtype=float).reshape(p)
        m = float(eq_rhs)
        q_np = np.asarray(q, dtype=float).reshape(p)
        P_np = np.asarray(P, dtype=float)

        if rho is None:
            rho = float(np.trace(P_np)) / p
        self.rho = float(rho)
        alpha = float(alpha)
        if not 0.0 < alpha < 2.0:
            raise ValueError(
                f"ADMM over-relaxation alpha must be in (0, 2), got {alpha}"
            )
        self.alpha = alpha

        t0 = time.time()
        if factor_in_place:
            # DESTROY P: add rho to its diagonal and factor it into its own
            # buffer. The caller must drop every reference to P afterwards -
            # the Cholesky factor C *is* the old P's memory. Saves one full
            # p x p copy (~16 GB at omega Cen) and leaves only C resident
            # for the iterations.
            if P_np.dtype != np.float64:
                raise ValueError("factor_in_place requires a float64 P")
            # dpotrf(overwrite_a=1) can only write in place into an
            # F-contiguous buffer; handed a C-ordered array it silently
            # makes the very p x p copy this flag exists to avoid (16 GB at
            # p=45000), leaving P's diagonal mutated while the factor lives
            # somewhere else. P is symmetric, so a C-ordered P is already
            # F-ordered data under the opposite triangle - reinterpret it
            # rather than copying, and refuse anything genuinely
            # non-contiguous.
            if not P_np.flags["F_CONTIGUOUS"]:
                if P_np.flags["C_CONTIGUOUS"]:
                    # same buffer, transposed view: symmetric so the values
                    # are unchanged, and the view IS F-contiguous
                    P_np = P_np.T
                else:
                    raise ValueError("factor_in_place requires a contiguous P")
        elif precision == "float32":
            # Mixed precision: the factor workspace is ONE f32 p x p (8 GB
            # at omega Cen, half the f64 factor), while every iterate,
            # residual and the returned weights stay f64. There is
            # deliberately NO iterative refinement: refinement needs f64
            # M matvecs, i.e. the f64 P resident next to the factor,
            # which negates the saving. ADMM is a fixed-point iteration
            # and absorbs f32 solve errors to first order; the residual
            # test below runs in f64 and is the arbiter. If agreement
            # ever fails, the fallback is refinement + kept f64 P.
            P_np = np.array(P_np, order="F", dtype=np.float32)
        else:
            P_np = np.array(P_np, order="F", copy=True)  # the ONE extra p x p
        # diag(P) before rho: with the factor's untouched upper triangle it is P again (polish)
        p_diag = P_np.diagonal().astype(float) if polish_tol is not None else None
        P_np.flat[:: p + 1] += self.rho
        _p_buffer = P_np  # only to verify the in-place promise below
        # NOTE: dpotrf/dpotrs are the double-only wrappers (f32 input is
        # silently upcast); the f32 path must call spotrf/spotrs instead.
        if precision == "float32":
            C, info = spotrf(P_np, lower=1, clean=0, overwrite_a=1)
        else:
            C, info = dpotrf(P_np, lower=1, clean=0, overwrite_a=1)
        if factor_in_place and not np.shares_memory(C, _p_buffer):
            # the saving did not happen; say so rather than silently using
            # 2x the memory the caller budgeted for
            (logger or logging.getLogger(f"{__name__}.AdmmNonNegSolver")).warning(
                "factor_in_place=True but LAPACK still copied P; the "
                "expected memory saving did NOT occur."
            )
        del P_np, _p_buffer
        if info:
            raise ArithmeticError(f"P + rho*I not PD (info={info})")
        if precision == "float32":
            def _msolve(b, _C=C):
                x, _ = spotrs(
                    _C, np.asarray(b, dtype=np.float32).reshape(p, 1), lower=1)
                return np.asarray(x.ravel(), dtype=float)
        elif _fast_orblib.available() and p >= 2048 and C.flags["F_CONTIGUOUS"]:
            def _msolve(b, _C=C):
                return _fast_orblib.potrs_lower_f64(_C, b)
        else:
            def _msolve(b, _C=C):
                return dpotrs(
                    _C, np.asarray(b, dtype=float).reshape(p, 1), lower=1
                )[0].ravel()
        # dpotrf(clean=0) leaves the UNUSED triangle of C as garbage: nothing
        # may ever read C with a dense product. dpotrs below and dtrmv in
        # gram_quadratic_form both respect triangularity.
        self.chol_factor = C
        Ka = _msolve(a_np)
        s = float(a_np @ Ka)

        # Warm start: seed the (z, u) splitting from a nearby solution.
        # z0 is a previous weight vector (exact zeros are FINE here — the
        # z-update re-projects every coordinate each iteration, so an orbit
        # can re-activate freely); u0 is the matching previous dual. Both
        # default to zero = today's cold start.
        z = np.zeros(p) if z0 is None else np.asarray(z0, dtype=float).copy()
        u = np.zeros(p) if u0 is None else np.asarray(u0, dtype=float).copy()
        w = z.copy()
        r_pri = r_dual = np.inf
        polish = None
        if polish_tol is not None and precision == "float64":
            polish = _AdmmPolish(C, p_diag, q_np, a_np, m, self.rho, tol=float(polish_tol),
                                 chi2_scale=float(chi2_scale), ridge_shift=ridge_shift)
        self.polished, self.polish_gap, self.polish_attempts = False, np.nan, 0
        self.polish_enabled = polish is not None
        it = 0
        for it in range(1, int(max_iters) + 1):
            r = _msolve(self.rho * (z - u) - q_np)
            nu = (float(a_np @ r) - m) / s
            w = r - nu * Ka
            z_old = z
            # Over-relaxation: project the extrapolated w_hat instead of w.
            # At alpha=1.0 this is bitwise today's update (1.0*w is exact,
            # 0.0*z_old is +0.0 since z >= 0), so the relaxation is a strict
            # generalization, pinned by test_alpha_one_is_identical.
            w_hat = self.alpha * w + (1.0 - self.alpha) * z_old
            z = np.maximum(w_hat + u, 0.0)
            u = u + w_hat - z
            r_pri = float(np.linalg.norm(w - z))
            r_dual = float(self.rho * self.alpha * np.linalg.norm(z - z_old))
            scale = max(np.linalg.norm(w), np.linalg.norm(z), 1.0)
            r_pri /= scale
            r_dual /= scale
            if r_pri < tol and r_dual < tol:
                break
            done = None if polish is None else polish.step(z, it)
            if done is not None:  # certified optimum: KKT gap <= polish_tol (chi2 units)
                z, u = done
                w = z
                self.polished = True
                break
        self.polish_rounds = self.polish_max_support = 0
        if polish is not None:
            self.polish_gap, self.polish_attempts = polish.gap, polish.attempts
            self.polish_rounds, self.polish_max_support = polish.rounds, polish.max_support
        self.elapsed = time.time() - t0
        self.iterations = it
        self.r_pri = r_pri
        self.r_dual = r_dual
        self.success = bool(r_pri < tol and r_dual < tol) or self.polished
        self.status = "optimal" if self.success else "unknown"
        # Which iterate to hand back. z carries the exact zeros but only w
        # satisfies the equality: they agree only in the limit r_pri -> 0,
        # and this solver is documented not to reach its default tolerance
        # at ridge_lambda=0. Returning z unrepaired charges the residual
        # mass violation to chi2 through 1/econ[0] (1e8 at production),
        # SQUARED - measured 5.2e12 against a true chi2 of 0.11 at
        # r_pri=3.1e-4, which would wreck the chi2 that model.py ranks on.
        # Rescaling z by a positive scalar lands it exactly on the equality
        # hyperplane while preserving z >= 0 and its exact zeros.
        eq_before = float(a_np @ z)
        if eq_before > 0.0:
            z = z * (m / eq_before)
        else:
            log_ = logger or logging.getLogger(f"{__name__}.AdmmNonNegSolver")
            log_.warning(
                f"ADMM: cannot rescale onto the mass equality (a@z="
                f"{eq_before:.3e} <= 0); returning the unrepaired iterate."
            )
        self.eq_residual = abs(float(a_np @ z) - m)
        self.beta = z
        # Records for warm-starting a neighbour solve: (z, u) at exit.
        self.z_exit = z.copy()
        self.u_exit = u.copy()
        log = logger or logging.getLogger(f"{__name__}.AdmmNonNegSolver")
        log.info(
            f"ADMM done: status={self.status}, iterations={self.iterations}, "
            f"rho={self.rho:.6e}, alpha={self.alpha:.3f}, "
            f"precision={self.precision}, "
            f"r_pri={self.r_pri:.3e}, "
            f"r_dual={self.r_dual:.3e}, elapsed={self.elapsed:.2f}s, "
            f"polished={self.polished} (gap={self.polish_gap:.3g}, "
            f"attempts={self.polish_attempts}, rounds={self.polish_rounds}, "
            f"max_support={self.polish_max_support})"
        )
        if not self.success:
            log.warning(
                f"ADMM did not converge to tol={tol:.1e} within "
                f"{self.iterations} iterations (r_pri={self.r_pri:.3e}, "
                f"r_dual={self.r_dual:.3e}); the returned iterate is NOT a "
                "verified optimum."
            )

    def gram_quadratic_form(self, w, extra_shift=0.0):
        """``w' P_solver w`` from the Cholesky factor alone - no P needed.

        C factors M = P_solver + rho*I, so

            w'P_solver w = ||C' w||^2 - (rho + extra_shift) * ||w||^2

        where ``extra_shift`` is any diagonal the CALLER added to P before
        handing it over (e.g. a pre-added ridge lam*mean_diag(P)): the
        identity subtracts exactly what was factored relative to the
        reference form wanted. Production chi2 lives on the UNREGULARISED
        Gram matrix, so a caller that pre-ridged P passes
        extra_shift=lam*mean_diag.

        Accuracy: pure cancellation rounding, measured rel err == eps*R with
        R = shift*||w||^2 / w'Pw (PM_grid/_diag_21_admm_free/NOTES.md):
        ~1e-16 on converged solutions, worst measured 7.5e-12 on an exact
        smallest-eigenvector direction. Uses dtrmv because dpotrf(clean=0)
        leaves C's unused triangle as garbage - a dense C.T@w is WRONG by
        O(1) (pinned in dev_tests/test_admm_free_p.py).
        """
        C = np.asarray(self.chol_factor, dtype=float)  # no-op at f64;
        # an f32 factor is upcast here (transient) so the form stays exact
        Lt_w = dtrmv(C, np.asarray(w, dtype=float).ravel(), lower=1, trans=1)
        if np.ndim(extra_shift):  # a per-column ridge (ridge_mode); the scalar path below is unchanged
            w = np.asarray(w, dtype=float).ravel()
            return float(Lt_w @ Lt_w - self.rho * float(w @ w) - float(np.sum(extra_shift * w * w)))
        shift = self.rho + float(extra_shift)
        return float(Lt_w @ Lt_w - shift * float(w @ w))


# end
