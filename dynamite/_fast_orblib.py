"""Optional C/OpenMP accelerator for hot orbit-library I/O and Gram scatter.

Falls back cleanly to pure Python/NumPy when ``libfast_orblib.so`` is absent.
"""

import ctypes
import os
from typing import cast

import numpy as np
from numpy.typing import DTypeLike

from dynamite._array_types import Float, Int, Shaped

I64 = Int[np.ndarray, " p"]
F64Mat = Float[np.ndarray, "m n"]

_LIB: ctypes.CDLL | None = None
_SO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfast_orblib.so")
if os.path.isfile(_SO_PATH):
    try:
        _lib = ctypes.CDLL(_SO_PATH)
        _u8p = ctypes.POINTER(ctypes.c_uint8)
        _i64p = ctypes.POINTER(ctypes.c_int64)
        _f64p = ctypes.POINTER(ctypes.c_double)
        _f32p = ctypes.POINTER(ctypes.c_float)

        _lib.walk_pm_records_c.argtypes = [
            _u8p,
            ctypes.c_int64,
            ctypes.c_int64,
            _i64p,
            _i64p,
            _i64p,
            _i64p,
            _i64p,
        ]
        _lib.walk_pm_records_c.restype = ctypes.c_int

        _lib.walk_losvd_records_c.argtypes = [
            _u8p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            _i64p,
            _i64p,
            _i64p,
        ]
        _lib.walk_losvd_records_c.restype = ctypes.c_int

        _lib.count_records_c.argtypes = [_u8p, ctypes.c_int64, ctypes.c_int64]
        _lib.count_records_c.restype = ctypes.c_int64

        _lib.scatter_add_upper_f64.argtypes = [
            _f64p,
            ctypes.c_int64,
            _f64p,
            ctypes.c_int64,
            _i64p,
        ]
        _lib.scatter_add_upper_f64.restype = None

        _lib.scatter_add_upper_f32_to_f64.argtypes = [
            _f64p,
            ctypes.c_int64,
            _f32p,
            ctypes.c_int64,
            _i64p,
        ]
        _lib.scatter_add_upper_f32_to_f64.restype = None

        _lib.read_qgrid_density_c.argtypes = [
            _u8p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            _i64p,
            _f64p,
        ]
        _lib.read_qgrid_density_c.restype = ctypes.c_int

        _lib.walk_pm_records_fd_c.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            _i64p,
            _i64p,
            _i64p,
            _i64p,
            _i64p,
        ]
        _lib.walk_pm_records_fd_c.restype = ctypes.c_int

        _lib.walk_losvd_records_fd_c.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_int64,
            _i64p,
            _i64p,
            _i64p,
        ]
        _lib.walk_losvd_records_fd_c.restype = ctypes.c_int

        _lib.read_qgrid_density_fd_c.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            _i64p,
            _f64p,
        ]
        _lib.read_qgrid_density_fd_c.restype = ctypes.c_int

        _i32p = ctypes.POINTER(ctypes.c_int32)
        _lib.count_row_nnz_f64_colmajor.argtypes = [_f64p, ctypes.c_int64, ctypes.c_int64, _i32p]
        _lib.count_row_nnz_f64_colmajor.restype = None

        _lib.count_row_nnz_f64_rowmajor.argtypes = [_f64p, ctypes.c_int64, ctypes.c_int64, _i32p]
        _lib.count_row_nnz_f64_rowmajor.restype = None

        _lib.dense_rowmajor_sparse_ata_upper_f64.argtypes = [_f64p, ctypes.c_int64, ctypes.c_int64, _f64p]
        _lib.dense_rowmajor_sparse_ata_upper_f64.restype = None

        _lib.scatter_pm_hist_c.argtypes = [
            _u8p,
            ctypes.c_int64,
            ctypes.c_int64,
            _i64p,
            _i64p,
            ctypes.c_int64,
            _i64p,
            _i64p,
            _i64p,
            _i64p,
            _i64p,
            ctypes.c_int64,
            ctypes.c_int64,
            _f64p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
        ]
        _lib.scatter_pm_hist_c.restype = None
        _lib.scatter_pm_hist_f32_c.argtypes = [
            _u8p,
            ctypes.c_int64,
            ctypes.c_int64,
            _i64p,
            _i64p,
            ctypes.c_int64,
            _i64p,
            _i64p,
            _i64p,
            _i64p,
            _i64p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
        ]
        _lib.scatter_pm_hist_f32_c.restype = None

        _lib.set_omp_threads_c.argtypes = [ctypes.c_int]
        _lib.set_omp_threads_c.restype = None

        _lib.potrs_lower_f64_omp.argtypes = [_f64p, ctypes.c_int64, _f64p]
        _lib.potrs_lower_f64_omp.restype = None

        _lib.pack_kin_block_and_nnz_f32_c.argtypes = [
            _f32p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            _f64p,
            _f64p,
            _i32p,
        ]
        _lib.pack_kin_block_and_nnz_f32_c.restype = None

        _lib.pack_kin_block_and_nnz_f64_c.argtypes = [
            _f64p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            _f64p,
            _f64p,
            _i32p,
        ]
        _lib.pack_kin_block_and_nnz_f64_c.restype = None

        for _nm, _tp in (("pack_kin_block_strided_f32_c", _f32p), ("pack_kin_block_strided_f64_c", _f64p)):
            getattr(_lib, _nm).argtypes = [_tp, *[ctypes.c_int64] * 5, _f64p, _f64p, _i32p]
            getattr(_lib, _nm).restype = None

        _lib.sparse_ata_upper_rows_f64_c.argtypes = [_f64p, ctypes.c_int64, _i64p, ctypes.c_int64, _f64p]
        _lib.sparse_ata_upper_rows_f64_c.restype = None

        _lib.active_cols_rows_f64_c.argtypes = [_f64p, ctypes.c_int64, _i64p, ctypes.c_int64, _i64p]
        _lib.active_cols_rows_f64_c.restype = ctypes.c_int64

        _lib.gather_rows_cols_c_to_f_f64_c.argtypes = [
            _f64p,
            ctypes.c_int64,
            _i64p,
            ctypes.c_int64,
            _i64p,
            ctypes.c_int64,
            _f64p,
        ]
        _lib.gather_rows_cols_c_to_f_f64_c.restype = None

        _lib.gather_rows_cols_c_to_f_f32_c.argtypes = [
            _f64p,
            ctypes.c_int64,
            _i64p,
            ctypes.c_int64,
            _i64p,
            ctypes.c_int64,
            _f32p,
        ]
        _lib.gather_rows_cols_c_to_f_f32_c.restype = None

        _lib.gather_rows_cols_c_to_c_f64_c.argtypes = [
            _f64p,
            ctypes.c_int64,
            _i64p,
            ctypes.c_int64,
            _i64p,
            ctypes.c_int64,
            _f64p,
        ]
        _lib.gather_rows_cols_c_to_c_f64_c.restype = None

        _lib.gather_rows_cols_c_to_c_f32_c.argtypes = [
            _f64p,
            ctypes.c_int64,
            _i64p,
            ctypes.c_int64,
            _i64p,
            ctypes.c_int64,
            _f32p,
        ]
        _lib.gather_rows_cols_c_to_c_f32_c.restype = None

        _lib.gather_rows_c_f64_c.argtypes = [_f64p, ctypes.c_int64, _i64p, ctypes.c_int64, _f64p]
        _lib.gather_rows_c_f64_c.restype = None

        _LIB = _lib
    except OSError:
        _LIB = None


def _check_index(idx: np.ndarray, n: int, what: str) -> None:
    """Index arrays go to C unchecked, so check them here: every entry in [0, n)."""
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError(f"{what}: indices [{int(idx.min())}, {int(idx.max())}] outside [0, {n})")


def _check_pm_records(  # noqa: PLR0913  # the record arrays of scatter_pm_hist
    buf: Shaped[np.ndarray, " b"],
    norb: int,
    n_ap_file: int,
    ks: I64,
    ka: I64,
    recs: tuple[I64, I64, I64, I64, I64],
    centre: tuple[int, int],
    out_shape: tuple[int, ...],
) -> None:
    """Every write and read of :func:`scatter_pm_hist`'s C kernel inside ``out`` and ``buf``."""
    start, ivmin0, ivmin1, n0, nv = recs
    n_rec = norb * n_ap_file
    if out_shape[0] < norb or min(a.size for a in recs) < n_rec:
        raise IndexError(f"scatter_pm_hist: {norb} orbits x {n_ap_file} apertures exceed out or the record arrays")
    _check_index(ks, n_ap_file, "scatter_pm_hist kept_slots")
    _check_index(ka, out_shape[3], "scatter_pm_hist kept_local_ap")
    k = (np.arange(norb, dtype=np.int64)[:, None] * n_ap_file + ks[None, :]).ravel()
    k = k[nv[k] > 0]
    if k.size == 0:
        return
    rows, cols = ivmin0[k] + centre[0], ivmin1[k] + centre[1]
    i32 = np.frombuffer(buf.data, dtype="<i4", count=buf.size // 4)
    in_hdr = (start[k] >= 1) & (start[k] - 1 < i32.size)
    rec_bytes = np.where(in_hdr, i32[np.where(in_hdr, start[k] - 1, 0)], -1)
    bad = (
        (n0[k] <= 0)
        | (rows < 0)
        | (rows + n0[k] > out_shape[1])
        | (cols < 0)
        | (cols + nv[k] // np.maximum(n0[k], 1) > out_shape[2])
        | (~in_hdr)
        | ((rec_bytes != nv[k] * 8) & (rec_bytes != nv[k] * 4))
        | (start[k] * 4 + rec_bytes > buf.size)
    )
    if bad.any():
        raise IndexError(f"scatter_pm_hist: {int(bad.sum())} records fall outside the histogram or the buffer")


def _check_pack(src: np.ndarray, r0: int, m: int, econ: np.ndarray, out_C: np.ndarray) -> None:
    """Columns [r0, r0 + m) of the C-ordered ``src`` (n_orbs, stride) into ``out_C`` (m, n_orbs)."""
    if not (src.flags["C_CONTIGUOUS"] and out_C.flags["C_CONTIGUOUS"]) or out_C.dtype != np.float64:
        raise IndexError("pack_kin_block_and_nnz: src and out_C must be C-contiguous, out_C float64")
    if r0 < 0 or r0 + m > src.shape[1] or econ.size < m or out_C.shape != (m, src.shape[0]):
        raise IndexError(
            f"pack_kin_block_and_nnz: rows [{r0}, {r0 + m}) of src {src.shape}, "
            f"econ ({econ.size},), out_C {out_C.shape}"
        )


def _loaded() -> ctypes.CDLL:
    """``_LIB`` for callers that already checked :func:`available` (None still fails on attribute access)."""
    return cast("ctypes.CDLL", _LIB)


def available() -> bool:
    return _LIB is not None


def walk_pm_records_file(fname: str, n_pairs: int) -> tuple[I64, I64, I64, I64, I64] | None:
    """Stream-walk 2D PM histogram records directly from a file path via 16 MB
    sequential read() syscalls (avoids GPFS 4 KB mmap page-fault storms while
    warming the OS page cache for subsequent scatter_pm_hist passes)."""
    if _LIB is None:
        return None
    start = np.empty(n_pairs, dtype=np.int64)
    ivmin0 = np.empty(n_pairs, dtype=np.int64)
    ivmin1 = np.empty(n_pairs, dtype=np.int64)
    n0 = np.empty(n_pairs, dtype=np.int64)
    nv = np.empty(n_pairs, dtype=np.int64)
    rc = _LIB.walk_pm_records_fd_c(
        os.fsencode(fname),
        int(n_pairs),
        start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        nv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise IndexError("truncated pm_hist file")
    return start, ivmin0, ivmin1, n0, nv


def walk_losvd_records_file(fname: str, header_bytes: int, n_pairs: int) -> tuple[I64, I64, I64] | None:
    """Stream-walk 1D LOSVD histogram records directly from a file path via 16 MB
    sequential read() syscalls."""
    if _LIB is None:
        return None
    start = np.empty(n_pairs, dtype=np.int64)
    ivmin = np.empty(n_pairs, dtype=np.int64)
    nv = np.empty(n_pairs, dtype=np.int64)
    rc = _LIB.walk_losvd_records_fd_c(
        os.fsencode(fname),
        int(header_bytes),
        int(n_pairs),
        start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        nv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise IndexError("truncated losvd_hist file")
    return start, ivmin, nv


def walk_pm_records(buf: Shaped[np.ndarray, " b"], n_pairs: int) -> tuple[I64, I64, I64, I64, I64] | None:
    if _LIB is None:
        return None
    buf = np.ascontiguousarray(buf, dtype=np.uint8)
    start = np.empty(n_pairs, dtype=np.int64)
    ivmin0 = np.empty(n_pairs, dtype=np.int64)
    ivmin1 = np.empty(n_pairs, dtype=np.int64)
    n0 = np.empty(n_pairs, dtype=np.int64)
    nv = np.empty(n_pairs, dtype=np.int64)
    rc = _LIB.walk_pm_records_c(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.nbytes),
        int(n_pairs),
        start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        nv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise IndexError("truncated pm_hist buffer")
    return start, ivmin0, ivmin1, n0, nv


def walk_losvd_records(buf: Shaped[np.ndarray, " b"], header_bytes: int, n_pairs: int) -> tuple[I64, I64, I64] | None:
    if _LIB is None:
        return None
    buf = np.ascontiguousarray(buf, dtype=np.uint8)
    start = np.empty(n_pairs, dtype=np.int64)
    ivmin = np.empty(n_pairs, dtype=np.int64)
    nv = np.empty(n_pairs, dtype=np.int64)
    rc = _LIB.walk_losvd_records_c(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.nbytes),
        int(header_bytes),
        int(n_pairs),
        start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        nv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise IndexError("truncated losvd_hist buffer")
    return start, ivmin, nv


def count_records(buf: Shaped[np.ndarray, " b"], start: int, end: int) -> int | None:
    if _LIB is None:
        return None
    # Note: buf may be a memmap (already contiguous uint8)
    if not buf.flags["C_CONTIGUOUS"] or buf.dtype != np.uint8:
        return None
    rc = _LIB.count_records_c(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(start),
        int(end),
    )
    if rc < 0:
        raise ValueError("record length markers disagree or truncated file")
    return int(rc)


def scatter_add_upper(G: Float[np.ndarray, "n n"], sub: Float[np.ndarray, "m m"], idx: Int[np.ndarray, " m"]) -> None:
    """Add upper triangle of column-major `sub` (m, m) into column-major `G` (n, n)
    at strictly increasing int64 indices `idx` (m,)."""
    assert G.flags["F_CONTIGUOUS"]
    assert G.dtype == np.float64
    assert sub.flags["F_CONTIGUOUS"]
    n = G.shape[0]
    m = sub.shape[0]
    idx64 = np.ascontiguousarray(idx, dtype=np.int64)
    if G.shape != (n, n) or sub.shape != (m, m) or idx64.size != m:
        raise IndexError(f"scatter_add_upper: G {G.shape}, sub {sub.shape}, idx ({idx64.size},) do not match")
    _check_index(idx64, n, "scatter_add_upper idx")
    if _LIB is not None:
        if sub.dtype == np.float64:
            _LIB.scatter_add_upper_f64(
                G.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(n),
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(m),
                idx64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
            return
        if sub.dtype == np.float32:
            _LIB.scatter_add_upper_f32_to_f64(
                G.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(n),
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(m),
                idx64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
            return
    G[np.ix_(idx64, idx64)] += sub


def read_qgrid_density(
    fname: str, header_bytes: int, norb: int, n_dith3: int, grid_shape: tuple[int, ...], size_ql: int
) -> tuple[Int[np.ndarray, "o d"], Float[np.ndarray, "o ..."]] | None:
    """Sequential 16 MB streamed read + OpenMP unpack of (orbtypes, density_3D)
    from uncompressed qgrid.dat. Avoids cold GPFS mmap page-fault storms."""
    if _LIB is None:
        return None
    n_cells = int(np.prod(grid_shape))
    orbtypes = np.empty((norb, n_dith3), dtype=np.int64)
    density = np.empty((norb, *tuple(grid_shape)), dtype=np.float64)
    rc = _LIB.read_qgrid_density_fd_c(
        os.fsencode(fname),
        int(header_bytes),
        int(norb),
        int(n_dith3),
        int(n_cells),
        int(size_ql),
        orbtypes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        density.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        return None
    return orbtypes, density


def count_row_nnz(A: F64Mat) -> Int[np.ndarray, " m"] | None:
    """Return int32 array (m,) of exact nonzero counts per row of float64 A (m, n)."""
    if _LIB is None or A.dtype != np.float64:
        return None
    m, n = A.shape
    out = np.empty(m, dtype=np.int32)
    if A.flags["F_CONTIGUOUS"]:
        _LIB.count_row_nnz_f64_colmajor(
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(m),
            int(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out
    if A.flags["C_CONTIGUOUS"]:
        _LIB.count_row_nnz_f64_rowmajor(
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(m),
            int(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out
    return None


def sparse_ata_upper_f64(A_sp: F64Mat, G: Float[np.ndarray, "n n"]) -> None:
    """Accumulate upper triangle of A_sp^T @ A_sp into column-major float64 G."""
    assert _LIB is not None
    assert G.flags["F_CONTIGUOUS"]
    assert G.dtype == np.float64
    A_c = np.ascontiguousarray(A_sp, dtype=np.float64)
    if G.shape != (A_c.shape[1], A_c.shape[1]):
        raise IndexError(f"sparse_ata_upper_f64: G {G.shape} for A {A_c.shape}")
    _LIB.dense_rowmajor_sparse_ata_upper_f64(
        A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(A_c.shape[0]),
        int(A_c.shape[1]),
        G.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )


def scatter_pm_hist(  # noqa: PLR0913  # mirrors the C signature; frozen
    buf: Shaped[np.ndarray, " b"],
    norb: int,
    n_ap_file: int,
    kept_slots: Int[np.ndarray, " k"],
    kept_local_ap: Int[np.ndarray, " k"],
    start: I64,
    ivmin0: I64,
    ivmin1: I64,
    n0: I64,
    nv: I64,
    centre0: int,
    centre1: int,
    out: Float[np.ndarray, "o x y a"],
) -> bool:
    if _LIB is None or not out.flags["C_CONTIGUOUS"] or out.dtype not in (np.float64, np.float32):
        return False
    ks = np.ascontiguousarray(kept_slots, dtype=np.int64)
    ka = np.ascontiguousarray(kept_local_ap, dtype=np.int64)
    if ks.size != ka.size:
        raise IndexError(f"scatter_pm_hist: {ks.size} kept slots but {ka.size} local apertures")
    _check_pm_records(buf, norb, n_ap_file, ks, ka, (start, ivmin0, ivmin1, n0, nv), (centre0, centre1), out.shape)
    nv0, nv1, na = out.shape[1], out.shape[2], out.shape[3]
    if out.dtype == np.float64:
        fn, ctype = _LIB.scatter_pm_hist_c, ctypes.c_double
    else:
        fn, ctype = _LIB.scatter_pm_hist_f32_c, ctypes.c_float
    fn(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(norb),
        int(n_ap_file),
        ks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ka.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(ks.size),
        start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        nv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(centre0),
        int(centre1),
        out.ctypes.data_as(ctypes.POINTER(ctype)),
        int(nv0),
        int(nv1),
        int(na),
    )
    return True


def set_omp_threads(n: int) -> None:
    if _LIB is not None and int(n) > 0:
        _LIB.set_omp_threads_c(int(n))


def potrs_lower_f64(L: Float[np.ndarray, "n n"], b: Float[np.ndarray, "n ..."]) -> Float[np.ndarray, " n"]:
    x = np.array(b, dtype=np.float64, copy=True).ravel()
    if L.shape != (x.size, x.size):
        raise IndexError(f"potrs_lower_f64: L {L.shape} for b of size {x.size}")
    _loaded().potrs_lower_f64_omp(
        L.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(L.shape[0]),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return x


def pack_kin_block_and_nnz_f32(
    src: Float[np.ndarray, "r n"], r0: int, m: int, econ: Float[np.ndarray, " m"], out_C: F64Mat
) -> Int[np.ndarray, " m"]:
    rnnz = np.empty(int(m), dtype=np.int32)
    e = np.ascontiguousarray(econ, dtype=np.float64)
    _check_pack(src, r0, m, e, out_C)
    _loaded().pack_kin_block_and_nnz_f32_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(src.shape[0]),
        int(src.shape[1]),
        int(r0),
        int(m),
        e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rnnz.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return rnnz


def sparse_ata_upper_rows_f64(A_C: F64Mat, rows: Int[np.ndarray, " k"], G: Float[np.ndarray, "n n"]) -> None:
    r64 = np.ascontiguousarray(rows, dtype=np.int64)
    _check_index(r64, A_C.shape[0], "sparse_ata_upper_rows_f64 rows")
    if G.shape != (A_C.shape[1], A_C.shape[1]):
        raise IndexError(f"sparse_ata_upper_rows_f64: G {G.shape} for A {A_C.shape}")
    _loaded().sparse_ata_upper_rows_f64_c(
        A_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(A_C.shape[1]),
        r64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(r64.size),
        G.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )


def active_cols_rows_f64(A_C: F64Mat, rows: Int[np.ndarray, " k"]) -> Int[np.ndarray, " c"]:
    r64 = np.ascontiguousarray(rows, dtype=np.int64)
    _check_index(r64, A_C.shape[0], "active_cols_rows_f64 rows")
    out = np.empty(A_C.shape[1], dtype=np.int64)
    k = int(
        _loaded().active_cols_rows_f64_c(
            A_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(A_C.shape[1]),
            r64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(r64.size),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
    )
    return out[:k]


def pack_kin_block_and_nnz_f64(
    src: Float[np.ndarray, "r n"], r0: int, m: int, econ: Float[np.ndarray, " m"], out_C: F64Mat
) -> Int[np.ndarray, " m"]:
    rnnz = np.empty(int(m), dtype=np.int32)
    e = np.ascontiguousarray(econ, dtype=np.float64)
    _check_pack(src, r0, m, e, out_C)
    _loaded().pack_kin_block_and_nnz_f64_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(src.shape[0]),
        int(src.shape[1]),
        int(r0),
        int(m),
        e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rnnz.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return rnnz


def pack_kin_block_strided(
    base: Float[np.ndarray, "o ..."], r0: int, m: int, econ: Float[np.ndarray, " m"], out_C: F64Mat
) -> Int[np.ndarray, " m"]:
    """``pack_kin_block_and_nnz_*`` on ``np.moveaxis(base, -1, 1).reshape(n_orbs, -1)`` without that copy.

    ``base``: C-ordered (n_orbs, nvx, nvy, n_ap), f32 or f64. Bit-identical output and row nnz.
    """
    if not base.flags["C_CONTIGUOUS"] or base.dtype not in (np.float32, np.float64) or base.ndim < 3:  # noqa: PLR2004  # (n_orbs, ..., n_ap)
        raise IndexError("pack_kin_block_strided: base must be C-contiguous f32/f64 (n_orbs, ..., n_ap)")
    n_orbs, n_ap = base.shape[0], base.shape[-1]
    n_v = int(np.prod(base.shape[1:-1]))
    _check_pack(base.reshape(n_orbs, -1), r0, m, np.ascontiguousarray(econ, dtype=np.float64), out_C)
    rnnz = np.empty(int(m), dtype=np.int32)
    e = np.ascontiguousarray(econ, dtype=np.float64)
    f32 = base.dtype == np.float32
    fn = _loaded().pack_kin_block_strided_f32_c if f32 else _loaded().pack_kin_block_strided_f64_c
    fn(
        base.ctypes.data_as(ctypes.POINTER(ctypes.c_float if f32 else ctypes.c_double)),
        int(n_orbs),
        n_v,
        int(n_ap),
        int(r0),
        int(m),
        e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rnnz.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return rnnz


def gather_rows_cols_c_to_c(
    A_C: F64Mat, rows: Int[np.ndarray, " r"], cols: Int[np.ndarray, " c"], dtype: DTypeLike = np.float64
) -> Float[np.ndarray, "r c"]:
    r64 = np.ascontiguousarray(rows, dtype=np.int64)
    c64 = np.ascontiguousarray(cols, dtype=np.int64)
    _check_index(r64, A_C.shape[0], "gather_rows_cols_c_to_c rows")
    _check_index(c64, A_C.shape[1], "gather_rows_cols_c_to_c cols")
    if dtype == np.float32:
        out = np.empty((r64.size, c64.size), dtype=np.float32, order="C")
        _loaded().gather_rows_cols_c_to_c_f32_c(
            A_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(A_C.shape[1]),
            r64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(r64.size),
            c64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(c64.size),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    else:
        out = np.empty((r64.size, c64.size), dtype=np.float64, order="C")
        _loaded().gather_rows_cols_c_to_c_f64_c(
            A_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(A_C.shape[1]),
            r64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(r64.size),
            c64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(c64.size),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    return out


def gather_rows_c_f64(A_C: F64Mat, rows: Int[np.ndarray, " r"]) -> Float[np.ndarray, "r n"]:
    r64 = np.ascontiguousarray(rows, dtype=np.int64)
    _check_index(r64, A_C.shape[0], "gather_rows_c_f64 rows")
    out = np.empty((r64.size, A_C.shape[1]), dtype=np.float64, order="C")
    _loaded().gather_rows_c_f64_c(
        A_C.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(A_C.shape[1]),
        r64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(r64.size),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out
