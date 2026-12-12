"""Optional C/OpenMP accelerator for hot orbit-library I/O and Gram scatter.

Falls back cleanly to pure Python/NumPy when ``libfast_orblib.so`` is absent.
"""
import ctypes
import os
import numpy as np

_LIB = None
_SO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfast_orblib.so")
if os.path.isfile(_SO_PATH):
    try:
        _lib = ctypes.CDLL(_SO_PATH)
        _u8p = ctypes.POINTER(ctypes.c_uint8)
        _i64p = ctypes.POINTER(ctypes.c_int64)
        _f64p = ctypes.POINTER(ctypes.c_double)
        _f32p = ctypes.POINTER(ctypes.c_float)

        _lib.walk_pm_records_c.argtypes = [
            _u8p, ctypes.c_int64, ctypes.c_int64,
            _i64p, _i64p, _i64p, _i64p, _i64p,
        ]
        _lib.walk_pm_records_c.restype = ctypes.c_int

        _lib.walk_losvd_records_c.argtypes = [
            _u8p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            _i64p, _i64p, _i64p,
        ]
        _lib.walk_losvd_records_c.restype = ctypes.c_int

        _lib.count_records_c.argtypes = [_u8p, ctypes.c_int64, ctypes.c_int64]
        _lib.count_records_c.restype = ctypes.c_int64

        _lib.scatter_add_upper_f64.argtypes = [
            _f64p, ctypes.c_int64, _f64p, ctypes.c_int64, _i64p,
        ]
        _lib.scatter_add_upper_f64.restype = None

        _lib.scatter_add_upper_f32_to_f64.argtypes = [
            _f64p, ctypes.c_int64, _f32p, ctypes.c_int64, _i64p,
        ]
        _lib.scatter_add_upper_f32_to_f64.restype = None

        _lib.read_qgrid_density_c.argtypes = [
            _u8p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            _i64p, _f64p,
        ]
        _lib.read_qgrid_density_c.restype = ctypes.c_int

        _i32p = ctypes.POINTER(ctypes.c_int32)
        _lib.count_row_nnz_f64_colmajor.argtypes = [_f64p, ctypes.c_int64, ctypes.c_int64, _i32p]
        _lib.count_row_nnz_f64_colmajor.restype = None

        _lib.count_row_nnz_f64_rowmajor.argtypes = [_f64p, ctypes.c_int64, ctypes.c_int64, _i32p]
        _lib.count_row_nnz_f64_rowmajor.restype = None

        _lib.dense_rowmajor_sparse_ata_upper_f64.argtypes = [_f64p, ctypes.c_int64, ctypes.c_int64, _f64p]
        _lib.dense_rowmajor_sparse_ata_upper_f64.restype = None

        _lib.scatter_pm_hist_c.argtypes = [
            _u8p, ctypes.c_int64, ctypes.c_int64,
            _i64p, _i64p, ctypes.c_int64,
            _i64p, _i64p, _i64p, _i64p, _i64p,
            ctypes.c_int64, ctypes.c_int64,
            _f64p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ]
        _lib.scatter_pm_hist_c.restype = None
        _lib.scatter_pm_hist_f32_c.argtypes = [
            _u8p, ctypes.c_int64, ctypes.c_int64,
            _i64p, _i64p, ctypes.c_int64,
            _i64p, _i64p, _i64p, _i64p, _i64p,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ]
        _lib.scatter_pm_hist_f32_c.restype = None

        _lib.set_omp_threads_c.argtypes = [ctypes.c_int]
        _lib.set_omp_threads_c.restype = None

        _LIB = _lib
    except OSError:
        _LIB = None


def available():
    return _LIB is not None


def walk_pm_records(buf, n_pairs):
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


def walk_losvd_records(buf, header_bytes, n_pairs):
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


def count_records(buf, start, end):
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


def scatter_add_upper(G, sub, idx):
    """Add upper triangle of column-major `sub` (m, m) into column-major `G` (n, n)
    at strictly increasing int64 indices `idx` (m,)."""
    assert G.flags["F_CONTIGUOUS"] and G.dtype == np.float64
    assert sub.flags["F_CONTIGUOUS"]
    n = G.shape[0]
    m = sub.shape[0]
    idx64 = np.ascontiguousarray(idx, dtype=np.int64)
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
        elif sub.dtype == np.float32:
            _LIB.scatter_add_upper_f32_to_f64(
                G.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(n),
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(m),
                idx64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            )
            return
    G[np.ix_(idx64, idx64)] += sub


def read_qgrid_density(fname, header_bytes, norb, n_dith3, grid_shape, size_ql):
    """OpenMP-parallel extraction of (orbtypes, density_3D) from uncompressed qgrid.dat.
    Returns (orbtypes, density_3D) or None if C lib unavailable or framing differs."""
    if _LIB is None:
        return None
    buf = np.memmap(fname, dtype=np.uint8, mode="r")
    n_cells = int(np.prod(grid_shape))
    orbtypes = np.empty((norb, n_dith3), dtype=np.int64)
    density = np.empty((norb,) + tuple(grid_shape), dtype=np.float64)
    rc = _LIB.read_qgrid_density_c(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(buf.nbytes),
        int(header_bytes),
        int(norb),
        int(n_dith3),
        int(n_cells),
        int(size_ql),
        orbtypes.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        density.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    del buf
    if rc != 0:
        return None
    return orbtypes, density


def count_row_nnz(A):
    """Return int32 array (m,) of exact nonzero counts per row of float64 A (m, n)."""
    if _LIB is None or A.dtype != np.float64:
        return None
    m, n = A.shape
    out = np.empty(m, dtype=np.int32)
    if A.flags["F_CONTIGUOUS"]:
        _LIB.count_row_nnz_f64_colmajor(
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(m), int(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out
    if A.flags["C_CONTIGUOUS"]:
        _LIB.count_row_nnz_f64_rowmajor(
            A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(m), int(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out
    return None


def sparse_ata_upper_f64(A_sp, G):
    """Accumulate upper triangle of A_sp^T @ A_sp into column-major float64 G."""
    assert _LIB is not None
    assert G.flags["F_CONTIGUOUS"] and G.dtype == np.float64
    A_c = np.ascontiguousarray(A_sp, dtype=np.float64)
    _LIB.dense_rowmajor_sparse_ata_upper_f64(
        A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(A_c.shape[0]),
        int(A_c.shape[1]),
        G.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )


def scatter_pm_hist(buf, norb, n_ap_file, kept_slots, kept_local_ap,
                    start, ivmin0, ivmin1, n0, nv, centre0, centre1, out):
    if _LIB is None or not out.flags["C_CONTIGUOUS"] or out.dtype not in (np.float64, np.float32):
        return False
    ks = np.ascontiguousarray(kept_slots, dtype=np.int64)
    ka = np.ascontiguousarray(kept_local_ap, dtype=np.int64)
    nv0, nv1, na = out.shape[1], out.shape[2], out.shape[3]
    if out.dtype == np.float64:
        fn, ctype = _LIB.scatter_pm_hist_c, ctypes.c_double
    else:
        fn, ctype = _LIB.scatter_pm_hist_f32_c, ctypes.c_float
    fn(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(norb), int(n_ap_file),
        ks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ka.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(ks.size),
        start.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ivmin1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        nv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(centre0), int(centre1),
        out.ctypes.data_as(ctypes.POINTER(ctype)),
        int(nv0), int(nv1), int(na),
    )
    return True


def set_omp_threads(n):
    if _LIB is not None and int(n) > 0:
        _LIB.set_omp_threads_c(int(n))
