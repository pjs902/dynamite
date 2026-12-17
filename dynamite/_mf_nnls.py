"""Optional C++20/OpenMP/MKL Matrix-Free Compact-A exact-KKT NNLS solver.

Solves the exact DYNAMITE NNLS problem

    min_{w >= 0, sum(w) = M}  0.5 * ||A w - b||_2^2 + 0.5 * sum_j d_j w_j^2

directly from compact in-memory sparse PM histograms (~7 GB float32) and
compressed sparse column (CSC) mass/1D-kinematic blocks (~1 GB) WITHOUT ever
forming or factoring the ``p x p`` (45,000 x 45,000) Gram matrix.

Default mode (``precision="mixed"``) runs working-set discovery via AVX-512
float32 ``ssyrk``/``sgemm`` on per-aperture normalized PM rows (~580 GF/s on
16 Zen 4 cores) while keeping CSC blocks and every outer residual/gradient
evaluation in 100% exact float64, then certifies to exact float64 KKT
optimality (``gap <= tol``) via Wilkinson/Higham matrix-free Schur-complement
Cholesky iterative refinement (with automatic exact float64 Gram fallback if
needed). Falls back cleanly when ``libmf_nnls.so`` is absent.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import ctypes
import os
import struct
import tempfile
import time
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import numpy as np

from dynamite import kinematics as dyn_kin
from dynamite import orblib_chunks
from dynamite._array_types import Float

F64Vec = Float[np.ndarray, " p"]

_METHOD_F64 = 4
_METHOD_MIXED = 7
_LOSVD_HDR_MIN_BYTES = 16
_RC_LOSVD_OOB = -7
_LIB: ctypes.CDLL | None = None
_SO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libmf_nnls.so")


def _load_lib() -> ctypes.CDLL | None:
    if not os.path.isfile(_SO_PATH):
        return None
    try:
        lib = ctypes.CDLL(_SO_PATH)
        lib.mf_create_problem.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
        lib.mf_create_problem.restype = ctypes.c_void_p
        lib.mf_destroy_problem.argtypes = [ctypes.c_void_p]
        lib.mf_load_pm_files.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.mf_load_pm_files.restype = ctypes.c_int
        lib.mf_set_pm_rebin.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.mf_set_pm_rebin.restype = ctypes.c_int
        lib.mf_read_losvd_file_f32.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.mf_read_losvd_file_f32.restype = ctypes.c_int
        lib.mf_append_dense_block_f64.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.mf_append_dense_orbs_x_rows_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.mf_finalize_precompute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.mf_solve_nnls.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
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
        lib.mf_solve_nnls.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    return lib


_LIB = _load_lib()


def available() -> bool:
    """Return True if the compiled ``libmf_nnls.so`` engine is loaded."""
    return _LIB is not None


@dataclass(frozen=True)
class MfSolverConfig:
    """Configuration for the Matrix-Free Compact-A exact-KKT solver."""

    tol: float = 1.0e-10
    precision: str = "mixed"  # "mixed" (f32 discovery + exact f64 IR/cert) or "float64"
    max_rounds: int = 40
    max_add: int = -1  # -1 = adaptive batch size (1500 -> 3500)


@dataclass(frozen=True)
class MfSolverResult:
    """Certified exact-KKT solution, chi2 components, and timing diagnostics."""

    weights: F64Vec
    certified: bool
    gap: float
    chi2_tot: float
    chi2_mass: float
    chi2_kin: float
    load_s: float
    solve_s: float
    gram_sub_s: float
    chol_sub_s: float
    spmv_s: float
    rounds: int
    max_support: int
    nnz: int


@dataclass(frozen=True)
class _OrblibLayout:
    """Orbit counts and mirror flag derived from an orbit library."""

    n_orbs: int
    n_tube: int
    n_box: int
    n_unique: int
    mirror: bool


@contextlib.contextmanager
def _resolve_dat_files(
    orblib: Any,
    basenames: tuple[str, ...],
) -> Generator[dict[str, str], None, None]:
    """Yield a mapping ``basename -> plain .dat path``, decompressing ``.bz2`` in parallel if needed."""
    datfil = os.path.join(orblib.mod_dir, "datfil")
    resolved: dict[str, str] = {}
    to_decompress: list[tuple[str, str, str]] = []
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    for name in basenames:
        plain = os.path.join(datfil, name)
        bz2_path = plain + ".bz2"
        if os.path.isfile(plain):
            resolved[name] = plain
        elif os.path.isfile(bz2_path):
            if tmp_ctx is None:
                tmp_ctx = tempfile.TemporaryDirectory(prefix="dyn_mf_bz2_")
            dst = os.path.join(tmp_ctx.name, name)
            resolved[name] = dst
            to_decompress.append((name, bz2_path, dst))
    try:
        if to_decompress:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    pool.submit(orblib._decompress, src, dst)  # noqa: SLF001
                    for _, src, dst in to_decompress
                ]
                for fut in futs:
                    fut.result()
        yield resolved
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _orblib_layout(orblib: Any) -> _OrblibLayout:
    mirror = not orblib.system.is_bar_disk_system()
    n_orbs = int(orblib.n_orbs)
    st = orblib.settings
    n_tube = int(st["nE"]) * int(st["nI2"]) * int(st["nI3"])
    n_box = n_orbs - (2 * n_tube if mirror else n_tube)
    return _OrblibLayout(
        n_orbs=n_orbs,
        n_tube=n_tube,
        n_box=n_box,
        n_unique=n_tube + n_box,
        mirror=mirror,
    )


def _validate_losvd_header(
    mm: np.memmap,
    hdr_bytes: int,
    fname: str,
    n_ap_expected: int,
    first_set_info: tuple[str, int] | None,
) -> None:
    if hdr_bytes < _LOSVD_HDR_MIN_BYTES:
        return
    hdr_n_ap, hdr_nvhist = struct.unpack("<2i", bytes(mm[4:12]))
    if hdr_n_ap != n_ap_expected:
        raise ValueError(f"{fname}: LOSVD aperture count mismatch (file has {hdr_n_ap}, config has {n_ap_expected}).")
    if first_set_info is not None and 2 * hdr_nvhist + 1 != first_set_info[1]:
        k0_name, cfg_nv = first_set_info
        raise ValueError(
            f"{fname}: first 1D set {k0_name!r} hist_bins mismatch "
            f"(file has {2 * hdr_nvhist + 1} [nvhist={hdr_nvhist}], config has {cfg_nv}). "
            "Pin hist_bins/hist_width on the kinematic set to match the orbit library."
        )


def _read_losvd_file_fast(
    lib: ctypes.CDLL,
    fname: str,
    n_o: int,
    sets_1d: list[int],
    stars: Any,
) -> list[np.ndarray]:
    ap_set: list[int] = []
    ap_loc: list[int] = []
    set_nv = np.array([int(stars.kinematic_data[si].hist_bins) for si in sets_1d], dtype=np.int32)
    set_na = np.array([int(stars.kinematic_data[si].n_spatial_bins) for si in sets_1d], dtype=np.int32)
    for local_s, si in enumerate(sets_1d):
        na = int(stars.kinematic_data[si].n_spatial_bins)
        ap_set.extend([local_s] * na)
        ap_loc.extend(range(na))
    ap_set_arr = np.asarray(ap_set, dtype=np.int32)
    ap_loc_arr = np.asarray(ap_loc, dtype=np.int32)
    mm = np.memmap(fname, dtype=np.uint8, mode="r")
    try:
        hdr_bytes = int(orblib_chunks.header_length(mm, orblib_chunks.HEADER_RECORDS["losvd_hist"]))
        first_info = (str(stars.kinematic_data[sets_1d[0]].name), int(set_nv[0])) if sets_1d else None
        _validate_losvd_header(mm, hdr_bytes, fname, int(ap_set_arr.size), first_info)
    finally:
        del mm
    bufs = [np.zeros((n_o, int(set_nv[s]), int(set_na[s])), dtype=np.float32) for s in range(len(sets_1d))]
    ptrs = (ctypes.c_void_p * len(sets_1d))(*[b.ctypes.data for b in bufs])
    rc = int(
        lib.mf_read_losvd_file_f32(
            fname.encode(),
            hdr_bytes,
            n_o,
            int(ap_set_arr.size),
            ap_set_arr.ctypes.data,
            ap_loc_arr.ctypes.data,
            set_nv.ctypes.data,
            set_na.ctypes.data,
            len(sets_1d),
            ctypes.byref(ptrs),
        )
    )
    if rc == _RC_LOSVD_OOB:
        raise ValueError(
            f"mf_read_losvd_file_f32: velocity bin index out of bounds in {fname} "
            f"(config 1D hist_bins={set_nv.tolist()} does not match the orbit library)."
        )
    if rc != 0:
        raise RuntimeError(f"mf_read_losvd_file_f32 failed on {fname} (rc={rc})")
    return bufs


def _populate_1d_and_density(
    lib: ctypes.CDLL,
    nnls: Any,
    orblib: Any,
    stars: Any,
    sets_1d: list[int],
    paths: dict[str, str],
) -> _OrblibLayout:
    from dynamite import weight_solvers as ws  # noqa: PLC0415

    tiny_1d = min(
        sets_1d,
        key=lambda si: stars.kinematic_data[si].n_spatial_bins * int(stars.kinematic_data[si].hist_bins),
    )
    orblib.read_vel_histograms(kin_sets=[tiny_1d], skip_density=False, dtype=nnls.nnls_dtype)
    ws._downcast_orblib(orblib, nnls.nnls_dtype)  # noqa: SLF001
    lay = _orblib_layout(orblib)
    if not sets_1d or "orblib_losvd_hist.dat" not in paths:
        return lay

    tube_1d = _read_losvd_file_fast(lib, paths["orblib_losvd_hist.dat"], lay.n_tube, sets_1d, stars)
    box_1d = _read_losvd_file_fast(lib, paths["orblibbox_losvd_hist.dat"], lay.n_box, sets_1d, stars)
    for local_s, si in enumerate(sets_1d):
        kins = stars.kinematic_data[si]
        nv, na = int(kins.hist_bins), int(kins.n_spatial_bins)
        vedg = np.arange(nv + 1, dtype=np.float64) * (float(kins.hist_width) / nv)
        vedg -= 0.5 * (vedg[1:] + vedg[:-1])[(nv - 1) // 2]
        comb = np.empty((lay.n_orbs, nv, na), dtype=np.float32)
        if lay.mirror:
            comb[0 : 2 * lay.n_tube : 2] = tube_1d[local_s]
            comb[1 : 2 * lay.n_tube : 2] = tube_1d[local_s][:, ::-1, :]
            comb[2 * lay.n_tube :] = box_1d[local_s]
        else:
            comb[: lay.n_tube] = tube_1d[local_s]
            comb[lay.n_tube :] = box_1d[local_s]
        h1d = dyn_kin.Histogram(xedg=vedg, y=comb)
        h1d.scale_x_values(orblib.velocity_scaling_factor)
        orblib.vel_histograms[si] = h1d
        orblib.projected_masses[si] = np.sum(comb, axis=1)
    return lay


@dataclass
class _Pm2dMeta:
    ap_nv0: list[int]
    ap_nv1: list[int]
    ap_src_nv0: list[int]
    ap_src_nv1: list[int]
    ap_c0: list[int]
    ap_c1: list[int]
    ap_base: list[int]
    ap_rebin_id: list[int]
    rebin_specs: list[tuple[np.ndarray, np.ndarray]]
    inv_e_chunks: list[np.ndarray]
    b_chunks: list[np.ndarray]
    prj_econ_chunks: list[np.ndarray]
    prj_b_chunks: list[np.ndarray]
    row_cursor: int = 0


def _pm_set_rebin_spec(
    kins: Any,
    src_nv0: int,
    src_nv1: int,
    vel_scale: float,
) -> tuple[int, int, tuple[np.ndarray, np.ndarray] | None]:
    """Return ``(dst_nv0, dst_nv1, (rx_cm, ry_cm) | None)`` for a 2D PM set."""
    h2d = kins.as_histogram2d()
    dst_nv0, dst_nv1 = int(h2d.y.shape[1]), int(h2d.y.shape[2])
    width = np.asarray(kins.hist_width, dtype=np.float64)
    src_xedg0 = np.linspace(-width[0] / 2.0, width[0] / 2.0, num=src_nv0 + 1, endpoint=True) * vel_scale
    src_xedg1 = np.linspace(-width[1] / 2.0, width[1] / 2.0, num=src_nv1 + 1, endpoint=True) * vel_scale
    src_x0 = 0.5 * (src_xedg0[:-1] + src_xedg0[1:])
    src_x1 = 0.5 * (src_xedg1[:-1] + src_xedg1[1:])
    if src_nv0 == dst_nv0 and src_nv1 == dst_nv1 and np.allclose(h2d.x[0], src_x0) and np.allclose(h2d.x[1], src_x1):
        return dst_nv0, dst_nv1, None
    rx = np.asfortranarray(dyn_kin.cdf_regrid_matrix(src_xedg0, h2d.xedg[0]), dtype=np.float64)
    ry = np.asfortranarray(dyn_kin.cdf_regrid_matrix(src_xedg1, h2d.xedg[1]), dtype=np.float64)
    return dst_nv0, dst_nv1, (rx, ry)


def _collect_2d_pm_meta(
    nnls: Any,
    orblib: Any,
    stars: Any,
    obs_values: list[Any],
    excluded: set[str],
) -> _Pm2dMeta:
    meta = _Pm2dMeta([], [], [], [], [], [], [], [], [], [], [], [], [])
    vel_scale = float(getattr(orblib, "velocity_scaling_factor", 1.0))
    idx_ap = 0
    for si, kins in enumerate(stars.kinematic_data):
        n_ap = int(kins.n_spatial_bins)
        hb = getattr(kins, "hist_bins", None)
        if hb is not None and not isinstance(hb, (int, np.integer)):
            src_nv0, src_nv1 = int(hb[0]), int(hb[1])
            c0, c1 = (src_nv0 - 1) // 2, (src_nv1 - 1) // 2
            dst_nv0, dst_nv1, rebin_pair = _pm_set_rebin_spec(kins, src_nv0, src_nv1, vel_scale)
            is_excl = bool(excluded and kins.name in excluded)
            rebin_id = -1
            if rebin_pair is not None and not is_excl:
                rebin_id = len(meta.rebin_specs)
                meta.rebin_specs.append(rebin_pair)
            prj_i = nnls.projected_masses[idx_ap : idx_ap + n_ap]
            obs_i, err_i = obs_values[si]
            obs_sc = np.ravel((obs_i.T * prj_i).T).astype(np.float64)
            err_sc = np.ravel((err_i.T * prj_i).T).astype(np.float64)
            if not is_excl:
                meta.inv_e_chunks.append(np.where(err_sc != 0.0, 1.0 / err_sc, 0.0))
                b_i = np.zeros_like(obs_sc)
                np.divide(obs_sc, err_sc, out=b_i, where=err_sc != 0.0)
                meta.b_chunks.append(b_i)
            for _ in range(n_ap):
                meta.ap_nv0.append(dst_nv0)
                meta.ap_nv1.append(dst_nv1)
                meta.ap_src_nv0.append(src_nv0)
                meta.ap_src_nv1.append(src_nv1)
                meta.ap_c0.append(c0)
                meta.ap_c1.append(c1)
                meta.ap_rebin_id.append(rebin_id)
                meta.ap_base.append(-1 if is_excl else meta.row_cursor)
                if not is_excl:
                    meta.row_cursor += dst_nv0 * dst_nv1
            econ_i = np.zeros(n_ap, dtype=np.float64) if is_excl else np.abs(prj_i * nnls.projected_mass_error)
            b_prj_i = np.zeros(n_ap, dtype=np.float64)
            np.divide(prj_i, econ_i, out=b_prj_i, where=econ_i != 0.0)
            meta.prj_econ_chunks.append(econ_i.astype(np.float64))
            meta.prj_b_chunks.append(b_prj_i)
        idx_ap += n_ap
    return meta


def _apply_pm_rebin_specs(lib: ctypes.CDLL, handle: Any, meta: _Pm2dMeta) -> None:
    if not meta.rebin_specs:
        return
    n_specs = len(meta.rebin_specs)
    ap_src_nv0_a = np.ascontiguousarray(meta.ap_src_nv0, dtype=np.int32)
    ap_src_nv1_a = np.ascontiguousarray(meta.ap_src_nv1, dtype=np.int32)
    ap_rebin_id_a = np.ascontiguousarray(meta.ap_rebin_id, dtype=np.int32)
    spec_d0 = np.ascontiguousarray([rx.shape[0] for rx, _ in meta.rebin_specs], dtype=np.int32)
    spec_s0 = np.ascontiguousarray([rx.shape[1] for rx, _ in meta.rebin_specs], dtype=np.int32)
    spec_d1 = np.ascontiguousarray([ry.shape[0] for _, ry in meta.rebin_specs], dtype=np.int32)
    spec_s1 = np.ascontiguousarray([ry.shape[1] for _, ry in meta.rebin_specs], dtype=np.int32)
    rx_ptrs = (ctypes.c_void_p * n_specs)(*[rx.ctypes.data for rx, _ in meta.rebin_specs])
    ry_ptrs = (ctypes.c_void_p * n_specs)(*[ry.ctypes.data for _, ry in meta.rebin_specs])
    rc = int(
        lib.mf_set_pm_rebin(
            handle,
            len(meta.ap_nv0),
            ap_src_nv0_a.ctypes.data,
            ap_src_nv1_a.ctypes.data,
            ap_rebin_id_a.ctypes.data,
            n_specs,
            spec_d0.ctypes.data,
            spec_s0.ctypes.data,
            spec_d1.ctypes.data,
            spec_s1.ctypes.data,
            ctypes.byref(rx_ptrs),
            ctypes.byref(ry_ptrs),
        )
    )
    if rc != 0:
        raise RuntimeError(f"mf_set_pm_rebin failed (rc={rc})")


def _load_2d_pm_block(
    lib: ctypes.CDLL,
    handle: Any,
    nnls: Any,
    stars: Any,
    obs_values: list[Any],
    ctx: tuple[_OrblibLayout, dict[str, str], set[str], Any],
) -> None:
    lay, paths, excluded, orblib = ctx
    meta = _collect_2d_pm_meta(nnls, orblib, stars, obs_values, excluded)
    if not meta.ap_nv0:
        return
    inv_e_pm = (
        np.ascontiguousarray(np.concatenate(meta.inv_e_chunks), dtype=np.float64)
        if meta.inv_e_chunks
        else np.zeros(1, dtype=np.float64)
    )
    b_pm = (
        np.ascontiguousarray(np.concatenate(meta.b_chunks), dtype=np.float64)
        if meta.b_chunks
        else np.zeros(1, dtype=np.float64)
    )
    ap_nv0_a = np.ascontiguousarray(meta.ap_nv0, dtype=np.int32)
    ap_nv1_a = np.ascontiguousarray(meta.ap_nv1, dtype=np.int32)
    ap_c0_a = np.ascontiguousarray(meta.ap_c0, dtype=np.int32)
    ap_c1_a = np.ascontiguousarray(meta.ap_c1, dtype=np.int32)
    ap_base_a = np.ascontiguousarray(meta.ap_base, dtype=np.int32)
    prj_pm_out = np.zeros((lay.n_unique, len(meta.ap_nv0)), dtype=np.float32)
    rc = int(
        lib.mf_load_pm_files(
            handle,
            paths["orblib_pm_hist.dat"].encode(),
            paths["orblibbox_pm_hist.dat"].encode(),
            len(meta.ap_nv0),
            ap_nv0_a.ctypes.data,
            ap_nv1_a.ctypes.data,
            ap_c0_a.ctypes.data,
            ap_c1_a.ctypes.data,
            ap_base_a.ctypes.data,
            meta.row_cursor,
            inv_e_pm.ctypes.data,
            b_pm.ctypes.data,
            prj_pm_out.ctypes.data,
        )
    )
    if rc != 0:
        raise RuntimeError(f"mf_load_pm_files failed (rc={rc})")
    _apply_pm_rebin_specs(lib, handle, meta)

    pm_econ = np.concatenate(meta.prj_econ_chunks)
    pm_inv_e = np.ascontiguousarray(np.where(pm_econ != 0.0, 1.0 / pm_econ, 0.0), dtype=np.float64)
    pm_b = np.ascontiguousarray(np.concatenate(meta.prj_b_chunks), dtype=np.float64)
    lib.mf_append_dense_orbs_x_rows_f32(
        handle,
        1,
        1,
        0,
        prj_pm_out.ctypes.data,
        lay.n_unique,
        prj_pm_out.shape[1],
        pm_inv_e.ctypes.data,
        pm_b.ctypes.data,
    )


def _append_intrinsic_and_1d_blocks(
    lib: ctypes.CDLL,
    handle: Any,
    nnls: Any,
    orblib: Any,
    obs_values: list[Any],
    ctx: tuple[_OrblibLayout, set[int], set[str]],
) -> None:
    lay, sets_1d, excluded = ctx
    con_intr, econ_intr = nnls._build_intrinsic_mass_obs_and_err()  # noqa: SLF001
    orb_int = nnls._build_intrinsic_mass_orb_block(orblib)  # noqa: SLF001
    nnls._econ_divide_block(orb_int, econ_intr, row_offset=1)  # noqa: SLF001
    b_intr = np.zeros(con_intr.size, dtype=np.float64)
    np.divide(con_intr, econ_intr, out=b_intr, where=econ_intr != 0.0)
    orb_int_u = np.ascontiguousarray(
        np.hstack([orb_int[:, 0 : 2 * lay.n_tube : 2], orb_int[:, 2 * lay.n_tube :]]) if lay.mirror else orb_int,
        dtype=np.float64,
    )
    b_intr_c = np.ascontiguousarray(b_intr, dtype=np.float64)
    lib.mf_append_dense_block_f64(
        handle,
        1,
        1,
        orb_int_u.ctypes.data,
        orb_int_u.shape[0],
        lay.n_unique,
        b_intr_c.ctypes.data,
    )
    del orb_int, orb_int_u

    stars = nnls.system.get_unique_triaxial_visible_component()
    idx_ap = 0
    for si, kins in enumerate(stars.kinematic_data):
        n_ap = int(kins.n_spatial_bins)
        prj_i = nnls.projected_masses[idx_ap : idx_ap + n_ap]
        if si in sets_1d and not (excluded and kins.name in excluded):
            _append_one_1d_set(lib, handle, nnls, orblib, (si, kins, obs_values[si], prj_i, lay))
        idx_ap += n_ap


def _append_one_1d_set(
    lib: ctypes.CDLL,
    handle: Any,
    nnls: Any,
    orblib: Any,
    item: tuple[int, Any, Any, np.ndarray, _OrblibLayout],
) -> None:
    si, kins, obs_si, prj_i, lay = item
    n_ap = int(kins.n_spatial_bins)
    econ_i = np.abs(prj_i * nnls.projected_mass_error).astype(np.float64)
    inv_e_i = np.ascontiguousarray(np.where(econ_i != 0.0, 1.0 / econ_i, 0.0), dtype=np.float64)
    b_prj_i = np.ascontiguousarray(
        np.divide(prj_i, econ_i, out=np.zeros(n_ap, dtype=np.float64), where=econ_i != 0.0),
        dtype=np.float64,
    )
    prj_f32 = np.ascontiguousarray(orblib.projected_masses[si], dtype=np.float32)
    lib.mf_append_dense_orbs_x_rows_f32(
        handle,
        1,
        1,
        1 if lay.mirror else 0,
        prj_f32.ctypes.data,
        lay.n_orbs,
        n_ap,
        inv_e_i.ctypes.data,
        b_prj_i.ctypes.data,
    )

    obs_k, err_k, orb_k = nnls._prepare_kinematic_block(  # noqa: SLF001
        kins, orblib.vel_histograms[si], obs_si, prj_i
    )
    b_k = np.ascontiguousarray(
        np.divide(obs_k, err_k, out=np.zeros(obs_k.size, dtype=np.float64), where=err_k != 0.0),
        dtype=np.float64,
    )
    if orb_k.dtype == np.float32:
        inv_e_k = np.ascontiguousarray(np.where(err_k != 0.0, 1.0 / err_k, 0.0), dtype=np.float64)
        orb_2d = np.ascontiguousarray(orb_k.reshape(lay.n_orbs, -1), dtype=np.float32)
        lib.mf_append_dense_orbs_x_rows_f32(
            handle,
            0,
            0,
            0,
            orb_2d.ctypes.data,
            lay.n_orbs,
            orb_2d.shape[1],
            inv_e_k.ctypes.data,
            b_k.ctypes.data,
        )
    else:
        kin_blk = np.ascontiguousarray(orb_k.reshape(lay.n_orbs, -1).T, dtype=np.float64)
        nnls._econ_divide_block(kin_blk, err_k, row_offset=1)  # noqa: SLF001
        lib.mf_append_dense_block_f64(
            handle,
            0,
            0,
            kin_blk.ctypes.data,
            kin_blk.shape[0],
            lay.n_orbs,
            b_k.ctypes.data,
        )
    orblib.vel_histograms[si] = None


def _build_raw_regularisation(
    nnls: Any,
    orblib: Any,
    diag_A: F64Vec,
) -> F64Vec:
    col_norm = np.sqrt(np.maximum(diag_A, 0.0))
    col_norm_safe = np.where(col_norm > 0.0, col_norm, 1.0)
    if getattr(nnls, "ridge_kl", None) is not None:
        shift_x = nnls._ridge_kl_diag(orblib, col_norm_safe)  # noqa: SLF001
        nnls._ridge_shift = shift_x  # noqa: SLF001
        return np.ascontiguousarray(shift_x * col_norm_safe**2, dtype=np.float64)
    lam = float(getattr(nnls, "ridge_lambda", 0.0) or 0.0)
    if lam > 0.0:
        mean_diag = float(np.mean(diag_A > 0.0))
        shift_x = lam * mean_diag
        nnls._ridge_shift = shift_x  # noqa: SLF001
        return np.ascontiguousarray(shift_x * diag_A, dtype=np.float64)
    nnls._ridge_shift = 0.0  # noqa: SLF001
    return np.zeros(diag_A.shape[0], dtype=np.float64)


def solve_matrix_free(
    nnls: Any,
    orblib: Any,
    config: MfSolverConfig | None = None,
) -> MfSolverResult:
    """Load an orbit library into Compact-A and solve via exact-KKT ``MF-WSEQP``."""
    if _LIB is None:
        raise RuntimeError("libmf_nnls.so is not built; run scripts/build_nnls_engines.sh first.")
    cfg = config or MfSolverConfig()
    if cfg.precision not in {"mixed", "float64"}:
        raise ValueError(f"mf_wseqp_precision must be 'mixed' or 'float64', got {cfg.precision!r}")

    t_load0 = time.perf_counter()
    stars = nnls.system.get_unique_triaxial_visible_component()
    obs_values = [k.get_observed_values_and_uncertainties(nnls.settings) for k in stars.kinematic_data]
    excluded: set[str] = {str(x) for x in ((getattr(nnls, "settings", None) or {}).get("fit_exclude_sets") or ())}
    sets_1d = [
        si for si, k in enumerate(stars.kinematic_data) if isinstance(getattr(k, "hist_bins", None), (int, np.integer))
    ]
    needed = (
        "orblib_pm_hist.dat",
        "orblibbox_pm_hist.dat",
        "orblib_losvd_hist.dat",
        "orblibbox_losvd_hist.dat",
    )

    handle: Any = None
    try:
        with _resolve_dat_files(orblib, needed) as paths:
            lay = _populate_1d_and_density(_LIB, nnls, orblib, stars, sets_1d, paths)
            handle = _LIB.mf_create_problem(lay.n_tube, lay.n_box, 1 if lay.mirror else 0)
            _load_2d_pm_block(_LIB, handle, nnls, stars, obs_values, (lay, paths, excluded, orblib))
            _append_intrinsic_and_1d_blocks(_LIB, handle, nnls, orblib, obs_values, (lay, set(sets_1d), excluded))

        diag_A = np.zeros(lay.n_orbs, dtype=np.float64)
        v_A = np.zeros(lay.n_orbs, dtype=np.float64)
        bstats = np.zeros(4, dtype=np.float64)
        _LIB.mf_finalize_precompute(handle, diag_A.ctypes.data, v_A.ctypes.data, bstats.ctypes.data)
        load_s = time.perf_counter() - t_load0

        d_raw = _build_raw_regularisation(nnls, orblib, diag_A)
        s_vec = np.ascontiguousarray(1.0 / np.sqrt(np.maximum(diag_A + d_raw, 1.0e-30)), dtype=np.float64)
        w_out = np.zeros(lay.n_orbs, dtype=np.float64)
        stats = np.zeros(16, dtype=np.float64)
        method_id = _METHOD_MIXED if cfg.precision == "mixed" else _METHOD_F64
        rc = int(
            _LIB.mf_solve_nnls(
                handle,
                d_raw.ctypes.data,
                float(nnls.total_mass),
                float(cfg.tol),
                method_id,
                s_vec.ctypes.data,
                0,
                0,
                0,
                int(cfg.max_rounds),
                int(cfg.max_add),
                w_out.ctypes.data,
                stats.ctypes.data,
            )
        )
    finally:
        if handle is not None:
            _LIB.mf_destroy_problem(handle)

    r0 = (float(np.sum(w_out)) - float(nnls.total_mass)) / float(nnls.total_mass_error)
    return MfSolverResult(
        weights=w_out,
        certified=(rc == 0),
        gap=float(stats[10]),
        chi2_tot=float(stats[12]) + r0 * r0,
        chi2_mass=float(stats[13]),
        chi2_kin=float(stats[14]),
        load_s=load_s,
        solve_s=float(stats[1]),
        gram_sub_s=float(stats[4]),
        chol_sub_s=float(stats[5]),
        spmv_s=float(stats[6]),
        rounds=int(stats[9]),
        max_support=int(stats[11]),
        nnz=int(stats[15]),
    )
