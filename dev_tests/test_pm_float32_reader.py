"""Tests for self-describing float32 / float64 2D proper-motion histogram records."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from dynamite import _fast_orblib, _mf_nnls
from dynamite.orblib import LegacyOrbitLibrary


def _write_fortran_rec(fh, payload: bytes) -> None:
    hdr = struct.pack("<i", len(payload))
    fh.write(hdr)
    fh.write(payload)
    fh.write(hdr)


def _write_pm_file(path: Path, blocks: list[tuple[int, int, int, int, np.ndarray | None]], dtype: np.dtype) -> None:
    with path.open("wb") as fh:
        for b0, b1, e0, e1, arr in blocks:
            _write_fortran_rec(fh, struct.pack("<4i", b0, b1, e0, e1))
            if arr is not None:
                _write_fortran_rec(fh, np.asarray(arr, dtype=dtype, order="F").tobytes(order="F"))


@pytest.mark.parametrize("out_dtype", [np.float64, np.float32])
def test_pm_float32_and_float64_roundtrip(tmp_path: Path, out_dtype: type) -> None:
    """Float32 and float64 PM records decode identically (to float32 precision) via C and Python paths."""
    rng = np.random.default_rng(12345)
    norb, n_ap, nv0, nv1 = 3, 2, 7, 9
    c0, c1 = (nv0 - 1) // 2, (nv1 - 1) // 2
    ref_f64 = np.zeros((norb, nv0, nv1, n_ap), dtype=np.float64)
    blocks: list[tuple[int, int, int, int, np.ndarray | None]] = []

    for o in range(norb):
        for a in range(n_ap):
            if (o + a) % 3 == 0:
                blocks.append((10, 10, -10, -10, None))
                continue
            b0, e0 = -2, 1
            b1, e1 = -1, 2
            sub = rng.random((e0 - b0 + 1, e1 - b1 + 1)).astype(np.float64)
            ref_f64[o, b0 + c0 : e0 + c0 + 1, b1 + c1 : e1 + c1 + 1, a] = sub
            blocks.append((b0, b1, e0, e1, sub))

    f64_path = tmp_path / "pm_f64.dat"
    f32_path = tmp_path / "pm_f32.dat"
    _write_pm_file(f64_path, blocks, np.dtype("<f8"))
    _write_pm_file(f32_path, blocks, np.dtype("<f4"))
    assert f32_path.stat().st_size < f64_path.stat().st_size

    lib = object.__new__(LegacyOrbitLibrary)
    ap_global = np.arange(n_ap, dtype=np.int64)
    kin_idx = np.zeros(n_ap, dtype=np.int64)
    idx_reset = np.zeros(1, dtype=np.int64)

    out_64 = [np.zeros((norb, nv0, nv1, n_ap), dtype=out_dtype)]
    out_32 = [np.zeros((norb, nv0, nv1, n_ap), dtype=out_dtype)]
    lib._read_pm_hist_vectorised(str(f64_path), norb, ap_global, kin_idx, idx_reset, [(nv0, nv1)], out_64)
    lib._read_pm_hist_vectorised(str(f32_path), norb, ap_global, kin_idx, idx_reset, [(nv0, nv1)], out_32)

    expected_f32 = ref_f64.astype(np.float32)
    np.testing.assert_array_equal(out_64[0].astype(np.float32), expected_f32)
    np.testing.assert_array_equal(out_32[0].astype(np.float32), expected_f32)

    if _fast_orblib.available():
        buf32 = np.fromfile(f32_path, dtype=np.uint8)
        w_mem = _fast_orblib.walk_pm_records(buf32, norb * n_ap)
        w_fd = _fast_orblib.walk_pm_records_file(str(f32_path), norb * n_ap)
        assert w_mem is not None
        assert w_fd is not None
        for a, b in zip(w_mem, w_fd, strict=True):
            np.testing.assert_array_equal(a, b)


def test_mf_nnls_loads_float32_and_float64_pm_identically(tmp_path: Path) -> None:
    """``mf_load_pm_files`` decodes float32 (incl. odd-count blocks) and float64 PM files identically."""
    lib = _mf_nnls._load_lib()
    if lib is None:
        pytest.skip("libmf_nnls.so not compiled")

    rng = np.random.default_rng(20261217)
    n_tube, n_box, n_ap, nv0, nv1 = 2, 1, 2, 7, 9
    c0, c1 = (nv0 - 1) // 2, (nv1 - 1) // 2
    tube_blocks: list[tuple[int, int, int, int, np.ndarray | None]] = [
        (-1, -1, 1, 1, rng.random((3, 3))),  # odd cnt = 9 (catches nb & 7 bug)
        (10, 10, -10, -10, None),
        (-2, -1, 1, 2, rng.random((4, 4))),
        (-1, 0, 1, 2, rng.random((3, 3))),
    ]
    box_blocks: list[tuple[int, int, int, int, np.ndarray | None]] = [
        (-1, -1, 1, 1, rng.random((3, 3))),
        (-2, -1, 0, 1, rng.random((3, 3))),
    ]

    def _run_load(dtype: np.dtype, tag: str) -> np.ndarray:
        t_path = tmp_path / f"tube_{tag}.dat"
        b_path = tmp_path / f"box_{tag}.dat"
        _write_pm_file(t_path, tube_blocks, dtype)
        _write_pm_file(b_path, box_blocks, dtype)
        ap_nv0 = np.full(n_ap, nv0, dtype=np.int32)
        ap_nv1 = np.full(n_ap, nv1, dtype=np.int32)
        ap_c0 = np.full(n_ap, c0, dtype=np.int32)
        ap_c1 = np.full(n_ap, c1, dtype=np.int32)
        ap_base = np.array([0, nv0 * nv1], dtype=np.int32)
        n_rows = n_ap * nv0 * nv1
        inv_e = np.ones(n_rows, dtype=np.float64)
        b_vec = np.zeros(n_rows, dtype=np.float64)
        prj = np.full((n_tube + n_box, n_ap), -1.0, dtype=np.float32)
        handle = lib.mf_create_problem(n_tube, n_box, 1)
        assert handle
        try:
            rc = lib.mf_load_pm_files(
                handle,
                str(t_path).encode(),
                str(b_path).encode(),
                n_ap,
                ap_nv0.ctypes.data,
                ap_nv1.ctypes.data,
                ap_c0.ctypes.data,
                ap_c1.ctypes.data,
                ap_base.ctypes.data,
                n_rows,
                inv_e.ctypes.data,
                b_vec.ctypes.data,
                prj.ctypes.data,
            )
            assert rc == 0
        finally:
            lib.mf_destroy_problem(handle)
        return prj

    prj_64 = _run_load(np.dtype("<f8"), "f64")
    prj_32 = _run_load(np.dtype("<f4"), "f32")
    np.testing.assert_array_equal(prj_32, prj_64)
