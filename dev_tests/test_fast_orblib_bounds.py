"""The C kernels do no bounds checks; their Python wrappers must refuse bad indices first."""

import numpy as np
import pytest

from dynamite import _fast_orblib

pytestmark = pytest.mark.skipif(not _fast_orblib.available(), reason="needs libfast_orblib.so")


def test_index_wrappers_refuse_out_of_range():
    A = np.ascontiguousarray(np.ones((5, 4)))
    G = np.zeros((4, 4), order="F")
    with pytest.raises(IndexError):
        _fast_orblib.gather_rows_c_f64(A, np.array([0, 5]))
    with pytest.raises(IndexError):
        _fast_orblib.gather_rows_cols_c_to_c(A, np.array([0]), np.array([-1]))
    with pytest.raises(IndexError):
        _fast_orblib.active_cols_rows_f64(A, np.array([7]))
    with pytest.raises(IndexError):
        _fast_orblib.sparse_ata_upper_rows_f64(A, np.array([5]), G)
    with pytest.raises(IndexError):
        _fast_orblib.scatter_add_upper(G, np.asfortranarray(np.ones((2, 2))), np.array([1, 4]))
    with pytest.raises(IndexError):
        _fast_orblib.pack_kin_block_and_nnz_f64(
            np.ascontiguousarray(np.ones((4, 6))), 3, 4, np.ones(4), np.empty((4, 4))
        )


def _pm_case(ivmin0):
    norb, n_ap_file = 2, 1
    n0 = np.array([2, 2])
    nv = np.array([4, 4])
    start = np.array([0, 8])  # in 4-byte units: 4 doubles per record
    buf = np.zeros(64, dtype=np.uint8)
    out = np.zeros((norb, 3, 3, 1))
    ivmin = np.array([ivmin0, 0])
    zero = np.zeros(2, dtype=np.int64)
    args = (buf, norb, n_ap_file, np.array([0]), np.array([0]), start, ivmin, zero, n0, nv, 0, 0, out)
    return _fast_orblib.scatter_pm_hist(*args)


def test_scatter_pm_hist_refuses_records_outside_the_histogram():
    assert _pm_case(1) is True  # rows 1..2 of 3 fit
    with pytest.raises(IndexError):
        _pm_case(2)  # rows 2..3 do not
    with pytest.raises(IndexError):
        _pm_case(-1)
