"""Unit and end-to-end checksum tests for energy-graded chunking and PooledModelIterator.

Usage:
    PYTHONPATH=. python dev_tests/test_pooled_chunking.py           # fast unit tests only
    PYTHONPATH=. python dev_tests/test_pooled_chunking.py --e2e     # + real Fortran E2E checksum test
"""

import argparse
import bz2
import hashlib
import os
import shutil
import struct
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from dynamite import orblib_chunks  # noqa: E402
from dynamite.orblib import LegacyOrbitLibrary as OrbLib  # noqa: E402


class _StubLib:
    def __init__(self, nE, nI2, nI3, dithering):
        self.settings = {"nE": nE, "nI2": nI2, "nI3": nI3, "dithering": dithering}

    n_orbit_starting_points = OrbLib.n_orbit_starting_points
    orbit_chunk_bounds = OrbLib.orbit_chunk_bounds


def test_weighted_chunk_bounds():
    # 1. Exact backward compatibility when weights=None
    for nE, nI2, nI3, dith in ((30, 25, 20, 3), (10, 6, 5, 1), (7, 5, 3, 2)):
        lib = _StubLib(nE, nI2, nI3, dith)
        n_orbits = nE * nI2 * nI3
        for nc in (1, 2, 5, 24, n_orbits, n_orbits + 3):
            b_u = lib.orbit_chunk_bounds(nc)  # ty: ignore[invalid-argument-type]
            assert sum(n for _, n, _ in b_u) == n_orbits
            pos = 1
            for s, n, _ in b_u:
                assert s == pos
                assert n >= 1
                pos += n
            assert pos == n_orbits + 1

    # 2. Energy-graded omega Cen layout: 30 x 25 x 20 = 15000 start points
    lib = _StubLib(30, 25, 20, 3)
    n_orbits = 15000
    for nc in (1, 2, 6, 24, 30):
        b = lib.orbit_chunk_bounds(nc, weights="energy_graded", tag_prefix="_t")  # ty: ignore[invalid-argument-type]
        assert len(b) == nc
        assert sum(n for _, n, _ in b) == n_orbits
        pos = 1
        for k, (s, n, tag) in enumerate(b):
            assert s == pos
            assert n >= 1
            assert tag == f"_t_c{k}"
            pos += n
        costs = orblib_chunks.chunk_costs(b, n_orbits, weights="energy_graded", nE=30)
        if nc >= 6:
            # Peak shells (mid-inner) should have strictly smaller chunks than outer shells
            sizes = [n for _, n, _ in b]
            assert min(sizes[: nc // 2]) < max(sizes[nc // 2 :]), sizes
            assert max(costs) / min(costs) < 1.35, (nc, costs)

    # 3. Print the actual 24-chunk and 30-chunk omega Cen box splits for inspection
    b24 = lib.orbit_chunk_bounds(24, weights="energy_graded", tag_prefix="")  # ty: ignore[invalid-argument-type]
    print(f"omega Cen 24 box chunks (sizes): {[n for _, n, _ in b24]}")
    b30 = lib.orbit_chunk_bounds(30, weights="energy_graded", tag_prefix="")  # ty: ignore[invalid-argument-type]
    print(f"omega Cen 30 box chunks (sizes): {[n for _, n, _ in b30]}")

    # 4. Custom weights and validation
    w_custom = [4.0] * 10 + [1.0] * 20
    bc = lib.orbit_chunk_bounds(10, weights=w_custom, tag_prefix="_x")  # ty: ignore[invalid-argument-type]
    assert sum(n for _, n, _ in bc) == n_orbits
    assert bc[0][1] < bc[-1][1]

    for bad in ("nonexistent", [], [-1.0, 2.0], [0.0, 1.0], [float("nan"), 1.0]):
        try:
            orblib_chunks.weighted_chunk_bounds(100, 4, weights=bad, nE=10)
            raise AssertionError(f"Expected ValueError for weights={bad!r}")
        except ValueError:  # noqa: PERF203  # a handful of bad inputs
            pass
    print("test_weighted_chunk_bounds: PASS")


def test_interpolgrid_ready():
    with tempfile.TemporaryDirectory() as td:
        assert not orblib_chunks.interpolgrid_ready(td)
        p = os.path.join(td, "interpolgrid")

        # Too short
        with open(p, "wb") as f:
            f.write(b"\x00" * 16)
        assert not orblib_chunks.interpolgrid_ready(td)

        # Valid layout: nphi=2, ntheta=3, nrad=4 -> rec3 = 3*2*3*4*8 = 576 bytes
        nphi, ntheta, nrad = 2, 3, 4
        rec3 = 3 * nphi * ntheta * nrad * 8
        r1 = struct.pack("<iiiiii", 16, 3, nphi, ntheta, nrad, 16)
        r2 = struct.pack("<ii6di", 52, 6, 0.1, 0.2, 0.3, -1.0, 1e-4, 1e4, 52)
        r3 = struct.pack("<i", rec3) + (b"\x00" * rec3) + struct.pack("<i", rec3)

        # Truncated mid-write
        with open(p, "wb") as f:
            f.write(r1 + r2 + r3[:-8])
        assert not orblib_chunks.interpolgrid_ready(td)

        # Bad trailing marker
        with open(p, "wb") as f:
            f.write(r1 + r2 + r3[:-4] + struct.pack("<i", rec3 - 1))
        assert not orblib_chunks.interpolgrid_ready(td)

        # Exact valid file
        with open(p, "wb") as f:
            f.write(r1 + r2 + r3)
        assert orblib_chunks.interpolgrid_ready(td)
    print("test_interpolgrid_ready: PASS")


def _sha256_maybe_bz2(path):
    h = hashlib.sha256()
    opener = bz2.open if path.endswith(".bz2") else open
    with opener(path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def run_e2e_checksum_test(legacy_dir, workdir):  # noqa: PLR0915  # one end-to-end scenario
    """Compare unchunked SplitModelIterator vs energy-graded PooledModelIterator
    on 3 distinct NGC6278 orbit libraries: verify byte-for-byte identical
    orbit library streams AND identical NNLS chi2/kinchi2, plus zero
    interpolgrid races.
    """
    import yaml

    import dynamite as dyn

    os.makedirs(workdir, exist_ok=True)
    base_cfg_path = os.path.join(HERE, "user_test_config_ml.yaml")
    in_src = os.path.join(HERE, "NGC6278_input")
    if not os.path.isdir(in_src):
        raise FileNotFoundError(f"Expected {in_src}")

    def write_cfg(run_dir, iterator_name, pooled):
        os.makedirs(run_dir, exist_ok=True)
        with open(base_cfg_path) as f:
            cfg = yaml.safe_load(f)
        # Unfix bh.m and fix ml so iteration 0+1 produces 3 distinct potentials
        cfg["system_components"]["bh"]["parameters"]["m"]["fixed"] = False
        cfg["system_parameters"]["ml"]["fixed"] = True
        cfg["orblib_settings"]["orbital_periods"] = 50
        cfg["orblib_settings"]["sampling"] = 5000
        cfg["parameter_space_settings"]["reuse_orblib_across_ml"] = False
        cfg["parameter_space_settings"]["stopping_criteria"]["n_max_mods"] = 3
        cfg["parameter_space_settings"]["stopping_criteria"]["n_max_iter"] = 2
        cfg["io_settings"]["input_directory"] = in_src.rstrip("/") + "/"
        cfg["io_settings"]["output_directory"] = os.path.join(run_dir, "out") + "/"
        cfg["legacy_settings"]["directory"] = legacy_dir

        mp = cfg["multiprocessing_settings"]
        mp["ncpus"] = 3
        mp["ncpus_weights"] = 2
        mp["total_cores"] = 8
        mp["modeliterator"] = iterator_name
        mp["orblibs_in_parallel"] = True
        if pooled:
            mp["orblib_chunks"] = 1
            mp["orblib_box_chunks"] = 6
            mp["orblib_tube_chunks"] = 2
            mp["orblib_box_chunk_weights"] = "energy_graded"
            mp["orblib_workers"] = 8
            mp["orblib_mkl_threads"] = 1
        else:
            mp["orblib_chunks"] = 1

        cfg_path = os.path.join(run_dir, "config.yaml")
        with open(cfg_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        return cfg_path

    def execute_run(name, iterator_name, pooled):
        run_dir = os.path.join(workdir, name)
        if os.path.isdir(run_dir):
            shutil.rmtree(run_dir)
        cfg_path = write_cfg(run_dir, iterator_name, pooled)
        t0 = time.perf_counter()
        c = dyn.config_reader.Configuration(
            cfg_path,
            reset_logging=True,
            user_logfile=False,
            reset_existing_output=True,
        )
        dyn.model_iterator.ModelIterator(config=c, plots=False)
        elapsed = time.perf_counter() - t0
        return run_dir, c.all_models.table, elapsed

    ref_dir, ref_tab, ref_t = execute_run("ref_split", "SplitModelIterator", False)
    pool_dir, pool_tab, pool_t = execute_run("test_pooled", "PooledModelIterator", True)

    assert len(ref_tab) == len(pool_tab), (len(ref_tab), len(pool_tab))
    assert len(ref_tab) >= 2, (len(ref_tab), len(pool_tab))
    print(f"E2E timing: Split(chunks=1)={ref_t:.1f}s vs Pooled(6box+2tube)={pool_t:.1f}s over {len(ref_tab)} models")

    files_to_check = [
        "orblib_qgrid.dat.bz2",
        "orblib_losvd_hist.dat.bz2",
        "orblib.dat_orbclass.out",
        "orblibbox_qgrid.dat.bz2",
        "orblibbox_losvd_hist.dat.bz2",
        "orblibbox.dat_orbclass.out",
    ]
    for i in range(len(ref_tab)):
        assert bool(ref_tab["all_done"][i]), f"row {i} not done"
        assert bool(pool_tab["all_done"][i]), f"row {i} not done"
        r_chi2, p_chi2 = float(ref_tab["chi2"][i]), float(pool_tab["chi2"][i])
        r_kchi2, p_kchi2 = float(ref_tab["kinchi2"][i]), float(pool_tab["kinchi2"][i])
        assert np.isclose(r_chi2, p_chi2, rtol=1e-12, atol=1e-10), (i, r_chi2, p_chi2)
        assert np.isclose(r_kchi2, p_kchi2, rtol=1e-12, atol=1e-10), (i, r_kchi2, p_kchi2)

        r_mod = os.path.join(ref_dir, "out", "models", os.path.dirname(ref_tab["directory"][i].rstrip("/")), "datfil")
        p_mod = os.path.join(pool_dir, "out", "models", os.path.dirname(pool_tab["directory"][i].rstrip("/")), "datfil")
        for fn in files_to_check:
            h1 = _sha256_maybe_bz2(os.path.join(r_mod, fn))
            h2 = _sha256_maybe_bz2(os.path.join(p_mod, fn))
            assert h1 == h2, f"SHA-256 mismatch on row {i} {fn}: {h1} != {h2}"

        # Check interpolgrid had zero races (built at most once across all 8 chunks)
        log_txt = ""
        for log_name in ("orblib.log", "orblibbox.log"):
            with open(os.path.join(p_mod, log_name)) as f:
                log_txt += f.read()
        n_built = log_txt.count("Writing interpolation table to disk")
        assert n_built <= 1, f"row {i}: expected interpolgrid written <= 1x, got {n_built}"
        print(
            f"  row {i}: chi2={p_chi2:.6f} (exact match), all 6 streams SHA-256 IDENTICAL, "
            f"interpolgrid builds={n_built}"
        )

    print("run_e2e_checksum_test: PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument(
        "--legacy-dir",
        default="/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran",
    )
    ap.add_argument(
        "--workdir",
        default="/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/test_pooled_e2e",
    )
    args = ap.parse_args()

    test_weighted_chunk_bounds()
    test_interpolgrid_ready()
    if args.e2e:
        run_e2e_checksum_test(args.legacy_dir, args.workdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
