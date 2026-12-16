# DYNAMITE Turbo v3 (`feature/turbo-round`)

Zero-physics-compromise performance and numerical-accuracy upgrades for triaxial Schwarzschild orbit integration, GPFS I/O, and exact-`float64` NNLS weight solving, verified end-to-end on the $\omega$ Cen Gaia DR4 5-dataset grid (`dr4grid`: MUSE, HST PM, LVM, Gaia PM, RVS; $p = 45{,}000$ orbits, $m = 455\mathrm{k}$ rows).

## Summary of Changes

1. **Potential Interpolation v3 (`legacy_fortran/interpolpotent.f90`, `legacy_fortran/dmpotent.f90`, `dynamite/orblib_chunks.py`)**
   - Separated exact analytic Plummer BH ($a = 0.01$) and exact analytic DM halo (`bh_and_dm_accel`) from the 3D interpolation table so the grid stores only the smooth, cored triaxial MGE (`tp_accel`).
   - Upgraded from Legacy `640×64×64` trilinear interpolation to a branchless $C^2$ uniform tricubic B-spline (`320×56×32` SoA `cx, cy, cz`, `14.6 MB`, magic `315`, exact even-symmetry ghost-cell BCs at $\eta,\xi \in \{0,1\}$, atomic write, self-verifying pure-MGE harmonic core `core_err ~ 3.7e-8`, 7-bin stratified `ip_testaccuracy`).
   - Measured max relative force error over $3\times10^{-4}\text{–}5\times10^3\text{ arcsec}$ (`32,000` points):
     - `m00 (q=0.535)`: **`3.01e-7`** vs Legacy `1.70e-4` (**565×** more accurate).
     - `m10 (q=0.205)`: **`3.97e-7`** vs Legacy `3.56e-4` (**896×** more accurate).

2. **Orbit Integration & Output (`legacy_fortran/orblib_f_new_mirror.f90`, `legacy_fortran/sub/dop853.f`)**
   - Vectorized `CONTD8_ALL6` dense output, fused projection + direct-to-bin 1D/2D histogram storage (`histogram_boxed_store_fused`), bounding-box aperture overlap culling, `dither_rtol` inheritance within an orbit bundle, persistent output handles, and optional `qgrid_light_only` (`size_ql=1`, 16× smaller `qgrid` files).

3. **16 MB Sequential GPFS Streaming I/O & Exact-`float64` NNLS (`dynamite/_fast_orblib.c`, `dynamite/_fast_orblib.py`, `dynamite/orblib.py`, `dynamite/weight_solvers.py`)**
   - Replaced cold `mmap(MADV_SEQUENTIAL)` reads with 16 MB sequential `read()` C streaming (`walk_pm_records_fd_c`, `walk_losvd_records_fd_c`, `read_qgrid_density_fd_c`), verified bit-exact (`0.00e+00`) against `mmap`.
   - Zero-copy C-order row packing, Gustavson sparse/dense hybrid exact-`float64` Gram assembly (`sparse_ata_upper_rows_f64_c`), and OpenMP blocked triangular Cholesky solve (`potrs_lower_f64_omp`).

4. **Shared-Pool Orchestration & Telemetry (`dynamite/model_iterator.py`, `dynamite/model.py`)**
   - `PooledModelIterator` with energy-graded contiguous chunks, deferred post-NNLS `.bz2` compression (`defer_orblib_compress: true`, `keep_uncompressed_orblib: false`), parallel `orbitstart` ICs, exact per-model timing telemetry (`pool_timings_iter{N}.json`), and `AllModels` uncompressed `.dat` done-flag recognition.

## Build & Test

```bash
cd legacy_fortran && make all && make sbh_probe
cd ../dynamite && gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra _fast_orblib.c -o libfast_orblib.so -lm
cd .. && pytest -q dev_tests/test_orblib_chunking.py dev_tests/test_pooled_chunking.py \
    dev_tests/test_admm_free_p.py dev_tests/test_gram_blockwise.py dev_tests/test_sbh_fortran.py
```

## Measured End-to-End Verification (`run12_v3_clean`, 12 Models, 64 Cores, Production Inputs & `.bz2` Archives)

- **Wall time:** **`2.41 h` (`144.48 min`)** — **`5.69×`** faster than 64-core Pooled Legacy (`13.7 h`), **`15.3×`** faster than 48/24-core Split Legacy (`36.9 h`).
- **Integration:** `7.96 CPU-h/model` mean (`6.72–8.97 h`), **`0 / 0` failed orbits** across all `540,000` bundles (`14.58M` dither trajectories), `37.9×` fewer DOP853 retries (`184,910` vs `7,008,937`).
- **Exact-`float64` NNLS:** `15.34 min` 3-way mean (`8.92 min` solo, `14.14 min` on Legacy `.bz2`) vs `74.5 min` Legacy; direct cross-check on `m06_legacy_rep1` `.bz2` agrees with unmodified Legacy NNLS to **`Δχ² = +0.0013` (`1.7e-9`)**; KKT global optimality gap `≤ 5.7e-8`.
- **Scientific equivalence (all 12/12 models vs production `dr4grid`):** `kinchi2` Spearman rank correlation = **`1.000000`**, `Δkin = −112 ± 611` (zero bias, within `±1,302` unmodified Legacy realisation jitter), `max |Δw_box| = 0.34%`, 30-shell `L1 ≤ 0.0055`.

## Post-audit fixes (`feature/turbo-fixes`, 2026-12-16)

- **PSF Gaussian draws are chunk-invariant again (output change for PSF > 0).** `random_gauss` (`orblib_f_new_mirror.f90`) is back to the legacy per-call `gaussdev` -> `ran1` draw. The turbo version (ab3d782) used a per-process 65,536-entry pool plus a saved xoshiro state, neither reset by the per-orbit `ran1` reseed, so any library with a PSF sigma above the 1 km threshold (LVM, 1.0", in the dr4grid runs) depended on the chunk layout, and the one-time pool fill also shifted the first PSF orbit's sampling-phase draws. Libraries built by the turbo exe with PSF > 0 are therefore not reproduced by this exe; PSF = 0 libraries are unaffected (`random_gauss` is never called). The "bit-identical to unchunked" claims above hold again for PSF > 0 only with this fix. Test: `dev_tests/test_psf_rng_chunk_invariance.py` (the pool version fails it).
- **Directory reuse guards.** Start files carry `datfil/begin_parset.md5` (the orbit-library parset hash); `ics_match_settings` regenerates ICs when it is missing or differs, in the pooled Phase 1a as well as the serial paths, so a reused `orblib_<iter>_<row>` directory never integrates another potential's ICs. Merged library files already in `datfil` are reused only under a matching `orblib_parset.md5`; otherwise the build raises (`_refuse_stale_merged`, checked before integration and at merge). `merge_files` raises on a short chunk read instead of writing a short file; `AllModels.save` writes a temp file and `os.replace`s it; `building.lock` holds `host pid` and a lock from another host is treated as live (cannot be checked; remove by hand if that job is gone).
- **ADMM outcome recorded per model.** `orbit_weights.ecsv` meta now carries `admm_status`, `admm_converged`, `admm_iterations`, `admm_r_pri`, `admm_r_dual` for ADMM solves (multi-pass relative/Laplace solves: the last pass). Weights and chi2 unchanged (bit-identical on the synthetic equivalence set). The production driver's `logging.disable(logging.WARNING)` hid the "did NOT converge" warning; it is now `logging.disable(logging.INFO)` (veldist repo).
- **Hardening, no numerical change.** `admm_precision` and `gram_syrk_dtype` other than `float64` now raise (both float32 options gave chi2 = NaN on the real library; `nnls_dtype: float32` is untouched). The `dsyrk`/`ssyrk` calls into the reused `G_sub` buffer use their return value. The `_fast_orblib` wrappers check index ranges and shapes before calling C (`scatter_pm_hist` checks every kept record against `out` and `buf`); `dev_tests/test_fast_orblib_bounds.py`. Every Fortran `stop '<message>'` in `legacy_fortran/*.f90` and `sub/*.f90` (255) is `error stop`, so error exits return status 1 instead of 0 (gfortran).
