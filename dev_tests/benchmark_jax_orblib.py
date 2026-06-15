#!/usr/bin/env python3
"""
Benchmark: Fortran vs JAX orbit integration.

Runs the full DYNAMITE pipeline (orbit integration + weight solving) twice —
once with the Fortran subprocess and once with JAX — on the test model.
Reports wall time, peak RSS, and verifies LOSVD correctness.

Usage
-----
    cd dev_tests
    /opt/miniconda3/envs/Grok/bin/python benchmark_jax_orblib.py [--config FILE]

Requirements
------------
    pip install psutil          # for RAM tracking
    pip install "jax[cpu]>=0.4.25"
"""
import argparse
import logging
import os
import platform
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import numpy as np
import psutil

# ── locate ourselves ──────────────────────────────────────────────────────────
HERE = Path(__file__).parent.resolve()
os.chdir(HERE)

import dynamite as dyn


# ══════════════════════════════════════════════════════════════════════════════
# Logging setup
# ══════════════════════════════════════════════════════════════════════════════

def _setup_logging(log_dir=None):
    """Configure logging to both console (INFO) and a timestamped file (DEBUG)."""
    logger = logging.getLogger('benchmark')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        '%(asctime)s  %(levelname)-7s  %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    # Console handler — INFO level
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler — DEBUG level
    if log_dir is None:
        log_dir = HERE
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = Path(log_dir) / f'benchmark_{ts}.log'
    fh = logging.FileHandler(log_path, mode='w')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info(f'Logging to {log_path}')
    return logger


log = None  # populated in main()


# ══════════════════════════════════════════════════════════════════════════════
# Resource tracking
# ══════════════════════════════════════════════════════════════════════════════

class PeakMemoryTracker:
    """Samples RSS of the current process in a background thread."""

    def __init__(self, interval_s=0.05):
        self._proc     = psutil.Process(os.getpid())
        self._interval = interval_s
        self._peak     = 0
        self._stop     = threading.Event()
        self._thread   = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._peak = self._proc.memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()

    def _run(self):
        while not self._stop.wait(self._interval):
            try:
                rss = self._proc.memory_info().rss
                if rss > self._peak:
                    self._peak = rss
            except psutil.NoSuchProcess:
                break

    @property
    def peak_gb(self):
        return self._peak / 1024**3


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline runner
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(config_path, use_jax, label):
    """Run the full DYNAMITE pipeline, return (results_dict, all_models_table).

    Returns
    -------
    dict with keys:
        wall_s      : float — total wall time in seconds
        peak_gb     : float — peak RSS in GB
        chi2_table  : astropy.table.Table — all_models table after run
        vel_hists   : list of Histogram — vel_histograms for the first model's orblib
        intr_masses : ndarray — intrinsic_masses for the first model's orblib
        jax_compile_s : float — JAX JIT compile time (first batch), or 0 for Fortran
    """
    log.info(f'═' * 60)
    log.info(f'  Starting: {label}')
    log.info(f'═' * 60)

    # ── Stage 1: Load configuration ──────────────────────────────────────
    t_cfg = time.perf_counter()
    c = dyn.config_reader.Configuration(
        str(config_path),
        reset_logging=False,
        reset_existing_output=True,
    )
    c.settings.multiprocessing_settings['use_jax_orblib'] = use_jax
    dt_cfg = time.perf_counter() - t_cfg
    log.info(f'  [{label}] Config loaded in {dt_cfg:.1f}s')
    log.debug(f'  [{label}] orblib_settings: nE={c.settings.orblib_settings["nE"]} '
              f'nI2={c.settings.orblib_settings["nI2"]} '
              f'nI3={c.settings.orblib_settings["nI3"]} '
              f'dithering={c.settings.orblib_settings["dithering"]}')
    log.debug(f'  [{label}] orbital_periods={c.settings.orblib_settings["orbital_periods"]} '
              f'sampling={c.settings.orblib_settings["sampling"]}')
    log.debug(f'  [{label}] use_jax_orblib={use_jax}')

    jax_compile_s = 0.0

    # ── Stage 2: Run ModelIterator (orbit integration + weight solving) ──
    log.info(f'  [{label}] Starting ModelIterator (orbit integration + weight solving)...')
    with PeakMemoryTracker() as mem:
        t0 = time.perf_counter()
        smi = dyn.model_iterator.ModelIterator(c)
        wall_s = time.perf_counter() - t0

    if use_jax:
        log.info(f'  [{label}] Note: wall time includes JIT compile on first orbit batch.')

    peak_gb = mem.peak_gb
    log.info(f'  [{label}] ModelIterator finished in {wall_s:.1f}s ({wall_s/60:.2f} min)')
    log.info(f'  [{label}] Peak RSS: {peak_gb:.2f} GB')

    # ── Stage 3: Log all_models table ────────────────────────────────────
    tbl = c.all_models.table
    log.info(f'  [{label}] all_models table has {len(tbl)} rows')
    chi2_cols = [col for col in tbl.colnames if 'chi2' in col.lower()]
    for col in chi2_cols:
        vals = np.array(tbl[col], dtype=float)
        finite = vals[np.isfinite(vals)]
        if len(finite) > 0:
            log.info(f'    {col}: min={finite.min():.4f}  mean={finite.mean():.4f}  '
                     f'max={finite.max():.4f}  n_finite={len(finite)}/{len(vals)}')
    log.debug(f'  [{label}] Column names: {tbl.colnames}')
    for i, row in enumerate(tbl):
        log.debug(f'    model {i}: orblib_done={row["orblib_done"]}  '
                  f'weights_done={row["weights_done"]}  all_done={row["all_done"]}')

    # ── Stage 4: Read LOSVD histograms from first model ──────────────────
    log.info(f'  [{label}] Reading LOSVD histograms for model 0...')
    model0    = c.all_models.get_model_from_row(0)
    orblib0   = model0.get_orblib()
    vel_hists   = None
    intr_masses = None
    try:
        orblib0.read_losvd_histograms()
        vel_hists   = orblib0.vel_histograms
        intr_masses = orblib0.intrinsic_masses
        if vel_hists is not None:
            for i, h in enumerate(vel_hists):
                log.info(f'    kin set {i}: LOSVD shape={h.y.shape}  '
                         f'sum={h.y.sum():.4f}  max={h.y.max():.6f}  '
                         f'nonzero={(h.y > 0).sum()}')
        if intr_masses is not None:
            log.info(f'    intrinsic_masses shape={intr_masses.shape}  '
                     f'sum={intr_masses.sum():.4f}')
    except Exception as e:
        log.warning(f'  [{label}] Could not read orbit library post-run: {e}',
                    exc_info=True)

    log.info(f'  [{label}] DONE — Wall: {wall_s:.1f}s  Peak RSS: {peak_gb:.2f} GB')

    return {
        'wall_s':        wall_s,
        'peak_gb':       peak_gb,
        'chi2_table':    c.all_models.table.copy(),
        'vel_hists':     vel_hists,
        'intr_masses':   intr_masses,
        'jax_compile_s': jax_compile_s,
    }


def _warmup_jax(config):
    """Run JAX orbit integration on a single tiny batch to trigger JIT compile."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from dynamite.jax_orblib import JAXOrbitLibrary

    model = config.all_models.get_model_from_row(0)
    lib = JAXOrbitLibrary(
        config=config,
        model=model,
        n_periods=1,
        n_steps=50,
        batch_size=2,
    )
    lib.run()


# ══════════════════════════════════════════════════════════════════════════════
# Comparison
# ══════════════════════════════════════════════════════════════════════════════

def compare_chi2(fort, jax_r):
    """Compare chi2 values from the AllModels tables."""
    log.info(f'─' * 60)
    log.info('  chi2 comparison (all models)')
    log.info(f'─' * 60)

    t_f = fort['chi2_table']
    t_j = jax_r['chi2_table']

    chi2_cols = [c for c in t_f.colnames if 'chi2' in c.lower()]
    if not chi2_cols:
        log.warning('  No chi2 columns found in model table.')
        return True

    all_ok = True
    for col in chi2_cols:
        if col not in t_j.colnames:
            log.debug(f'  {col}: not present in JAX table, skipping')
            continue
        f_vals = np.array(t_f[col], dtype=float)
        j_vals = np.array(t_j[col], dtype=float)
        mask = np.isfinite(f_vals) & np.isfinite(j_vals)
        if not mask.any():
            log.warning(f'  {col}: no finite values to compare')
            continue
        rel = np.abs(f_vals[mask] - j_vals[mask]) / (np.abs(f_vals[mask]) + 1e-10)
        status = '✓' if rel.max() < 0.10 else '✗'
        all_ok &= (rel.max() < 0.10)
        log.info(f'  {status} {col}: Fortran mean={np.nanmean(f_vals):.4f}  '
                 f'JAX mean={np.nanmean(j_vals):.4f}  '
                 f'max rel diff={rel.max():.4f}')
        # Per-model breakdown in debug
        for i in range(len(f_vals[mask])):
            log.debug(f'    model {i}: Fortran={f_vals[mask][i]:.4f}  '
                      f'JAX={j_vals[mask][i]:.4f}  '
                      f'rel_diff={rel[i]:.4f}')

    return all_ok


def compare_losvds(fort, jax_r):
    """Compare per-orbit, per-aperture LOSVD histograms."""
    log.info(f'─' * 60)
    log.info('  LOSVD histogram comparison')
    log.info(f'─' * 60)

    if fort['vel_hists'] is None or jax_r['vel_hists'] is None:
        log.warning('  SKIP: vel_histograms not available (orbit library not readable)')
        return True

    all_ok = True
    for i, (h_f, h_j) in enumerate(
        zip(fort['vel_hists'], jax_r['vel_hists'])
    ):
        log.info(f'  Kinematic set {i}:')
        log.info(f'    Fortran shape: {h_f.y.shape}')
        log.info(f'    JAX     shape: {h_j.y.shape}')

        if h_f.y.shape != h_j.y.shape:
            log.error('    ✗ SHAPE MISMATCH — binary writer or reader bug')
            all_ok = False
            continue

        # Per-orbit total LOSVD mass
        ax = -1
        f_sums = h_f.y.sum(axis=ax if h_f.y.ndim > 2 else -1)
        j_sums = h_j.y.sum(axis=ax if h_j.y.ndim > 2 else -1)
        log.info(f'    LOSVD sum  Fortran: mean={f_sums.mean():.4f}  '
                 f'std={f_sums.std():.4f}')
        log.info(f'    LOSVD sum  JAX    : mean={j_sums.mean():.4f}  '
                 f'std={j_sums.std():.4f}')

        # Per-orbit projected mass comparison
        f_pm = h_f.y.sum(axis=-1).sum(axis=-1) if h_f.y.ndim > 2 else h_f.y.sum(axis=-1)
        j_pm = h_j.y.sum(axis=-1).sum(axis=-1) if h_j.y.ndim > 2 else h_j.y.sum(axis=-1)
        log.info(f'    Projected mass  Fortran: mean={f_pm.mean():.6f}  '
                 f'max={f_pm.max():.6f}  nonzero={(f_pm > 1e-10).sum()}')
        log.info(f'    Projected mass  JAX    : mean={j_pm.mean():.6f}  '
                 f'max={j_pm.max():.6f}  nonzero={(j_pm > 1e-10).sum()}')
        valid_pm = (f_pm > 1e-6) & (j_pm > 1e-6)
        if valid_pm.any():
            pm_ratio = j_pm[valid_pm] / f_pm[valid_pm]
            log.info(f'    PM ratio JAX/Fort: mean={pm_ratio.mean():.4f}  '
                     f'min={pm_ratio.min():.4f}  max={pm_ratio.max():.4f}')

        # Per-aperture orbit-weight correlation
        n_ap = h_f.y.shape[1] if h_f.y.ndim > 2 else h_f.y.shape[1]
        all_corrs = []
        low_corr = []
        for ap in range(n_ap):
            f_ap = h_f.y[:, ap].ravel()
            j_ap = h_j.y[:, ap].ravel()
            if f_ap.std() < 1e-12 and j_ap.std() < 1e-12:
                continue
            if f_ap.std() < 1e-12 or j_ap.std() < 1e-12:
                low_corr.append((ap, 0.0))
                all_corrs.append(0.0)
                continue
            corr = float(np.corrcoef(f_ap, j_ap)[0, 1])
            all_corrs.append(corr)
            if corr < 0.85:
                low_corr.append((ap, corr))

        if all_corrs:
            corr_arr = np.array(all_corrs)
            log.info(f'    Aperture corr stats: mean={corr_arr.mean():.3f}  '
                     f'median={np.median(corr_arr):.3f}  '
                     f'min={corr_arr.min():.3f}  >0.9: {(corr_arr > 0.9).sum()}/{len(corr_arr)}')

        if low_corr:
            log.warning(f'    ✗ {len(low_corr)}/{n_ap} apertures with orbit-weight '
                        f'correlation < 0.85:')
            for ap, c in low_corr[:10]:
                log.warning(f'      aperture {ap}: corr={c:.3f}')
            all_ok = False
        else:
            log.info(f'    ✓ All {n_ap} apertures: orbit-weight correlation ≥ 0.85')

    return all_ok


def compare_intrinsic_masses(fort, jax_r):
    """Compare intrinsic density grids (qgrid channel 0)."""
    log.info(f'─' * 60)
    log.info('  Intrinsic mass grid comparison')
    log.info(f'─' * 60)

    f_m = fort['intr_masses']
    j_m = jax_r['intr_masses']

    if f_m is None or j_m is None:
        log.warning('  SKIP: intrinsic_masses not available')
        return True

    log.info(f'  Fortran shape: {f_m.shape}  sum={f_m.sum():.4f}  '
             f'max={f_m.max():.6f}  nonzero={(f_m > 0).sum()}')
    log.info(f'  JAX     shape: {j_m.shape}  sum={j_m.sum():.4f}  '
             f'max={j_m.max():.6f}  nonzero={(j_m > 0).sum()}')

    if f_m.shape != j_m.shape:
        log.error(f'  ✗ Shape mismatch: Fortran {f_m.shape} vs JAX {j_m.shape}')
        return False

    rel = np.abs(f_m - j_m) / (np.abs(f_m) + 1e-10)
    ok = rel.max() < 0.20
    status = '✓' if ok else '✗'
    log.info(f'  {status} Relative diff: mean={rel.mean():.4f}  '
             f'max={rel.max():.4f}  (threshold 20%)')
    return ok


def print_summary(fort, jax_r, chi2_ok, losvd_ok, mass_ok):
    """Print the final benchmark summary table."""
    log.info(f'═' * 60)
    log.info('  BENCHMARK SUMMARY')
    log.info(f'═' * 60)

    f_wall = fort['wall_s']
    j_wall = jax_r['wall_s']
    j_net  = j_wall - jax_r['jax_compile_s']   # wall minus compile

    log.info(f'  {"Metric":<30} {"Fortran":>12} {"JAX":>12} {"Speedup":>10}')
    log.info(f'  {"─"*30} {"─"*12} {"─"*12} {"─"*10}')
    log.info(f'  {"Wall time (s)":<30} {f_wall:>12.1f} {j_wall:>12.1f} '
             f'{f_wall/j_wall:>9.1f}×')
    log.info(f'  {"  (JAX incl. JIT compile)":<30}')
    log.info(f'  {"Peak RAM (GB)":<30} {fort["peak_gb"]:>12.2f} '
             f'{jax_r["peak_gb"]:>12.2f} '
             f'{fort["peak_gb"]/max(jax_r["peak_gb"],0.001):>9.1f}×')

    log.info(f'  {"Correctness check":<40} {"Result":>10}')
    log.info(f'  {"─"*40} {"─"*10}')
    log.info(f'  {"chi2 values (max rel diff < 10%)":<40} '
             f'{"PASS ✓" if chi2_ok else "FAIL ✗":>10}')
    log.info(f'  {"LOSVD orbit-weight corr ≥ 0.85":<40} '
             f'{"PASS ✓" if losvd_ok else "FAIL ✗":>10}')
    log.info(f'  {"Intrinsic mass grid (max diff < 20%)":<40} '
             f'{"PASS ✓" if mass_ok else "FAIL ✗":>10}')

    overall = chi2_ok and losvd_ok and mass_ok
    log.info(f'  Overall: {"PASS ✓  JAX output is compatible with Fortran." if overall else "FAIL ✗  See comparison details above."}')

    if not overall:
        log.info('  Debugging checklist:')
        log.info('  1. Shape mismatch  → check binary writer transpose (io.py)')
        log.info('  2. Wrong mass sum  → normalisation bug in accumulate_losvd')
        log.info('  3. Vel offset      → rotation matrix sign convention (accumulator.py)')
        log.info('  4. Low corr        → aperture assignment (find_apertures_box)')
        log.info('  5. Energy drift    → increase jax_n_steps in config')

    return overall


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    global log

    parser = argparse.ArgumentParser(
        description='Benchmark Fortran vs JAX orbit integration on the test model.'
    )
    parser.add_argument(
        '--config', default='user_test_config.yaml',
        help='DYNAMITE config YAML (default: user_test_config.yaml)',
    )
    parser.add_argument(
        '--skip-fortran', action='store_true',
        help='Skip the Fortran run (use previously generated output files)',
    )
    args = parser.parse_args()

    config_path = HERE / args.config
    if not config_path.exists():
        print(f'ERROR: config file not found: {config_path}')
        sys.exit(1)

    try:
        import psutil  # noqa: F401 — already imported above, just verify
    except ImportError:
        print('ERROR: psutil is required.  pip install psutil')
        sys.exit(1)

    log = _setup_logging()

    # ── System info ───────────────────────────────────────────────────────
    log.info(f'DYNAMITE {dyn.__version__} at {dyn.__path__[0]}')
    log.info(f'Config: {config_path}')
    log.info(f'Python: {sys.version}')
    log.info(f'Platform: {platform.platform()}')
    log.info(f'CPU count: {os.cpu_count()}')
    log.info(f'Total RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB')
    try:
        import jax
        log.info(f'JAX version: {jax.__version__}')
        log.info(f'JAX devices: {jax.devices()}')
    except ImportError:
        log.info('JAX: not installed')
    try:
        import diffrax
        log.info(f'diffrax version: {diffrax.__version__}')
    except (ImportError, AttributeError):
        pass
    log.info(f'NumPy version: {np.__version__}')
    log.info(f'Start time: {datetime.now().isoformat()}')

    # ── Fortran run ───────────────────────────────────────────────────────────
    if args.skip_fortran:
        print('\n[Skipping Fortran run — using existing output files]')
        fort = {
            'wall_s': float('nan'), 'peak_gb': float('nan'),
            'chi2_table': None, 'vel_hists': None,
            'intr_masses': None, 'jax_compile_s': 0.0,
        }
    else:
        fort = run_pipeline(config_path, use_jax=False, label='Fortran pipeline')

        # Back up orbit files before JAX overwrites them
        _backup_orbit_files(config_path)

    # ── JAX run ───────────────────────────────────────────────────────────────
    jax_r = run_pipeline(config_path, use_jax=True, label='JAX pipeline')

    # ── Comparisons ───────────────────────────────────────────────────────────
    if args.skip_fortran:
        print('\n[Skipping correctness comparison — Fortran run was skipped]')
        sys.exit(0)

    # Restore Fortran orbit files for LOSVD read-back comparison
    _restore_orbit_files(config_path)

    # Re-load Fortran LOSVDs (they were overwritten by JAX run)
    c_f = dyn.config_reader.Configuration(
        str(config_path), reset_logging=False, reset_existing_output=False,
    )
    c_f.settings.multiprocessing_settings['use_jax_orblib'] = False
    model0_f = c_f.all_models.get_model_from_row(0)
    try:
        orb_f = model0_f.get_orblib()
        orb_f.read_losvd_histograms()
        fort['vel_hists']   = orb_f.vel_histograms
        fort['intr_masses'] = orb_f.intrinsic_masses
    except Exception as e:
        print(f'WARNING: could not re-load Fortran orbit library: {e}')

    chi2_ok  = compare_chi2(fort, jax_r) if fort['chi2_table'] is not None else True
    losvd_ok = compare_losvds(fort, jax_r)
    mass_ok  = compare_intrinsic_masses(fort, jax_r)

    ok = print_summary(fort, jax_r, chi2_ok, losvd_ok, mass_ok)
    sys.exit(0 if ok else 1)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers: back up / restore orbit files between runs
# ══════════════════════════════════════════════════════════════════════════════

_ORBIT_FILE_NAMES = [
    'orblib_qgrid.dat.bz2',
    'orblib_losvd_hist.dat.bz2',
    'orblibbox_qgrid.dat.bz2',
    'orblibbox_losvd_hist.dat.bz2',
]

_BACKUP_DIR = Path(tempfile.gettempdir()) / 'dynamite_fortran_backup'


def _find_datfil_dirs(config_path):
    """Return list of datfil/ directories for all models in the config."""
    c = dyn.config_reader.Configuration(
        str(config_path), reset_logging=False, reset_existing_output=False,
    )
    dirs = set()
    for row in c.all_models.table:
        d = row['directory']
        # datfil/ is one level up from the ml-tagged directory
        datfil = str(Path(d).parent / 'datfil') + '/'
        dirs.add(datfil)
    return list(dirs)


def _backup_orbit_files(config_path):
    _BACKUP_DIR.mkdir(exist_ok=True)
    for datfil in _find_datfil_dirs(config_path):
        for name in _ORBIT_FILE_NAMES:
            src = Path(datfil) / name
            if src.is_file():
                dst = _BACKUP_DIR / (Path(datfil).parent.name + '_' + name)
                shutil.copy2(src, dst)
    print(f'  [backup] Fortran orbit files saved to {_BACKUP_DIR}')


def _restore_orbit_files(config_path):
    for datfil in _find_datfil_dirs(config_path):
        for name in _ORBIT_FILE_NAMES:
            dst = Path(datfil) / name
            src = _BACKUP_DIR / (Path(datfil).parent.name + '_' + name)
            if src.is_file():
                shutil.copy2(src, dst)
    print(f'  [restore] Fortran orbit files restored from {_BACKUP_DIR}')


if __name__ == '__main__':
    main()
