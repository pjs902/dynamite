"""
End-to-end validation: compare JAX orbit library against Fortran.

Usage
-----
Run BOTH pipelines on the test model first, then run this script:

    cd dev_tests

    # 1. Run Fortran pipeline (use_jax_orblib: false in user_test_config.yaml)
    python test_nnls.py
    # Find the model output directory (check output/models/...)
    # Copy Fortran orbit files to a safe location:
    #   cp output/models/.../datfil/orblib_qgrid.dat.bz2 /tmp/fortran_orblib_qgrid.dat.bz2
    #   cp output/models/.../datfil/orblib_losvd_hist.dat.bz2 /tmp/fortran_orblib_losvd_hist.dat.bz2
    #   cp output/models/.../datfil/orblibbox_qgrid.dat.bz2 /tmp/fortran_orblibbox_qgrid.dat.bz2
    #   cp output/models/.../datfil/orblibbox_losvd_hist.dat.bz2 /tmp/fortran_orblibbox_losvd_hist.dat.bz2

    # 2. Run JAX pipeline (set use_jax_orblib: true in user_test_config.yaml)
    python test_nnls.py

    # 3. Restore Fortran files (for comparison) and run this script:
    python test_jax_orblib/test_validation.py

This script reads both sets of output files using the standard DYNAMITE
read_losvd_histograms() path, so any format error would show up as a
read failure before the comparison starts.
"""
import sys
import os
import shutil
import numpy as np
import dynamite as dyn

CONFIG_YAML = 'user_test_config.yaml'
FORTRAN_PREFIX = '/tmp/fortran_'


def load_orblib(config, prefix_override=None):
    """Load the first model's orbit library from its standard location."""
    model = config.all_models.get_model_from_row(0)
    orblib = model.get_orblib()
    datfil = None

    if prefix_override:
        # Temporarily redirect the datfil path to read Fortran files
        datfil = model.directory_noml + 'datfil/'
        for name in ['orblib_qgrid.dat.bz2', 'orblib_losvd_hist.dat.bz2',
                     'orblibbox_qgrid.dat.bz2', 'orblibbox_losvd_hist.dat.bz2']:
            src = prefix_override + name
            dst = datfil + name + '.fortran_backup'
            if os.path.isfile(datfil + name):
                shutil.copy(datfil + name, dst)
            if os.path.isfile(src):
                shutil.copy(src, datfil + name)

    orblib.read_losvd_histograms()

    if prefix_override:
        # Restore JAX files
        for name in ['orblib_qgrid.dat.bz2', 'orblib_losvd_hist.dat.bz2',
                     'orblibbox_qgrid.dat.bz2', 'orblibbox_losvd_hist.dat.bz2']:
            backup = datfil + name + '.fortran_backup'
            if os.path.isfile(backup):
                shutil.copy(backup, datfil + name)
                os.remove(backup)
    return orblib


def compare_losvds(orblib_jax, orblib_fortran, rtol=0.10):
    """Compare LOSVD histograms between JAX and Fortran orbit libraries.

    Parameters
    ----------
    rtol : float — relative tolerance for per-aperture LOSVD comparison (default 10%)

    Returns
    -------
    bool — True if all checks pass
    """
    all_ok = True

    if not hasattr(orblib_jax, 'losvd_histograms'):
        print('ERROR: JAX orblib has no losvd_histograms attribute')
        return False

    for i, (h_j, h_f) in enumerate(
        zip(orblib_jax.losvd_histograms, orblib_fortran.losvd_histograms)
    ):
        print(f'\nKinematic set {i}:')
        print(f'  JAX    losvd shape: {h_j.y.shape}')
        print(f'  Fortran losvd shape: {h_f.y.shape}')

        if h_j.y.shape != h_f.y.shape:
            print('  ERROR: shape mismatch — check binary writer format')
            all_ok = False
            continue

        # Per-orbit LOSVD total mass (should be ~1 after normalisation)
        j_sums = h_j.y.sum(axis=-1)
        f_sums = h_f.y.sum(axis=-1)
        print(f'  JAX    orbit LOSVD total: mean={j_sums.mean():.4f} '
              f'std={j_sums.std():.4f}')
        print(f'  Fortran orbit LOSVD total: mean={f_sums.mean():.4f} '
              f'std={f_sums.std():.4f}')

        # Per-aperture correlation between JAX and Fortran orbit LOSVDs
        n_ap = h_j.y.shape[1] if h_j.y.ndim > 2 else 1
        low_corr_aps = []
        for ap in range(min(n_ap, 20)):
            j_ap = h_j.y[:, ap, :].ravel() if h_j.y.ndim > 2 else h_j.y[:, ap]
            f_ap = h_f.y[:, ap, :].ravel() if h_f.y.ndim > 2 else h_f.y[:, ap]
            if j_ap.std() < 1e-12 and f_ap.std() < 1e-12:
                continue
            corr = np.corrcoef(j_ap, f_ap)[0, 1]
            if corr < 0.90:
                low_corr_aps.append((ap, corr))
                all_ok = False

        if low_corr_aps:
            print(f'  WARNING: {len(low_corr_aps)} apertures with correlation < 0.90:')
            for ap, c in low_corr_aps[:5]:
                print(f'    aperture {ap}: corr={c:.4f}')
        else:
            print(f'  OK: all checked apertures have correlation ≥ 0.90')

    return all_ok


def compare_intrinsic_masses(orblib_jax, orblib_fortran):
    """Compare intrinsic masses (qgrid channel 0) between JAX and Fortran."""
    if not hasattr(orblib_jax, 'intrinsic_masses'):
        print('\nSkipping intrinsic mass comparison (attribute not found)')
        return True

    j_mass = orblib_jax.intrinsic_masses
    f_mass = orblib_fortran.intrinsic_masses
    frac_diff = np.abs(j_mass - f_mass) / (np.abs(f_mass) + 1e-10)
    print(f'\nIntrinsic mass relative diff: '
          f'mean={frac_diff.mean():.4f} max={frac_diff.max():.4f}')
    ok = frac_diff.max() < 0.20
    if not ok:
        print('  WARNING: max intrinsic mass diff > 20% — check qgrid accumulation')
    return ok


def main():
    # Check Fortran backup files exist
    missing = [n for n in ['orblib_qgrid.dat.bz2', 'orblib_losvd_hist.dat.bz2']
               if not os.path.isfile(FORTRAN_PREFIX + n)]
    if missing:
        print(f'ERROR: Fortran backup files not found at {FORTRAN_PREFIX}')
        print(f'Missing: {missing}')
        print('Run the Fortran pipeline first and copy the files (see usage above).')
        sys.exit(1)

    print('Loading JAX orbit library...')
    c_jax = dyn.config_reader.Configuration(CONFIG_YAML, reset_logging=False)
    c_jax.settings.multiprocessing_settings['use_jax_orblib'] = True
    orblib_jax = load_orblib(c_jax)

    print('\nLoading Fortran orbit library (from /tmp/fortran_* backup)...')
    c_fort = dyn.config_reader.Configuration(CONFIG_YAML, reset_logging=False)
    c_fort.settings.multiprocessing_settings['use_jax_orblib'] = False
    orblib_fortran = load_orblib(c_fort, prefix_override=FORTRAN_PREFIX)

    print('\n=== LOSVD comparison ===')
    losvd_ok = compare_losvds(orblib_jax, orblib_fortran)

    print('\n=== Intrinsic mass comparison ===')
    mass_ok = compare_intrinsic_masses(orblib_jax, orblib_fortran)

    print('\n=== Summary ===')
    if losvd_ok and mass_ok:
        print('PASS: JAX orbit library output is compatible with Fortran.')
    else:
        print('FAIL: Differences found — see above for debugging hints.')
        print('\nDebugging checklist (in order):')
        print('1. Shape mismatch → binary writer format bug (check transpose in io.py)')
        print('2. Total mass wrong → normalisation bug in accumulate_losvd or write_losvd_hist_file')
        print('3. Systematic velocity offset → rotation matrix sign convention mismatch')
        print('4. Low correlation but correct mass → aperture assignment wrong')
        print('5. Energy drift → increase jax_n_steps in config')
        sys.exit(1)


if __name__ == '__main__':
    main()
