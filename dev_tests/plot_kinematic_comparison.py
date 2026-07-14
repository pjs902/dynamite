"""Produce kinematic map PNGs comparing grid vs. single-kappa vs.
symmetric-kappa vs. max-kappa random-IC models on the NGC6278 mock."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import dynamite as dyn

os.chdir('dev_tests')


def _register_model(config, model):
    """Add a row for `model` to config.all_models.table if one isn't
    already there -- LegacyOrbitLibrary.get_orblib() needs it (see
    dev_tests/test_random_ic/test_end_to_end.py's identical helper for
    the full explanation)."""
    all_models = config.all_models
    par_names = config.parspace.par_names
    parset_vals = tuple(float(v) for v in model.parset[par_names])
    for row in all_models.table[par_names]:
        if np.allclose(tuple(row), parset_vals):
            return
    output_directory = config.settings.io_settings['output_directory']
    prefix = output_directory + 'models/'
    directory_suffix = model.directory[len(prefix):] \
        if model.directory.startswith(prefix) else model.directory
    row = list(parset_vals)
    for col in all_models.table.colnames[len(par_names):]:
        if col == 'time_modified':
            row.append(str(np.datetime64('now', 's')))
        elif col == 'which_iter':
            row.append(0)
        elif col == 'directory':
            row.append(directory_suffix)
        elif col in ('orblib_done', 'weights_done', 'all_done'):
            row.append(False)
        else:
            row.append(np.nan)
    all_models.table.add_row(row)

CASES = [
    ('Grid', 'user_test_config_ml.yaml', 'kinematic_maps_grid.png'),
    ('Random-IC (single kappa)', 'user_test_config_ml_random_ic.yaml',
     'kinematic_maps_random.png'),
    ('Random-IC (symmetric kappa)',
     'user_test_config_ml_random_ic_symkappa.yaml',
     'kinematic_maps_symkappa.png'),
    ('Random-IC (max kappa=+-1)',
     'user_test_config_ml_random_ic_maxkappa.yaml',
     'kinematic_maps_maxkappa.png'),
]

results = []
for label, config_file, png_name in CASES:
    c = dyn.config_reader.Configuration(config_file,
                                        reset_existing_output=False)
    parset = c.parspace.get_parset()
    model = dyn.model.Model(config=c, parset=parset)
    model.setup_directories()
    _register_model(c, model)
    orblib = model.get_orblib()
    model.get_weights(orblib)

    plotter = dyn.plotter.Plotter(config=c)
    fig = plotter.plot_kinematic_maps(model=model, kin_set=0,
                                      v_sigma_option='fit',
                                      cbar_lims='combined')
    fig.savefig(png_name, dpi=150)
    print(f"Saved: dev_tests/{png_name}")

    a = dyn.analysis.Analysis(config=c, model=model, kin_set=0)
    mtab = a.get_gh_model_kinematic_maps(v_sigma_option='fit',
                                         kinematics_as='table')
    results.append((label, model.chi2, float(mtab['v'].min()),
                    float(mtab['v'].max()), float(mtab['sigma'].min()),
                    float(mtab['sigma'].max())))

print()
print(f"{'case':<28} {'chi2':>12} {'v range (km/s)':>20} "
     f"{'sigma range (km/s)':>20}")
for label, chi2, vmin, vmax, smin, smax in results:
    print(f"{label:<28} {chi2:>12.1f} [{vmin:>7.0f}, {vmax:>7.0f}]"
         f"{'':>4} [{smin:>7.0f}, {smax:>7.0f}]")
