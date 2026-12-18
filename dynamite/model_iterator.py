import json
import os
import time
import logging
import signal
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from astropy.io import ascii
import multiprocess as mp
import matplotlib.pyplot as plt

from dynamite import parameter_space
from dynamite import weight_solvers as ws
from dynamite import constants as dyn_constants
from dynamite import plotter
from dynamite import orblib as dyn_orblib
from dynamite import orblib_chunks
from typing import Any


class _TaskWatch(object):
    """Picklable wrapper that records which pid is running which task.

    Kept a module-level class rather than a closure so it pickles cleanly
    under every start method, not just fork.
    """
    def __init__(self, func, live):
        self.func = func
        self.live = live

    def __call__(self, indexed_arg):
        idx, arg = indexed_arg
        self.live[idx] = os.getpid()
        try:
            return self.func(arg)
        finally:
            self.live.pop(idx, None)


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _proc_rss_mb(pid):
    """Resident memory of a pid in MiB, or None (portable no-op off Linux)."""
    try:
        with open(f'/proc/{pid}/statm') as fh:
            resident_pages = int(fh.read().split()[1])
        return resident_pages * os.sysconf('SC_PAGE_SIZE') / 2 ** 20
    except (OSError, ValueError, IndexError):
        return None


def _live_pool_workers(pool, extra_pids=()):
    """(pid, rss_mb|None) for processes affiliated with this pool."""
    pids = list(dict.fromkeys(list(extra_pids) + [
        p.pid for p in list(getattr(pool, '_pool', []) or [])
        if getattr(p, 'pid', None)]))
    out = []
    for pid in pids:
        if _pid_alive(pid):
            out.append((pid, _proc_rss_mb(pid)))
    return out


def _bounded_terminate(pool, extra_pids=(), timeout=120, logger=None):
    """pool.terminate() that cannot hang the error path, then SIGKILL leftovers.

    terminate() joins handler threads which can block forever on dead or
    wedged workers; run it in a thread and move on after ``timeout``.
    Residual pool-affiliated PIDs then get SIGKILL, guarded by a cmdline
    check so a recycled PID can never kill an innocent process.
    """
    t = threading.Thread(target=pool.terminate, daemon=True)
    t.start()
    t.join(timeout=timeout)
    me = os.getpid()
    seen, killed = set(), []
    for pid, _ in _live_pool_workers(pool, extra_pids):
        if not pid or pid == me or pid in seen:
            continue
        seen.add(pid)
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as fh:
                cmd = fh.read().decode('utf-8', 'replace')
        except OSError:
            continue  # exited between the checks
        if 'python' not in cmd:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except OSError:
            pass
    if killed and logger is not None:
        logger.warning(f'pool teardown: SIGKILLed residual workers {killed}.')


def pool_map(pool, func, iterable, logger=None, poll=10.0, manager=None,
             phase=None):
    """``pool.map(func, iterable)``, but raise if a worker dies mid-task.

    ``Pool.map`` waits on the result queue with no timeout, so a worker that
    dies without posting a result - the kernel OOM-killer sending SIGKILL is
    the case that bites here - leaves the parent blocked forever while every
    other worker sits idle in a futex. A weight-solve grid hit exactly this
    twice, losing 8-10 h of wall clock each time with no error and no output.
    A Python-level MemoryError is already caught and turned into a nan model
    by the solvers; only an OS-level kill is invisible, so this is the one gap.

    Detection cannot work by scanning ``pool._pool`` for a non-zero exitcode:
    ``_join_exited_workers`` runs on the pool's own handler thread, deletes the
    dead worker from that list and immediately starts a replacement, so a
    poller almost never sees the corpse. Instead each task registers the pid
    running it in a shared dict and clears it on return; a task whose
    registered pid no longer exists was killed and its result will never
    arrive.
    """
    log = logger or logging.getLogger(f'{__name__}.pool_map')
    items = list(iterable)
    own_manager = manager is None
    if own_manager:
        manager = _safe_mp_context().Manager()
    try:
        live = manager.dict()
        result = pool.map_async(_TaskWatch(func, live), list(enumerate(items)))
        while not result.ready():
            result.wait(poll)
            if result.ready():
                break
            lost = [(k, pid) for k, pid in list(live.items())
                    if not _pid_alive(pid)]
            if lost:
                detail = ', '.join(
                    f'task {k} (input {items[k]!r}) on pid {pid}'
                    for k, pid in lost)
                sibs = _live_pool_workers(
                    pool, [pid for _, pid in list(live.items())])
                sib_gb = sum(r for _, r in sibs if r) / 1024
                txt = (f'Worker process died without returning a result '
                       f'(phase={phase}, {detail}). '
                       f'{len(sibs)} sibling workers alive, '
                       f'{sib_gb:.1f} GiB RSS total. Suspects in order: '
                       'kernel OOM-killer (dmesg -T | grep -i oom; lower '
                       'ncpus_weights if so); native segfault '
                       '(faultlogs/worker_<pid>.log and launch output '
                       '"Fatal Python error"); external kill. The input '
                       'shown is the pool input entry (a table row id, or '
                       'an (index, row[, flags]) tuple); map rows to model '
                       'directories via the all_models table. '
                       'Aborting instead of waiting forever on a result '
                       'that will never arrive.')
                log.error(txt)
                _bounded_terminate(
                    pool, [pid for _, pid in list(live.items())],
                    logger=log)
                raise RuntimeError(txt)
        return result.get()
    finally:
        if own_manager:
            manager.shutdown()


def check_blas_threading(logger):
    """Log the BLAS setup; refuse multi-threaded OpenBLAS.

    OpenBLAS as bundled in pip scipy/numpy wheels is built with
    BUFFERSIZE=20 (32 MiB per thread); threaded ?syrk packs past it with no
    bounds check at omega Cen sizes (n~45000), giving silently wrong Gram
    matrices or segfaults (2026-09-16 crashes). Multi-threaded runs need an
    MKL-backed numpy/scipy (e.g. ENV_mkl, MKL_NUM_THREADS=8). See
    PM_grid/BLAS_THREADING_FINDINGS_2026-09-23.md.
    """
    try:
        import scipy.linalg  # noqa: F401 - loads scipy's BLAS so it is listed
        from threadpoolctl import threadpool_info
    except ImportError:
        return
    for lib in threadpool_info():
        if lib['user_api'] != 'blas':
            continue
        logger.info(f"BLAS: {lib['internal_api']} {lib.get('version')}, "
                    f"{lib['num_threads']} threads "
                    f"({os.path.basename(lib['filepath'])})")
        if lib['internal_api'] == 'openblas' and lib['num_threads'] > 1:
            msg = (f"Multi-threaded OpenBLAS ({lib['filepath']}, "
                   f"{lib['num_threads']} threads) gives wrong results or "
                   "segfaults at production sizes. Use an MKL-backed env "
                   "with MKL_NUM_THREADS, or set OPENBLAS_NUM_THREADS=1. "
                   "See PM_grid/BLAS_THREADING_FINDINGS_2026-09-23.md.")
            logger.error(msg)
            raise RuntimeError(msg)


class ModelIterator(object):
    """Iterator for models

    Creating this ``ModelIterator`` object will (i) generate parameters sets,
    (ii) run models for those parameters, (iii) check stopping criteria, and
    iterate this procedure till a stopping criterion is met. This is implemented
    by creating a ``ModelInnerIterator`` object whose ``run_iteration`` method
    is called a number of times.

    Parameters
    ----------
    config : a ``dyn.config_reader.Configuration`` object
    model_kwargs : dict
        other kewyord argument required for this model
    do_dummy_run : Bool
        whether this is a dummy run - if so, dummy_chi2_funciton is executed
        instead of the model (for testing!)
    dummy_chi2_function : function
        a function of model parameters to be executed instead of the real model
    plots : bool
        whether or not to make plots

    """
    def __init__(self,
                 config=None,
                 model_kwargs={},
                 do_dummy_run=None,
                 dummy_chi2_function=None,
                 plots=True):
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        if config is None:
            text = f'{__class__.__name__} needs configuration object, ' \
                   'None provided.'
            self.logger.error(text)
            raise ValueError(text)
        self.config = config
        check_blas_threading(self.logger)
        parameter_space_settings = config.settings.parameter_space_settings
        stopping_crit = parameter_space_settings['stopping_criteria']
        # get specified parameter generator
        par_generator_type = parameter_space_settings['generator_type']
        kwargs = {'parspace_settings':parameter_space_settings}
        par_generator = getattr(parameter_space,
                                par_generator_type)(config.parspace, **kwargs)

        if plots:
            the_plotter = plotter.Plotter(config)

        iterator = config.settings.multiprocessing_settings['modeliterator']
        model_inner_iterator = globals()[iterator](
            config=config,
            par_generator=par_generator,
            do_dummy_run=do_dummy_run,
            dummy_chi2_function=dummy_chi2_function)
        if len(config.all_models.table)>0:
            previous_iter = np.max(config.all_models.table['which_iter'])
        else:
            previous_iter = -1
        status = {}
        status['stop'] = False
        # if configured, re-calculate weights for past models where weight
        # calculation failed, include chi2_ext if applicable
        if config.settings.weight_solver_settings['reattempt_failures']:
            self.reattempt_failed_weights()
        iteration = 1
        while iteration <= stopping_crit['n_max_iter']:
            total_iter = previous_iter + iteration
            n_models_done = np.sum(config.all_models.table['all_done'])
            if n_models_done >= stopping_crit['n_max_mods']:
                status['n_max_mods_reached'] = True
                status['stop'] = True
            if status['stop'] is True:
                self.logger.info(f'Stopping after iteration {total_iter - 1} '
                                 f'because {status}.')
                break
            if total_iter > 0:
                self.logger.info(f'{par_generator_type}: iteration '
                                 f'{total_iter}')
                iteration += 1
            else:
                self.logger.info(f'{par_generator_type}: iterations 0 and 1')
                iteration += 2
            status = model_inner_iterator.run_iteration()
            if plots and not status['last_iter_added_no_new_models']:
                try:
                    self.chi2_vs_model_id_plot = \
                        the_plotter.make_chi2_vs_model_id_plot()
                    self.chi2_plot = the_plotter.make_chi2_plot()
                    self.kinematic_maps = \
                        the_plotter.plot_kinematic_maps(kin_set='all',
                                                        cbar_lims='default')
                    # GP inter-iteration diagnostic (proposals + EI + TR box),
                    # BayesOpt grids only, last so a GP-plot failure can never
                    # block the three standard plots above (same try already).
                    if par_generator_type == 'BayesOptGenerator':
                        self.gp_plot = the_plotter.make_gp_iteration_plot(
                            par_generator=self.par_generator,
                            iteration=total_iter)
                    plt.close('all')  # just to make sure...
                except:
                    self.logger.warning(f'Iteration {total_iter}: '
                                        'plotting failed!')

    def get_plots(self):
        """
        Returns the latest iteration's plots as figure objects.

        Returns
        -------
        tuple of matplotlib.pyplot.figure:
            matplotlib.pyplot.figure: chi2 vs. model id plot
            matplotlib.pyplot.figure: chisquare plot
            (matplotlib.pyplot.figure, str): kinematic maps of best model so
            far, kinematics name

        """
        chi2_vs_model_id_plot = self.chi2_vs_model_id_plot \
            if hasattr(self, 'chi2_vs_model_id_plot') else None
        chi2_plot = self.chi2_plot if hasattr(self, 'chi2_plot') else None
        kinematic_maps = self.kinematic_maps \
            if hasattr(self, 'kinematic_maps') else None
        return chi2_vs_model_id_plot, chi2_plot, kinematic_maps

    def reattempt_failed_weights(self):
        """Recalculates weights and - if applicable - chi2_ext for failed models

        Returns
        -------
        Updates the all_models table

        """
        config = self.config
        system = self.config.system
        all_models = self.config.all_models
        rows_with_orbits_but_no_weights = \
            [i for i, t in enumerate(all_models.table) \
                if t['orblib_done'] \
                    and not t['weights_done'] \
                    and not t['all_done']]
        # don't do weight solving for models that just differ in chi2_ext pars
        if system.has_chi2_ext:
            for row in all_models.get_chi2_ext_duplicates(
                                            rows_with_orbits_but_no_weights):
                rows_with_orbits_but_no_weights.remove(row)
        if len(rows_with_orbits_but_no_weights) > 0:
            to_do = all_models.table[rows_with_orbits_but_no_weights]
            to_do = list(to_do['directory'])
            self.logger.info(f'Reattempting weight solving: models {to_do}.')
            n_proc = config.settings.multiprocessing_settings['ncpus_weights']
            with _safe_mp_context().Pool(n_proc) as p:
                output = pool_map(p, self.get_missing_weights,
                                  rows_with_orbits_but_no_weights,
                                  logger=self.logger,
                                  phase='reattempt')
            for i, row in enumerate(rows_with_orbits_but_no_weights):
                chi2, kinchi2, kinmapchi2, time = output[i]
                all_models.table[row]['chi2'] = chi2
                all_models.table[row]['kinchi2'] = kinchi2
                all_models.table[row]['kinmapchi2'] = kinmapchi2
                all_models.table[row]['time_modified'] = time
                directory = all_models.table[row]['directory']
                if not all(np.isnan([chi2, kinchi2, kinmapchi2])):
                    all_models.table[row]['weights_done'] = True
                    all_models.table[row]['all_done'] = True
                    self.logger.info('Reattempting weight solving for model '
                                     f'in row {i}, {directory=} successful.')
                else:
                    self.logger.info('Reattempting weight solving for model '
                                     f'in row {i}, {directory=} failed.')
            all_models.save()
        if system.has_chi2_ext:
            rows_with_no_chi2_ext = [i for i, t in enumerate(all_models.table)\
                                     if np.isnan(t['chi2_ext_added'])]
            if len(rows_with_no_chi2_ext) > 0:
                to_do = all_models.table[rows_with_no_chi2_ext]
                to_do = list(zip(rows_with_no_chi2_ext, to_do['directory']))
                self.logger.info(f'Reattempting chi2_ext: models {to_do}.')
                n_proc = config.settings.multiprocessing_settings['ncpus_ext']
                with _safe_mp_context().Pool(n_proc) as p:
                    output = pool_map(p, self.get_missing_chi2_ext,
                                   rows_with_no_chi2_ext,
                                   phase='chi2_ext')
                for i, row in enumerate(rows_with_no_chi2_ext):
                    chi2, kinchi2, kinmapchi2, chi2_ext, time = output[i]
                    # get_missing_chi2_ext returns TOTALS (the model's chi2
                    # re-read from its weights, plus chi2_ext): assign, don't
                    # add -- `+=` doubled kinchi2/chi2 of every re-solved row
                    all_models.table[row]['chi2'] = chi2
                    all_models.table[row]['kinchi2'] = kinchi2
                    all_models.table[row]['kinmapchi2'] = kinmapchi2
                    all_models.table[row]['chi2_ext_added'] = chi2_ext
                    all_models.table[row]['time_modified'] = time
                    directory = all_models.table[row]['directory']
                    if not np.isnan(chi2_ext):
                        self.logger.info('Reattempting chi2_ext for model '
                                        f'in row {i}, {directory=} successful.')
                    else:
                        self.logger.info('Reattempting chi2_ext for model '
                                        f'in row {i}, {directory=} failed.')
                all_models.save()

    def get_missing_weights(self, row):
        """Recalculate weights for the model in a row of the all_models table

        Returns
        -------
        tuple (float, float, float, float, time object)
            The model's chi2, kinchi2, kinmapchi2, chi2_ext_added, time_modified

        """
        mod = self.config.all_models.get_model_from_row(row)
        mod.setup_directories()
        self.logger.debug(f'Reattempting weight solving for model {row}, '
                          f'directory={mod.directory}.')
        orblib = mod.get_orblib()
        _ = mod.get_weights(orblib)
        time = str(np.datetime64('now', 'ms'))
        return mod.chi2, mod.kinchi2, mod.kinmapchi2, time

    def get_missing_chi2_ext(self, row):
        """Recalculate chi2_ext for the model in a row of the all_models table

        Returns
        -------
        tuple (float, float, float, float, time object)
            The model's chi2, kinchi2, kinmapchi2, chi2_ext_added, time_modified

        """
        mod = self.config.all_models.get_model_from_row(row)
        self.logger.debug(f'Reattempting chi2_ext calculation for model {row}, '
                          f'directory={mod.directory}.')
        orblib = mod.get_orblib()
        _ = mod.get_weights(orblib)
        ext_chi2_comp=self.config.system.get_unique_ext_chi2_component()
        chi2_ext = ext_chi2_comp.get_chi2(model_id=row, config=self.config)
        mod.chi2 += chi2_ext
        mod.kinchi2 += chi2_ext
        mod.kinmapchi2 += chi2_ext
        mod.chi2_ext = chi2_ext
        time = str(np.datetime64('now', 'ms'))
        return mod.chi2, mod.kinchi2, mod.kinmapchi2, mod.chi2_ext, time


def _is_stranded_row(table, idx):
    """Whether a table row is stranded: directory assigned, but the orblib
    was never completed (no ``tube_box_done`` marker) and no weights file
    exists, and the row is not done. Empty-directory rows (normal new
    models) and completed rows are never stranded. Paths resolve against
    the caller's cwd (the grid directory), mirroring run_iteration.
    """
    row = table[idx]
    if row['directory'] == '' or row['all_done']:
        return False
    d = row['directory']
    noml = d[:d[:-1].rindex('/') + 1]
    marker = os.path.isfile(noml + 'datfil/tube_box_done')
    wfile = os.path.isfile(d + dyn_constants.weight_file)
    return (not marker) and (not wfile)


class ModelInnerIterator(object):
    """Class to run all models in a single iteration.

    Uses ``pathos.multiprocessing.Pool`` to execute the models

    Parameters
    ----------
    config : a ``dyn.config_reader.Configuration`` object
    par_generator : a ``dyn.parameter_space.ParameterGenerator`` child object
    do_dummy_run : Bool
        whether this is a dummy run - if so, dummy_chi2_function is executed
        instead of the model (for testing!)
    dummy_chi2_function : function
        a function of model parameters to be executed instead of the real model

    """
    def __init__(self,
                 config=None,
                 par_generator=None,
                 do_dummy_run=False,
                 dummy_chi2_function=None):
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')
        self.config = config
        self.system = config.system
        self.all_models = config.all_models
        self.has_chi2_ext = self.system.has_chi2_ext  # for performance
        self.orblib_parameters = config.parspace.par_names[:]
        if self.has_chi2_ext:
            ext_chi2_component = self.system.get_unique_ext_chi2_component()
            non_orblib_pars = [p.name for p in ext_chi2_component.parameters]
        else:
            non_orblib_pars = []
        if config.settings.parameter_space_settings.get(
                'reuse_orblib_across_ml', True):
            non_orblib_pars.append('ml')
        for par_name in non_orblib_pars:
            try:
                self.orblib_parameters.remove(par_name)
            except:
                self.logger.error(f"Parameter '{par_name}' not found - check "
                                "implementation")
                raise
        self.logger.debug(f'orblib_parameters: {self.orblib_parameters}')
        self.par_generator = par_generator
        self.do_dummy_run = do_dummy_run
        if self.do_dummy_run:
            assert dummy_chi2_function is not None
            # TODO: assert dummy_chi2_function is a valid function of parset
        self.dummy_chi2_function = dummy_chi2_function
        self.ncpus = config.settings.multiprocessing_settings['ncpus']
        self.ncpus_ext = config.settings.multiprocessing_settings['ncpus_ext']
        self.ncpus_weights = \
            config.settings.multiprocessing_settings['ncpus_weights']
        # optional: recycle each weight-solving worker after N models rather
        # than reusing it for the whole run. Guards against RSS creep across
        # models in a long-lived worker (heap fragmentation from the orbit
        # library's read/combine copy chain was measured to prevent freed
        # memory from being returned to the OS - see
        # dev_notes/oom_memory_investigation.md). Does not reduce the memory
        # used *during* one model's solve; only `nnls_dtype`
        # (weight_solver_settings) or restructuring the orbit library read
        # path do that. None (default) matches the previous behaviour of
        # reusing workers for the whole run.
        self.ncpus_weights_maxtasksperchild = \
            config.settings.multiprocessing_settings.get(
                'ncpus_weights_maxtasksperchild', None)
        self.n_to_do = 0

    def resolve_orblib_chunks(self, n_orblib):
        """Choose how many chunks to split each orbit library into.

        With ``orblib_chunks: auto``, the chunk count is decided per iteration
        rather than once in the configuration file, because it depends on how
        many orbit libraries this iteration actually builds. A wide iteration
        already occupies the machine and gets no chunking; a narrow one, such
        as the later stages of a parameter search or the tail of any
        iteration, spreads each library over the cores that would otherwise
        sit idle.

        Chunking only reduces a model's wall-clock time, never the total CPU
        time, so there is nothing to gain from splitting further than the
        available cores.

        Parameters
        ----------
        n_orblib : int
            number of new orbit libraries to be built this iteration

        Returns
        -------
        int
            the chunk count, also written back into the multiprocessing
            settings so that the worker processes pick it up

        """
        settings = self.config.settings.multiprocessing_settings
        if not settings.get('orblib_chunks_auto', False):
            return settings['orblib_chunks']
        if n_orblib == 0:  # nothing to integrate, only weights to solve
            settings['orblib_chunks'] = 1
            return 1
        # the chunked script runs both orbit families concurrently whatever
        # orblibs_in_parallel says, so the divisor is always 2 here
        families = 2
        chunks = max(1, settings['total_cores'] // (n_orblib * families))
        settings['orblib_chunks'] = chunks
        self.logger.info(
            f'{n_orblib} orbit librar(y/ies) this iteration, '
            f"{settings['total_cores']} total cores -> orblib_chunks="
            f'{chunks} ({n_orblib * families * chunks} integration processes).')
        return chunks

    def run_iteration(self, split_orblib_weights=False):
        """Run one iteration step

        Executes one iteration step: run all models in self.all_models.table
        for which all_done == False. The model runs (1) build the orbit
        library and (2) execute weight_solver. The models are run in parallel
        threads as defined in the ncpus parameter in the configuration file.
        In case multiple models comprise the same (new) orbit library it is
        ensured that it is calculated only once, avoiding conflicting
        threads and saving resources. If a method that calculates an external
        chi2 exists, the resulting chi2 value will be added to the DYNAMITE
        chi2 values.

        Parameters
        ----------
        split_orblib_weights : bool, optional
            If True, first the orbit libraries are calculated in self.ncpus
            parallel pools, then the weights in self.ncpus_weights parallel
            pools, and finally the external chi2 values in self.ncpus_ext
            parallel pools. The default is False.

        Returns
        -------
        dict
            ParameterGenerator.status.

        """

        self.par_generator.generate(current_models=self.all_models)
        self.all_models.save() # save all_models table once parameters are added
        if not self.par_generator.status['stop']:
            # Resurrect stranded rows (see _is_stranded_row): clearing the
            # directory re-enters them into the normal new-model flow
            # (fresh dirs, full rebuild; stale chunks are ignored by
            # tag-scoped merging, the claim lock retakes builds, the
            # parset-hash guard validates any reuse).
            n_resurrected = 0
            for i in range(len(self.all_models.table)):
                if _is_stranded_row(self.all_models.table, i):
                    self.all_models.table[i]['directory'] = ''
                    n_resurrected += 1
            if n_resurrected:
                self.logger.info(
                    f'Resurrecting {n_resurrected} stranded model(s) for '
                    'rebuild.')
                self.all_models.save()
            # find new models which are those with an empty directory string
            # and always correspond to either iteration 0+1 or
            # the current iteration if iteration > 1
            rows_to_do = np.where(self.all_models.table['directory'] == '')
            rows_to_do = rows_to_do[0]
            self.logger.debug(f'rows_to_do: {rows_to_do}.')
            self.n_to_do = len(rows_to_do)
            # rows_to_do_orblib are the rows that need orblib and weight_solver
            rows_to_do_orblib=[i for i in rows_to_do if self.is_new_orblib(i)]
            n_orblib = len(rows_to_do_orblib)
            # decide the chunk count before any pool is started: the workers
            # read it from the (pickled) configuration when they build a
            # library, so it must be settled now
            self.resolve_orblib_chunks(n_orblib)
            # rows_to_do_ml are the rows that need weight_solver only
            rows_to_do_ml=[i for i in rows_to_do if i not in rows_to_do_orblib]
            self.assign_model_directories(rows_to_do_orblib, rows_to_do_ml)
            # don't do weight solving for models that just differ in chi2_ext
            # parameters
            if self.has_chi2_ext:
                for row in self.all_models.get_chi2_ext_duplicates(rows_to_do_ml):
                    rows_to_do_ml.remove(row)
            # save all_models here - as it is useful to have directories saved
            # even if the run fails and we don't reach the next save
            self.all_models.save()
            if split_orblib_weights:  # first the orblibs, then all weights
                do_orblib, do_weights, do_chi2_ext = True, False, False
                input_list_orblib = [i + (do_orblib, do_weights, do_chi2_ext)
                                     for i in enumerate(rows_to_do_orblib)]
                if len(input_list_orblib) > 0:
                    with _safe_mp_context().Pool(self.ncpus) as p:
                        output = pool_map(p, self.create_and_run_model,
                                          input_list_orblib,
                                          logger=self.logger,
                                          phase='orblib')
                    self.write_output_to_all_models_table(rows_to_do_orblib,
                                                          output)
                    self.all_models.save()
                do_orblib, do_weights, do_chi2_ext = False, True, False
                input_list_ml = [i + (do_orblib, do_weights, do_chi2_ext)
                        for i in enumerate(rows_to_do_orblib + rows_to_do_ml)]
                if len(rows_to_do_orblib + rows_to_do_ml) > 0:
                    with _safe_mp_context().Pool(
                        self.ncpus_weights,
                        maxtasksperchild=self.ncpus_weights_maxtasksperchild,
                    ) as p:
                        output = pool_map(p, self.create_and_run_model,
                                          input_list_ml, logger=self.logger,
                                          phase='weights')
                    self.write_output_to_all_models_table(
                        rows_to_do_orblib + rows_to_do_ml, output)
            else:  # first the orblibs incl. weights, then remaining weights
                input_list_orblib = list(enumerate(rows_to_do_orblib))
                input_list_ml = list(enumerate(rows_to_do_ml, start=n_orblib))
                if len(input_list_orblib) + len(input_list_ml) > 0:
                    with _safe_mp_context().Pool(self.ncpus) as p:
                        if len(input_list_orblib) > 0:
                            output_orblib = pool_map(p,
                                                     self.create_and_run_model,
                                                     input_list_orblib,
                                                     logger=self.logger,
                                                     phase='models')
                        if len(input_list_ml) > 0:
                            output_ml = pool_map(p,
                                                 self.create_and_run_model,
                                                 input_list_ml,
                                                 logger=self.logger,
                                                 phase='models')
                    if len(input_list_orblib) > 0:
                        self.write_output_to_all_models_table(rows_to_do_orblib,
                                                              output_orblib)
                    if len(input_list_ml) > 0:
                        self.write_output_to_all_models_table(rows_to_do_ml,
                                                              output_ml)
            # add ext_chi2
            if self.has_chi2_ext:
                do_orblib, do_weights, do_chi2_ext = False, False, True
                input_list = [i + (do_orblib, do_weights, do_chi2_ext)
                              for i in enumerate(rows_to_do)]
                with _safe_mp_context().Pool(self.ncpus_ext) as p:
                    output = pool_map(p, self.create_and_run_model,
                                      input_list, logger=self.logger,
                                      phase='chi2_ext')
                self.write_output_to_all_models_table(rows_to_do, output)
            self.all_models.save()  # save all_models table once models are run
            self.logger.info('Iteration done, '
                             f'{self.n_to_do} model(s) calculated.')
        return self.par_generator.status

    def is_new_orblib(self, row_idx):
        """
        Checks whether the orbit library characterized by the parameters in
        row number row_idx exists in earlier rows of self.all_models.table.

        Parameters
        ----------
        row_idx : int
            Row index of the model entry to be checked.

        Returns
        -------
        is_new : bool
            True if no earlier row contains the orbit library, False otherwise.

        """
        all_data = self.all_models.table[self.orblib_parameters]
        row_data = all_data[row_idx]
        previous_data = all_data[:row_idx]
        if any(np.allclose(tuple(row_data), tuple(r)) for r in previous_data):
            # self.logger.debug('Orblib exists above in table: '
            #                   f'{row_data}.')
            is_new = False
        else:
            # self.logger.debug(f'New orblib: {row_data}.')
            is_new = True
        return is_new

    def assign_model_directories(self, rows_orblib=[], rows_ml=[]):
        """
        Assigns model directories in all_models.table.

        Models indexed by rows_orblib:
        The model directories follow the pattern orblib_xxx_yyy/mlzz.zz/ where
        xxx is the iteration number, yyy a consecutive number of that
        iteration's orbit library, and zz.zz is the value of the models'
        ml parameter in the format given in its sformat attribute.

        Models indexed by rows_ml:
        These models re-use an existing orbit library. Hence, their directory
        strings re-use an existing orblib_xxx_yyy part and get augmented with
        the appropriate /mlzz.zz/.

        Parameters
        ----------
        rows_orblib : list, optional
            Indices of models with new orbit libraries. The default is None.
        rows_ml : list, optional
            Indices of models with existing orbit libraries.
            The default is None.

        Raises
        ------
        ValueError
            If the orbit library of a model in rows_ml cannot be found in
            all_models.table.

        Returns
        -------
        None.

        """
        # new orblib model directories
        nodir = ''
        for row in rows_orblib:
            iteration = self.all_models.table[row]['which_iter']
            t = self.all_models.table[:row]
            n = np.sum((t['which_iter']==iteration) & (t['directory']!=nodir))
            orblib_dir = f'orblib_{iteration:03d}_{n:03d}'
            self.all_models.table[row]['directory'] = orblib_dir
        # existing orblib directories
        orblib_data = self.all_models.table[self.orblib_parameters]
        for row in rows_ml:
            row_data = orblib_data[row]
            for idx, orblib in enumerate(orblib_data[:row]):
                if np.allclose(tuple(row_data), tuple(orblib)):
                    orblib_dir = self.all_models.table[idx]['directory']
                    if orblib_dir[-1] == '/': # need to strip ml subdirectory?
                        orblib_dir = orblib_dir[:orblib_dir[:-1].rindex('/')]
                    break
            else:
                text = f'Unexpected: cannot find orblib {dict(row_data)}.'
                self.logger.error(text)
                raise ValueError(text)
            self.all_models.table[row]['directory'] = orblib_dir
        # ml directories
        sformat = self.system.parameters[0].sformat # this is ml's format
        for row in rows_orblib+rows_ml:
            ml_dir = f"/ml{self.all_models.table['ml'][row]:{sformat}}/"
            self.all_models.table[row]['directory'] += ml_dir
            self.logger.debug(f"New model directory "
                f"{self.all_models.table[row]['directory']} assigned.")

    def create_and_run_model(self, data_input):
        """Main method to create and run a model

        Parameters
        ----------
        data_input : tuple of length 2 or 5
            len(input)==2:
            (i, row) where i is the index of a model in this iteration, and row
            is the row index of the all_models table for this model. Both the
            orblib and the weights will be computed, but no external chi2.
            len(input)==5:
            (i, row, get_orblib, get_weights, get_chi2_ext) where i and row
            are as above,
            get_orblib==True if the orblib needs to be computed
            get_weights==True if the weights need to be computed
            get_chi2_ext==True if the external chi2 needs to be computed and
            added to all DYNAMITE chi2 values (incompatible with
            get_orblib==True or get_weights==True)

        Returns
        -------
        tuple
            all the output for this model, bundled up in a tuple

        """
        if len(data_input) == 2:
            i, row = data_input
            get_orblib, get_weights, get_chi2_ext = True, True, False
        elif len(data_input) == 5:
            i, row, get_orblib, get_weights, get_chi2_ext = data_input
        else:
            msg = 'Unexpected input, need a tuple of length 2 or 5.'
            self.logger.error(msg)
            raise ValueError(msg)
        if not (get_orblib or get_weights or get_chi2_ext):
            msg = 'Specify get_orblib and/or get_weights or get_chi2_ext'
            self.logger.error(msg)
            raise ValueError(msg)
        if get_chi2_ext and (get_orblib or get_weights):
            msg = 'get_chi2_ext cannot be used with get_orblib or get_weights.'
            self.logger.error(msg)
            raise ValueError(msg)
        # BLAS threads are set once at launch (MKL_NUM_THREADS) and inherited;
        # workers do not touch threadpoolctl (its post-fork scan can SIGABRT a
        # child once the parent, e.g. botorch, has used it).
        mod = self.all_models.get_model_from_row(row)
        msg = 'get_orblib' if get_orblib else ''
        msg += ' get_weights' if get_weights else ''
        msg += ' get_chi2_ext' if get_chi2_ext else ''
        self.logger.info(f'... running {msg} for model {i+1} out of '
                         f'{self.n_to_do}: {mod.directory}.')
        orb_done = False
        wts_done = False
        if self.do_dummy_run:
            parset = self.all_models.get_parset_from_row(row)
            chi2_val = self.dummy_chi2_function(parset)
            mod.chi2 = chi2_val
            mod.kinchi2 = chi2_val   # mirrors chi2 so which_chi2='kinchi2' works
            mod.kinmapchi2 = np.nan
            orb_done = True
            wts_done = True
        else:
            mod.setup_directories()
            if not get_orblib and self.is_new_orblib(row) and \
                              not self.all_models.table['orblib_done'][row]:
                msg = f'Unexpected: orbit library in row {row}, ' \
                      f'directory {mod.directory} not existing! ' \
                      'Will calculate it (beware of multiprocessing - use ' \
                      'the restart feature or ncpus=1 in case of problems)...'
                self.logger.warning(msg)
            cwd = os.getcwd()
            try:
                orblib = mod.get_orblib()
                orb_done = True
                if self.has_chi2_ext:
                    mod.chi2_ext = np.nan
                if get_weights:
                    _ = mod.get_weights(orblib)
                    if not np.isnan(mod.weights[0]):
                        wts_done = True
                elif get_chi2_ext:  # here, orblib and weights already exist
                    wts_done = True  # hopefully...
                    ext_chi2_comp=self.system.get_unique_ext_chi2_component()
                    chi2_ext = ext_chi2_comp.get_chi2(model_id=row,
                                                      config=self.config)
                    w_solver = ws.WeightSolver(self.config, mod)
                    mod_chi2_dict = ascii.read(w_solver.weight_file).meta
                    mod.chi2 = mod_chi2_dict['chi2_tot'] + chi2_ext
                    mod.kinchi2 = mod_chi2_dict['chi2_kin'] + chi2_ext
                    mod.kinmapchi2 = mod_chi2_dict['chi2_kinmap'] + chi2_ext
                    mod.chi2_ext = chi2_ext
                else:
                    mod.chi2, mod.kinchi2, mod.kinmapchi2 \
                        = np.nan, np.nan, np.nan
            except RuntimeError:
                os.chdir(cwd)
                mod.chi2, mod.kinchi2, mod.kinmapchi2 = np.nan, np.nan, np.nan
                if self.has_chi2_ext:
                    mod.chi2_ext = np.nan
                w_txt = f'Model {i+1} (row {row}, ' \
                        f'directory {mod.directory}): get_orblib ' \
                        + ('or get_weights ' if get_weights else '') \
                        + ('or get_chi2_ext' if get_chi2_ext else '') \
                        + 'failed.' \
                        + (' all chi2 values set to nan!' \
                           if get_weights else '')
                self.logger.warning(w_txt)
        all_done = orb_done and wts_done
        time = str(np.datetime64('now', 'ms'))
        if self.has_chi2_ext:
            output = orb_done, wts_done, mod.chi2, \
                     mod.kinchi2, mod.kinmapchi2, mod.chi2_ext, all_done, time
        else:
            output = orb_done, wts_done, mod.chi2, \
                     mod.kinchi2, mod.kinmapchi2, all_done, time
        return output

    def write_output_to_all_models_table(self, rows_to_do, output):
        """write_output_to_all_models_table

        Parameters
        ----------
        rows_to_do : list of ints
            which rows of all models table to fill with output
        output : list
            output returned by Pool.map

        Returns
        -------
        Fills output into the all_models table

        """
        for i, row in enumerate(rows_to_do):
            if self.has_chi2_ext:
                orb_done, wts_done, chi2, kinchi2, kinmapchi2, chi2_ext, \
                    all_done, time = output[i]
                self.all_models.table['chi2_ext_added'][row] = chi2_ext
            else:
                orb_done, wts_done, \
                    chi2, kinchi2, kinmapchi2, all_done, time = output[i]
            self.all_models.table['orblib_done'][row] = orb_done
            self.all_models.table['weights_done'][row] = wts_done
            self.all_models.table['chi2'][row] = chi2
            self.all_models.table['kinchi2'][row] = kinchi2
            self.all_models.table['kinmapchi2'][row] = kinmapchi2
            self.all_models.table['all_done'][row] = all_done
            self.all_models.table['time_modified'][row] = time


class SplitModelIterator(ModelInnerIterator):
    """Class to run all models in a single iteration.

    First calculates the orbit libraries and then runs weight solving.
    Uses ``pathos.multiprocessing.Pool`` to execute the models.
    Orbit integration uses a pool of ncpus parallel processes, weight
    solving uses ncpus_weights from the Configuration object.

    Parameters
    ----------
    config : a ``dyn.config_reader.Configuration`` object
    par_generator : a ``dyn.parameter_space.ParameterGenerator`` child object
    do_dummy_run : Bool
        whether this is a dummy run - if so, dummy_chi2_funciton is executed
        instead of the model (for testing!)
    dummy_chi2_function : function
        a function of model parameters to be executed instead of the real model

    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logger = logging.getLogger(f'{__name__}.{__class__.__name__}')

    def run_iteration(self):
        """Execute one iteration step

        Calls the parameter generator and (a) calculates all new orbit
        libraries and consecutively (b) does the weight solving.
        (a) and (b) are run in their respective parallel pools
        as defined by the ncpus and ncpus_weights parameters, respectively.

        Returns
        -------
        dict
            ParameterGenerator.status.

        """
        return super().run_iteration(split_orblib_weights=True)


def _safe_mp_context() -> Any:
    """Return a fork-safe ``multiprocess`` context (``forkserver`` where available, else ``spawn``).

    Calling ``fork()`` after threads (``ThreadPoolExecutor``, MKL/OpenMP pools) exist in the
    parent process — especially when ``maxtasksperchild`` recycles workers mid-run — can
    deadlock the forked child inside ``futex`` locks held by another thread at fork time.
    ``forkserver`` forks every worker from a clean single-threaded helper started via ``exec``.
    """
    mp_mod: Any = mp
    method = "forkserver" if "forkserver" in mp_mod.get_all_start_methods() else "spawn"
    return mp_mod.get_context(method)


def _init_omp_threads(n_threads: int) -> None:
    """Configure OpenMP thread count and unbound affinity inside an IC worker."""
    n = max(1, int(n_threads))
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ.setdefault("OMP_PROC_BIND", "false")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")


def _init_weight_worker(n_threads: int) -> None:
    """Configure MKL + OpenMP thread counts inside a weight-solver worker."""
    n = max(1, int(n_threads))
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ.setdefault("OMP_PROC_BIND", "false")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")
    try:
        from threadpoolctl import threadpool_limits  # noqa: PLC0415  # lazy import, as written

        threadpool_limits(limits=n, user_api="blas")
        threadpool_limits(limits=n, user_api="openmp")
    except Exception:  # noqa: BLE001, S110  # any task failure must not stop the pool; best-effort cleanup
        pass
    try:
        from dynamite import _fast_orblib  # noqa: PLC0415  # lazy import, as written

        _fast_orblib.set_omp_threads(n)
    except Exception:  # noqa: BLE001, S110  # any task failure must not stop the pool; best-effort cleanup
        pass


class PooledModelIterator(ModelInnerIterator):
    """Shared chunk worker pool with pipelined, capped weight solving.

    Instead of assigning a fixed process pool per model and waiting for the
    slowest model in the batch before any weight solve starts, this iterator:

    1. Splits each orbit library into contiguous chunks (with separate box/tube
       counts and optional energy-graded box weights) so all chunks have
       roughly uniform wall-clock time.
    2. Dispatches chunks from all models in the iteration into one shared pool
       of Fortran subprocesses, strictly model-grouped and ordered Longest
       Processing Time first (LPT) within each model.
    3. Gates each model's chunks 2..N until its first chunk finishes writing
       ``interpolgrid`` (or exits), eliminating redundant grid builds and write
       races while allowing all models to build their grids in parallel.
    4. As soon as all chunks of a model finish, merges/compresses/computes MGE
       masses in a background thread and immediately submits that model (and
       any M/L siblings sharing its library) to a ``Pool(ncpus_weights)``
       weight-solving pool, dynamically deducting active NNLS MKL threads from
       the integration chunk budget so total cores stay within ``total_cores``.
    5. Saves ``all_models`` as each model finishes.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.logger = logging.getLogger(f"{__name__}.{__class__.__name__}")

    def _solve_weights_only(self, args: tuple[int, int]) -> tuple[Any, ...]:
        """Worker target for weight solving after an orblib is already done."""
        idx, row = args
        mod = self.all_models.get_model_from_row(row)
        self.logger.info(f"... running get_weights for model {idx + 1} out of {self.n_to_do}: {mod.directory}.")
        orb_done = False
        wts_done = False
        cwd = os.getcwd()
        try:
            mod.setup_directories()
            orblib = mod.get_orblib()
            orb_done = True
            if self.has_chi2_ext:
                mod.chi2_ext = np.nan
            _ = mod.get_weights(orblib)
            if not np.isnan(mod.weights[0]):
                wts_done = True
        except RuntimeError:
            os.chdir(cwd)
            mod.chi2, mod.kinchi2, mod.kinmapchi2 = np.nan, np.nan, np.nan
            if self.has_chi2_ext:
                mod.chi2_ext = np.nan
            self.logger.warning(
                f"Model {idx + 1} (row {row}, directory {mod.directory}): "
                "get_weights failed. all chi2 values set to nan!"
            )
        all_done = orb_done and wts_done
        now = str(np.datetime64("now", "ms"))
        if self.has_chi2_ext:
            return (orb_done, wts_done, mod.chi2, mod.kinchi2, mod.kinmapchi2, mod.chi2_ext, all_done, now)
        return (orb_done, wts_done, mod.chi2, mod.kinchi2, mod.kinmapchi2, all_done, now)

    def _prepare_ics_only(self, args: tuple[str, Any]) -> str:
        mod_dir, parset = args
        orblib = dyn_orblib.LegacyOrbitLibrary(config=self.config, mod_dir=mod_dir, parset=parset)
        orblib.create_fortran_input_orblib(mod_dir + "infil/")
        from dynamite import start_grid  # noqa: PLC0415  # lazy import, as written

        if start_grid.enabled(orblib.settings):
            orblib.get_orbit_ics_start_grid()
        else:
            orblib.get_orbit_ics()
        return mod_dir

    def _spawn_chunk(self, state: dict[str, Any], chunk: tuple[str, str, float]) -> tuple[subprocess.Popen[bytes], str]:
        """Start one Fortran integration chunk as a non-blocking subprocess."""
        fileroot, tag, _cost = chunk
        mod_dir = state["mod_dir"]
        datfil = os.path.join(mod_dir, "datfil")
        in_file = os.path.join(mod_dir, "infil", f"{fileroot}{tag}.in")
        log_file = os.path.join(datfil, f"{fileroot}{tag}.log")
        # Fortran output_setup opens streams with status="new": clear any stale
        # chunk files from a previous interrupted attempt.
        for kind in state["kinds"]:
            for suffix in ("", ".tmp"):
                p = os.path.join(datfil, f"{fileroot}{tag}_{kind}.dat{suffix}")
                if os.path.isfile(p):
                    os.remove(p)
        oc = os.path.join(datfil, f"{fileroot}{tag}.dat_orbclass.out")
        if os.path.isfile(oc):
            os.remove(oc)
        settings = self.config.settings
        env = os.environ.copy()
        # Prevent libgomp-linked Fortran chunk workers from pinning all 64
        # processes onto Core 0 (e.g. if OMP_PROC_BIND=TRUE was inherited) or
        # oversubscribing OpenMP threads inside each single-core chunk worker.
        env["OMP_PROC_BIND"] = "false"
        env["OMP_NUM_THREADS"] = "1"
        env.setdefault("GOMP_SPINCOUNT", "0")
        env.pop("OMP_PLACES", None)
        if settings.multiprocessing_settings.get("qgrid_light_only", False):
            env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
        integrator = str(settings.orblib_settings.get("integrator", "dop853")).strip().lower()
        if integrator != "dop853":
            env["DYNAMITE_INTEGRATOR"] = integrator
        with open(in_file, "rb") as fin, open(log_file, "wb") as fout:
            proc = subprocess.Popen(  # noqa: S603  # executable path from the config
                [state["exe"]],
                stdin=fin,
                stdout=fout,
                stderr=subprocess.STDOUT,
                cwd=mod_dir,
                env=env,
            )
        return proc, log_file

    def _make_failed_output(self, orb_done: bool = False) -> tuple[Any, ...]:  # noqa: FBT001, FBT002  # signature frozen
        now = str(np.datetime64("now", "ms"))
        if self.has_chi2_ext:
            return (orb_done, False, np.nan, np.nan, np.nan, np.nan, False, now)
        return (orb_done, False, np.nan, np.nan, np.nan, False, now)

    def run_iteration(self) -> Any:  # noqa: C901, PLR0912, PLR0915  # shortcut: orchestration loop, refactor after regression harness exists
        """Execute one iteration using the shared chunk pool + pipelined NNLS."""
        if self.do_dummy_run:
            return super().run_iteration(split_orblib_weights=True)

        self.par_generator.generate(current_models=self.all_models)
        self.all_models.save()
        if self.par_generator.status["stop"]:
            return self.par_generator.status

        n_resurrected = 0
        for i in range(len(self.all_models.table)):
            if _is_stranded_row(self.all_models.table, i):
                self.all_models.table[i]["directory"] = ""
                n_resurrected += 1
        if n_resurrected:
            self.logger.info(f"Resurrecting {n_resurrected} stranded model(s) for rebuild.")
            self.all_models.save()

        rows_to_do = np.where(self.all_models.table["directory"] == "")[0]
        self.logger.debug(f"rows_to_do: {rows_to_do}.")
        self.n_to_do = len(rows_to_do)
        if self.n_to_do == 0:
            self.all_models.save()
            self.logger.info("Iteration done, 0 model(s) calculated.")
            return self.par_generator.status

        rows_to_do_orblib = [i for i in rows_to_do if self.is_new_orblib(i)]
        rows_to_do_ml = [i for i in rows_to_do if i not in rows_to_do_orblib]
        self.assign_model_directories(rows_to_do_orblib, rows_to_do_ml)
        if self.has_chi2_ext:
            for row in self.all_models.get_chi2_ext_duplicates(rows_to_do_ml):
                rows_to_do_ml.remove(row)
        self.all_models.save()

        # Check chunking capability on the first new library; fall back cleanly
        # to SplitModelIterator if LegacyWeightSolver or pops prevent chunking.
        if rows_to_do_orblib:
            probe_mod = self.all_models.get_model_from_row(rows_to_do_orblib[0])
            probe_orb = dyn_orblib.LegacyOrbitLibrary(
                config=self.config,
                mod_dir=probe_mod.directory_noml,
                parset=probe_mod.parset,
            )
            if not probe_orb.can_chunk_orbits():
                self.logger.warning(
                    "PooledModelIterator: orbit library cannot be chunked; "
                    "falling back to SplitModelIterator for this iteration."
                )
                return self._run_split_after_assign(rows_to_do, rows_to_do_orblib, rows_to_do_ml)

        mp_set = self.config.settings.multiprocessing_settings
        total_cores = int(mp_set["total_cores"])
        orblib_workers = int(mp_set.get("orblib_workers") or total_cores)
        mkl_threads = int(mp_set.get("orblib_mkl_threads") or os.environ.get("MKL_NUM_THREADS", "1"))
        bzip2_threads = int(os.environ.get("DYNAMITE_BZIP2_THREADS", "8"))

        # Map each unique orblib directory -> model state and dependent rows
        row_order = list(rows_to_do_orblib) + list(rows_to_do_ml)
        row_to_idx = {r: idx for idx, r in enumerate(row_order)}

        t_iter0 = time.monotonic()
        row_timings = {}
        model_states = []  # ordered list of dicts for models needing integration
        dir_to_state = {}
        solve_queue = []  # rows ready for NNLS immediately
        claimed_orblibs = []  # states holding build claims for cleanup on abort

        defer_compress = bool(
            mp_set.get("defer_orblib_compress", False)
            or self.config.settings.orblib_settings.get("defer_orblib_compress", False)
        )
        keep_uncompressed = bool(
            mp_set.get("keep_uncompressed_orblib", False)
            or self.config.settings.orblib_settings.get("keep_uncompressed_orblib", False)
        )
        if keep_uncompressed:
            defer_compress = True

        # Phase 1a: setup directories and compute start_grid ICs in parallel across
        # models (fork-safe: runs before any ThreadPoolExecutor is created).
        ics_jobs = []
        seen_dirs = set()
        for row in rows_to_do_orblib:
            mod = self.all_models.get_model_from_row(row)
            mod.setup_directories()
            mod_dir = mod.directory_noml
            if mod_dir in seen_dirs:
                continue
            seen_dirs.add(mod_dir)
            if os.path.isfile(os.path.join(mod_dir, "datfil/tube_box_done")):
                continue
            b1 = os.path.join(mod_dir, "datfil/begin.dat")
            b2 = os.path.join(mod_dir, "datfil/beginbox.dat")
            have_ics = os.path.isfile(b1) and os.path.isfile(b2)
            # ICs depend on the potential: files from another parset in a reused directory are regenerated
            if (
                not have_ics
                or not dyn_orblib.LegacyOrbitLibrary(
                    config=self.config, mod_dir=mod_dir, parset=mod.parset
                ).ics_match_settings()
            ):
                ics_jobs.append((mod_dir, mod.parset))
        if len(ics_jobs) > 1 and mp_set.get("parallel_start_grid", True):
            n_ic_workers = min(len(ics_jobs), max(1, total_cores // 4), 8)
            ic_threads = max(1, min(8, total_cores // n_ic_workers))
            self.logger.info(
                f"PooledModelIterator: computing ICs for {len(ics_jobs)} model(s) "
                f"across {n_ic_workers} worker(s) ({ic_threads} OMP threads each)."
            )
            with _safe_mp_context().Pool(
                n_ic_workers,
                initializer=_init_omp_threads,
                initargs=(ic_threads,),
            ) as ic_pool:
                ic_pool.map(self._prepare_ics_only, ics_jobs)

        # Phase 1b (single-threaded): claim locks and write chunk .in files (fast!)
        tag_prefix = f"_p{os.getpid()}"
        for row in rows_to_do_orblib:
            mod = self.all_models.get_model_from_row(row)
            mod.setup_directories()
            mod_dir = mod.directory_noml
            if mod_dir in dir_to_state:
                dir_to_state[mod_dir]["rows"].append(row)
                continue
            orblib = dyn_orblib.LegacyOrbitLibrary(config=self.config, mod_dir=mod_dir, parset=mod.parset)
            try:
                plan = orblib.prepare_chunked_build(tag_prefix=tag_prefix)
            except Exception as exc:  # noqa: BLE001  # any task failure must not stop the pool
                self.logger.error(f"PooledModelIterator: prepare failed for {mod_dir}: {exc}")  # noqa: TRY400  # log format unchanged
                self.write_output_to_all_models_table([row], [self._make_failed_output(orb_done=False)])
                self.all_models.save()
                continue
            if plan["status"] == "reuse":
                self.logger.info(f"PooledModelIterator: reusing completed library {mod_dir}.")
                solve_queue.append(row)
                continue
            if plan["status"] == "claimed_elsewhere":
                orblib.wait_for_orblib_build()
                solve_queue.append(row)
                continue

            # Build per-model chunk queue: box chunks (LPT) then tube chunks (LPT)
            pending = []
            for fileroot in ("orblibbox", "orblib"):
                b_list = plan["family_bounds"][fileroot]
                c_list = plan["costs"][fileroot]
                items = [(fileroot, tag, cost) for (_, _, tag), cost in zip(b_list, c_list, strict=False)]
                items.sort(key=lambda x: -x[2])
                pending.extend(items)

            state: dict[str, Any] = {
                "mod_dir": mod_dir,
                "orblib": orblib,
                "exe": plan["exe"],
                "family_bounds": plan["family_bounds"],
                "kinds": plan["kinds"],
                "rows": [row],
                "pending": pending,
                "total_chunks": len(pending),
                "running_chunks": 0,
                "done_chunks": 0,
                "ig_ready": orblib_chunks.interpolgrid_ready(mod_dir),
                "failed": False,
                "finalized": False,
                "ic_end_s": time.monotonic() - t_iter0,
                "int_start_s": None,
                "int_end_s": None,
                "merge_end_s": None,
                "chunk_wall_sum_s": 0.0,
            }
            model_states.append(state)
            dir_to_state[mod_dir] = state
            claimed_orblibs.append(state)

        # Attach ML-only rows to their parent orblib (or queue right away)
        for row in rows_to_do_ml:
            mod = self.all_models.get_model_from_row(row)
            mod.setup_directories()
            mod_dir = mod.directory_noml
            if mod_dir in dir_to_state:
                dir_to_state[mod_dir]["rows"].append(row)
            else:
                solve_queue.append(row)

        self.logger.info(
            f"PooledModelIterator: {len(model_states)} library(ies) to "
            f"integrate ({sum(s['total_chunks'] for s in model_states)} "
            f"chunks), {len(solve_queue)} row(s) ready to solve immediately; "
            f"budget total_cores={total_cores}, orblib_workers={orblib_workers}, "
            f"ncpus_weights={self.ncpus_weights} x {mkl_threads} MKL threads."
        )

        # Phase 2: use forkserver/spawn so maxtasksperchild worker recycling
        # can never fork() from a multithreaded parent (ThreadPoolExecutor/MKL).
        active_chunks = {}  # Popen -> (state, chunk, log_file, t0)
        active_finalizes = {}  # Future -> state
        active_solves = {}  # AsyncResult -> row
        poll_dt = 0.5

        row_to_state = {}
        for state in model_states:
            state["remaining_rows"] = set(state["rows"])
            for r in state["rows"]:
                row_to_state[r] = state

        weight_pool = _safe_mp_context().Pool(
            self.ncpus_weights,
            initializer=_init_weight_worker,
            initargs=(mkl_threads,),
            maxtasksperchild=self.ncpus_weights_maxtasksperchild,
        )
        finalize_exec = ThreadPoolExecutor(max_workers=1)
        compress_exec = ThreadPoolExecutor(max_workers=2) if (defer_compress and not keep_uncompressed) else None
        active_compress = []
        try:
            while (
                any(not s["failed"] and not s["finalized"] for s in model_states)
                or active_chunks
                or active_finalizes
                or solve_queue
                or active_solves
            ):
                # 1. Harvest finished NNLS weight solves
                for ares in list(active_solves):
                    if ares.ready():
                        row = active_solves.pop(ares)
                        row_timings.setdefault(row, {})["nnls_end_s"] = time.monotonic() - t_iter0
                        try:
                            out = ares.get()
                        except Exception as exc:  # noqa: BLE001  # any task failure must not stop the pool
                            self.logger.error(f"PooledModelIterator: weight solve raised for row {row}: {exc}")  # noqa: TRY400  # log format unchanged
                            out = self._make_failed_output(orb_done=True)
                        self.write_output_to_all_models_table([row], [out])
                        self.all_models.save()
                        st = row_to_state.get(row)
                        if st is not None:
                            st["remaining_rows"].discard(row)
                            if not st["remaining_rows"] and compress_exec is not None:
                                active_compress.append(compress_exec.submit(st["orblib"].compress_deferred_files))

                # 2. Harvest finished finalize tasks (merge + compress + MGE)
                for fut in list(active_finalizes):
                    if fut.done():
                        state = active_finalizes.pop(fut)
                        state["finalized"] = True
                        state["merge_end_s"] = time.monotonic() - t_iter0
                        try:
                            fut.result()
                            for row in state["rows"]:
                                self.all_models.table["orblib_done"][row] = True
                                solve_queue.append(row)
                            self.all_models.save()
                        except Exception as exc:  # noqa: BLE001  # any task failure must not stop the pool
                            state["failed"] = True
                            self.logger.error(f"PooledModelIterator: finalize failed for {state['mod_dir']}: {exc}")  # noqa: TRY400  # log format unchanged
                            for row in state["rows"]:
                                self.write_output_to_all_models_table(
                                    [row],
                                    [self._make_failed_output(orb_done=False)],
                                )
                            self.all_models.save()

                # 3. Harvest finished Fortran integration chunks
                for proc in list(active_chunks):
                    rc = proc.poll()
                    if rc is None:
                        continue
                    state, chunk, log_file, t0 = active_chunks.pop(proc)
                    state["running_chunks"] -= 1
                    fileroot, tag, _ = chunk
                    if rc != 0:
                        if not state["failed"]:
                            state["failed"] = True
                            state["pending"].clear()
                            tail = ""
                            try:
                                with open(log_file, errors="replace") as lf:
                                    tail = lf.read()[-800:]
                            except OSError:
                                pass
                            self.logger.error(
                                f"PooledModelIterator: chunk {fileroot}{tag} "
                                f"in {state['mod_dir']} failed (rc={rc}).\n{tail}"
                            )
                            # terminate sibling chunks of this failed model
                            for other_p, (other_s, _, _, _) in list(active_chunks.items()):
                                if other_s is state:
                                    try:  # noqa: SIM105  # best-effort cleanup, as written
                                        other_p.terminate()
                                    except OSError:
                                        pass
                    else:
                        state["done_chunks"] += 1
                        state["chunk_wall_sum_s"] += time.monotonic() - t0
                        # Once any chunk finishes cleanly, unlock remaining
                        # chunks even for potentials that do not write interpolgrid.
                        state["ig_ready"] = True
                        self.logger.debug(
                            f"{state['mod_dir']}: {fileroot}{tag} done in "
                            f"{time.monotonic() - t0:.1f}s "
                            f"({state['done_chunks']}/{state['total_chunks']})."
                        )

                    # Clean up failed model once its running chunks have exited
                    if state["failed"] and state["running_chunks"] == 0 and not state["finalized"]:
                        state["finalized"] = True
                        state["orblib"].abort_chunked_build(state["family_bounds"])
                        for row in state["rows"]:
                            self.write_output_to_all_models_table(
                                [row],
                                [self._make_failed_output(orb_done=False)],
                            )
                        self.all_models.save()
                    elif (
                        not state["failed"]
                        and state["done_chunks"] == state["total_chunks"]
                        and state["running_chunks"] == 0
                        and not state["finalized"]
                        and state not in active_finalizes.values()
                    ):
                        state["int_end_s"] = time.monotonic() - t_iter0
                        fut = finalize_exec.submit(
                            state["orblib"].finalize_chunked_build,
                            state["family_bounds"],
                        )
                        active_finalizes[fut] = state

                # 4. Refresh interpolgrid readiness for gated models
                for state in model_states:
                    if (
                        not state["failed"]
                        and not state["ig_ready"]
                        and state["running_chunks"] > 0
                        and orblib_chunks.interpolgrid_ready(state["mod_dir"])
                    ):
                        state["ig_ready"] = True
                        self.logger.info(
                            f"PooledModelIterator: interpolgrid ready for "
                            f"{state['mod_dir']}; unlocking remaining "
                            f"{len(state['pending'])} chunk(s)."
                        )

                # 5. Launch ready NNLS solves up to ncpus_weights
                while solve_queue and len(active_solves) < self.ncpus_weights:
                    row = solve_queue.pop(0)
                    idx = row_to_idx[row]
                    ares = weight_pool.apply_async(self._solve_weights_only, ((idx, row),))
                    active_solves[ares] = row
                    row_timings.setdefault(row, {})["nnls_start_s"] = time.monotonic() - t_iter0

                # 6. Launch integration chunks within core budget (model-grouped LPT)
                used_solves = len(active_solves) * mkl_threads
                fin_cores = 2 if defer_compress else min(bzip2_threads, total_cores)
                used_fin = len(active_finalizes) * fin_cores
                avail_slots = min(
                    orblib_workers,
                    max(0, total_cores - used_solves - used_fin),
                )
                # Ensure forward progress if no solves/finalizes are running
                if len(active_solves) == 0 and len(active_finalizes) == 0:
                    avail_slots = max(1, min(orblib_workers, total_cores))

                launched = True
                while launched and len(active_chunks) < avail_slots:
                    launched = False
                    for state in model_states:
                        if state["failed"] or not state["pending"]:
                            continue
                        if not state["ig_ready"] and state["running_chunks"] >= 1:
                            # wait for this model's 1st chunk to finish interpolgrid
                            continue
                        chunk = state["pending"].pop(0)
                        proc, log_file = self._spawn_chunk(state, chunk)
                        if state["int_start_s"] is None:
                            state["int_start_s"] = time.monotonic() - t_iter0
                        state["running_chunks"] += 1
                        active_chunks[proc] = (state, chunk, log_file, time.monotonic())
                        launched = True
                        break  # restart at model_states[0] for strict model-grouping

                if active_chunks or active_finalizes or active_solves:
                    time.sleep(poll_dt)
        finally:
            for proc in list(active_chunks):
                try:  # noqa: SIM105  # best-effort cleanup, as written
                    proc.terminate()
                except OSError:  # noqa: PERF203  # per-item cleanup
                    pass
            for proc in list(active_chunks):
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001, PERF203  # any task failure must not stop the pool; per-item cleanup
                    try:  # noqa: SIM105  # best-effort cleanup, as written
                        proc.kill()
                    except OSError:
                        pass
            for state in claimed_orblibs:
                if not state["finalized"]:
                    state["orblib"].release_orblib_build_claim()
            finalize_exec.shutdown(wait=True)
            weight_pool.close()
            weight_pool.join()
            if compress_exec is not None:
                for fut in active_compress:
                    try:
                        fut.result()
                    except Exception as exc:  # noqa: BLE001, PERF203  # any task failure must not stop the pool; per-item cleanup
                        self.logger.warning(f"Deferred compression error: {exc}")
                compress_exec.shutdown(wait=True)

        # Persist measured per-model timing telemetry for accurate diagnostics
        try:
            out_dir = self.config.settings.io_settings["output_directory"]
            it_id = int(self.all_models.table["which_iter"][rows_to_do[0]]) if len(rows_to_do) else 0
            records = []
            for row in rows_to_do:
                st = row_to_state.get(row)
                rt = row_timings.get(row, {})
                records.append(
                    {
                        "row": int(row),
                        "mod_dir": st["mod_dir"] if st is not None else "",
                        "ic_end_s": st["ic_end_s"] if st is not None else None,
                        "int_start_s": st["int_start_s"] if st is not None else None,
                        "int_end_s": st["int_end_s"] if st is not None else None,
                        "merge_end_s": st["merge_end_s"] if st is not None else None,
                        "nnls_start_s": rt.get("nnls_start_s"),
                        "nnls_end_s": rt.get("nnls_end_s"),
                        "chunk_wall_sum_s": st["chunk_wall_sum_s"] if st is not None else None,
                        "n_chunks": st["total_chunks"] if st is not None else 0,
                        "failed": bool(st["failed"]) if st is not None else False,
                    }
                )
            tpath = os.path.join(out_dir, f"pool_timings_iter{it_id}.json")
            with open(tpath, "w") as tf:
                json.dump(
                    {
                        "iteration": it_id,
                        "total_wall_s": time.monotonic() - t_iter0,
                        "models": records,
                    },
                    tf,
                    indent=2,
                )
        except Exception as exc:  # noqa: BLE001  # any task failure must not stop the pool
            self.logger.warning(f"Failed to write pool_timings json: {exc}")

        # Phase 3: optional external chi2
        if self.has_chi2_ext:
            do_orblib, do_weights, do_chi2_ext = False, False, True
            input_list = [(*i, do_orblib, do_weights, do_chi2_ext) for i in enumerate(rows_to_do)]
            with _safe_mp_context().Pool(self.ncpus_ext) as p:
                output = pool_map(p, self.create_and_run_model, input_list, logger=self.logger, phase="chi2_ext")
            self.write_output_to_all_models_table(rows_to_do, output)

        self.all_models.save()
        self.logger.info(f"Iteration done, {self.n_to_do} model(s) calculated.")
        return self.par_generator.status

    def _run_split_after_assign(
        self, rows_to_do: list[int], rows_to_do_orblib: list[int], rows_to_do_ml: list[int]
    ) -> Any:
        """Fallback path when chunking is disabled (e.g. LegacyWeightSolver)."""
        if rows_to_do_orblib:
            input_orblib = [(*i, True, False, False) for i in enumerate(rows_to_do_orblib)]
            with _safe_mp_context().Pool(self.ncpus) as p:
                output = pool_map(p, self.create_and_run_model, input_orblib, logger=self.logger, phase="orblib")
            self.write_output_to_all_models_table(rows_to_do_orblib, output)
            self.all_models.save()
        if rows_to_do_orblib or rows_to_do_ml:
            input_ml = [(*i, False, True, False) for i in enumerate(rows_to_do_orblib + rows_to_do_ml)]
            with _safe_mp_context().Pool(
                self.ncpus_weights,
                maxtasksperchild=self.ncpus_weights_maxtasksperchild,
            ) as p:
                output = pool_map(p, self.create_and_run_model, input_ml, logger=self.logger, phase="weights")
            self.write_output_to_all_models_table(rows_to_do_orblib + rows_to_do_ml, output)
        if self.has_chi2_ext:
            input_ext = [(*i, False, False, True) for i in enumerate(rows_to_do)]
            with _safe_mp_context().Pool(self.ncpus_ext) as p:
                output = pool_map(p, self.create_and_run_model, input_ext, logger=self.logger, phase="chi2_ext")
            self.write_output_to_all_models_table(rows_to_do, output)
        self.all_models.save()
        self.logger.info(f"Iteration done, {self.n_to_do} model(s) calculated.")
        return self.par_generator.status

# end
