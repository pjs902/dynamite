import os as _os

# Guard OpenMP defaults BEFORE importing submodules: adelie/__init__.py calls
# os.environ.setdefault("OMP_PROC_BIND", "TRUE"), which pins multi-process
# libgomp workers (e.g. PooledModelIterator's orblib_new_mirror chunks) onto Core 0.
_os.environ.setdefault("OMP_PROC_BIND", "false")
_os.environ.setdefault("GOMP_SPINCOUNT", "0")

from dynamite import analysis, coloring, constants, data, mges, orblib, physical_system, populations, weight_solvers, parameter_space, model, config_reader, model_iterator, kinematics, plotter, myrand  # noqa: E402
from dynamite._version import __version__  # noqa: E402
