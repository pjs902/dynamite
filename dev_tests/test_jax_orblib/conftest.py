# conftest.py — numpy 2.x compatibility shim for astropy <7.x builds
# that reference the removed np.in1d at module load time.
import numpy as np
if not hasattr(np, 'in1d'):
    np.in1d = np.isin

# Stub out optional heavy dependencies that are not required by jax_orblib tests.
# dynamite/__init__.py imports coloring which requires pymc, vorbin, powerbin, cmasher;
# stub them so the package initialises without the full optional dependency stack.
import sys, types

class _StubModule(types.ModuleType):
    """A module stub that returns a harmless sentinel for any attribute access."""
    def __init__(self, name):
        super().__init__(name)
        self.__file__ = f'<stub:{name}>'
        self.__spec__ = None
        self.__loader__ = None
        self.__package__ = name.split('.')[0]
        self.__path__ = []

    def __getattr__(self, attr):
        # Return a callable stub for classes/functions imported from this module
        class _Sentinel:
            def __init__(self, *a, **kw): pass
            def __call__(self, *a, **kw): return None
        _Sentinel.__name__ = attr
        return _Sentinel

for _mod_name in ('pymc', 'pymc.math', 'aesara', 'aesara.tensor',
                  'cmasher', 'vorbin', 'vorbin.voronoi_2d_binning', 'powerbin'):
    if _mod_name not in sys.modules:
        sys.modules[_mod_name] = _StubModule(_mod_name)
