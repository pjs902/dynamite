"""Vulture whitelist for our code (dev_tests/test_lint_ours.py).

Every name here is used in a way vulture cannot see; the reason is on its line.
"""

pytestmark  # pytest reads the module-level marker by name (dev_tests/test_orblib_io_speedups.py)
__class_getitem__  # called by the interpreter for _Inert[...] (dynamite/_array_types.py fallback)
PooledModelIterator  # dispatched by name: globals()[multiprocessing_settings['modeliterator']] in model_iterator.py
