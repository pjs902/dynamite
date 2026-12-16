"""Array-shape annotation names that import with or without jaxtyping.

The production environments do not ship jaxtyping, and the solver must not
gain a hard dependency for annotations. With jaxtyping installed (the lint
and test environment) these are the real jaxtyping types, and
dev_tests/test_array_contracts.py checks them with beartype at pytest time.
Without it they reduce to the bare array type, so annotations stay inert and
nothing is checked at run time in production.
"""

from typing import TYPE_CHECKING

__all__ = ["Bool", "Float", "Int", "Shaped"]

if TYPE_CHECKING:
    from jaxtyping import Bool, Float, Int, Shaped
else:
    try:
        from jaxtyping import Bool, Float, Int, Shaped
    except ImportError:  # shortcut: inert fallback, no shape checks; install jaxtyping to get them

        class _Inert:
            def __class_getitem__(cls, item: tuple) -> type:
                return item[0]

        Bool = Float = Int = Shaped = _Inert
