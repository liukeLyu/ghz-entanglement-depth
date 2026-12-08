"""Load the Big cats pickles without executing arbitrary code.

Only numpy reconstruction helpers are allowed; mthree's ProbDistribution (a dict subclass) is replaced by a
plain-dict stub. Any other global raises.
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np


class _ProbStub(dict):
    """Stand-in for mthree.classes.ProbDistribution (a dict of bitstring -> probability)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        if args and isinstance(args[0], dict):
            self.update(args[0])

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.meta = state


_ALLOWED: dict[tuple[str, str], Any] = {
    ("numpy._core.multiarray", "scalar"): None,
    ("numpy.core.multiarray", "scalar"): None,
    ("numpy", "dtype"): np.dtype,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy.core.multiarray", "_reconstruct"): None,
    ("numpy._core.multiarray", "_reconstruct"): None,
    ("mthree.classes", "ProbDistribution"): _ProbStub,
}


class SafeUnpickler(pickle.Unpickler):
    """Unpickler that resolves only the globals in ``_ALLOWED``."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        obj = _ALLOWED[(module, name)]
        if obj is None:
            import numpy._core.multiarray as ma  # numpy >= 2

            obj = getattr(ma, name)
        return obj


def load(path: str) -> Any:
    """Unpickle `path` with ``SafeUnpickler``."""
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()
