"""Implementations of the contractions of one row of a PEPS.

An implementation is a module with the functions of ``einsum`` and with ``available(chi, D, dtype)``.
"""

import jax
import jax.numpy as jnp

from . import einsum, triton

#: In the order of preference.
IMPLEMENTATIONS = {"triton": triton, "einsum": einsum}


def choose(impl, chi, D, dtype):
    """The module for ``impl``; ``"auto"`` is the first one that is available."""
    if impl == "auto":
        return next(m for m in IMPLEMENTATIONS.values() if m.available(chi, D, dtype))
    if impl not in IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation {impl!r}: use auto, {', '.join(IMPLEMENTATIONS)}."
        )
    if not IMPLEMENTATIONS[impl].available(chi, D, dtype):
        raise ValueError(
            f"The {impl} kernels do not cover D={D}, chi={chi}, {jnp.dtype(dtype).name} on "
            f"{jax.default_backend()}."
        )
    return IMPLEMENTATIONS[impl]
