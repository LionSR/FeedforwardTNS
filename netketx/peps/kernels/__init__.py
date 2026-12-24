"""Implementations of the contractions of one row of a PEPS.

An implementation is a module with the functions of ``einsum`` and with ``available(chi, D, dtype)``.
"""

import jax
import jax.numpy as jnp

from . import einsum, layers_einsum, layers_triton, triton

#: In the order of preference.
IMPLEMENTATIONS = {"triton": triton, "einsum": einsum}
#: The same for one layer in a stack of three, with the functions of ``layers_einsum``.
LAYERS = {"triton": layers_triton, "einsum": layers_einsum}


def choose(impl, chi, D, dtype, implementations=IMPLEMENTATIONS):
    """The module for ``impl``; ``"auto"`` is the first one that is available."""
    if impl == "auto":
        return next(m for m in implementations.values() if m.available(chi, D, dtype))
    if impl not in implementations:
        raise ValueError(
            f"Unknown implementation {impl!r}: use auto, {', '.join(implementations)}."
        )
    if not implementations[impl].available(chi, D, dtype):
        raise ValueError(
            f"The {impl} kernels do not cover D={D}, chi={chi}, {jnp.dtype(dtype).name} on "
            f"{jax.default_backend()}."
        )
    return implementations[impl]
