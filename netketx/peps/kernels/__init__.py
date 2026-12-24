"""Implementations of the contractions of one row of a PEPS.

An implementation is a module with the functions of ``einsum`` and with ``available(chi, D, dtype)``.
"""

import jax
import jax.numpy as jnp

from . import einsum, layers_einsum, layers_triton, triton

#: In the order of preference.
IMPLEMENTATIONS = {"triton": triton, "einsum": einsum}
#: The same for one layer in a stack of three, with the functions of ``layers_einsum``. Their ``available``
#: also takes ``legs``, the number of states of the largest physical leg. The half precision of the
#: Triton kernels does not suffice for every state, so they come second.
LAYERS = {"einsum": layers_einsum, "triton": layers_triton}


def choose(impl, chi, D, dtype, implementations=IMPLEMENTATIONS, **sizes):
    """The module for ``impl``; ``"auto"`` is the first one that is available for these ``sizes``."""
    if impl == "auto":
        modules = implementations.values()
        return next(m for m in modules if m.available(chi, D, dtype, **sizes))
    if impl not in implementations:
        raise ValueError(
            f"Unknown implementation {impl!r}: use auto, {', '.join(implementations)}."
        )
    if not implementations[impl].available(chi, D, dtype, **sizes):
        raise ValueError(
            f"The {impl} kernels do not cover {dict(D=D, chi=chi, **sizes)}, "
            f"{jnp.dtype(dtype).name} on {jax.default_backend()}."
        )
    return implementations[impl]
