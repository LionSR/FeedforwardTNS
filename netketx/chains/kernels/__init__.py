"""Implementations of the contractions of a product of chains.

An implementation is a module with the functions of ``einsum``, including ``available(D, dtype, closed)``.
``diagonal`` is not one of them: it is another product of chains, see there.
"""

import jax

from . import diagonal, einsum, triton

#: In the order of preference.
IMPLEMENTATIONS = {"triton": triton, "einsum": einsum}


def choose(impl, D, dtype, closed):
    """The module for ``impl``; ``"auto"`` is the first one that is available."""
    case = D, dtype, closed
    if impl == "auto":
        return next(m for m in IMPLEMENTATIONS.values() if m.available(*case))
    if impl not in IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown implementation {impl!r}: use auto, {', '.join(IMPLEMENTATIONS)}."
        )
    if not IMPLEMENTATIONS[impl].available(*case):
        raise ValueError(
            f"The {impl} kernels do not cover {'closed' if closed else 'open'} chains with "
            f"D={D} in {dtype} on {jax.default_backend()}."
        )
    return IMPLEMENTATIONS[impl]
