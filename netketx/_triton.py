"""The call of a Triton kernel from JAX, shared by the kernels of ``peps`` and ``chains``."""

import jax

try:
    import jax_triton
except ImportError:
    jax_triton = None


def triton_call(kernel, arguments, out, grid, warps, **constants):
    """``jax_triton.triton_call`` that also works inside ``jax.shard_map``.

    Args:
        out: a ``jax.ShapeDtypeStruct``, or a tuple of them for several results.
    """
    result = jax_triton.triton_call(
        *arguments, kernel=kernel, out_type=out, grid=grid, num_warps=warps, **constants
    )
    # Inside ``shard_map`` the result varies over the devices as the arguments do.
    axes = frozenset().union(
        *(jax.typeof(v).manual_axis_type.varying for v in arguments)
    )
    if not axes:
        return result
    return jax.tree.map(lambda a: jax.lax.pcast(a, tuple(axes), to="varying"), result)
