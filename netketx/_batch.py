"""Evaluation of functions on many configurations, in chunks and on all devices."""

import jax
from netket.jax import apply_chunked
from netket.jax.sharding import sharding_decorator


def in_chunks(f, batched, chunk_size=None):
    """Apply a function of many configurations to chunks of them.

    Every device works through its own samples in chunks of ``chunk_size``. ``apply_chunked`` alone
    would cut the global array, and then every device computes every chunk.

    Args:
        f: a function that treats every configuration alone. It must not close over arrays.
        batched: for every argument, whether it has a leading axis of samples.
        chunk_size: number of samples per device evaluated at once, or None for all of them.
    """
    axes = tuple(0 if b else None for b in batched)
    chunked = apply_chunked(f, in_axes=axes, chunk_size=chunk_size)
    # The other arguments are the same on all devices, but what a scan makes of them is not.
    shared = tuple(not b for b in batched)
    return sharding_decorator(chunked, tuple(batched), pvary_args_tree=shared)


def map_samples(f, batched, chunk_size=None):
    """``in_chunks`` for a function of one configuration."""
    axes = tuple(0 if b else None for b in batched)
    return in_chunks(jax.vmap(f, axes), batched, chunk_size)
