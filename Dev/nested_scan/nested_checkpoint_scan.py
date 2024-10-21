# Copyright 2022 Google LLC.
# SPDX-License-Identifier: Apache-2.0
from math import prod
from collections.abc import Callable, Sequence

from typing import TypeVar

# from typing import ScanFn

import jax
import jax.numpy as jnp


Carry = TypeVar("Carry")
Input = TypeVar("Input")
Output = TypeVar("Output")
Func = TypeVar("Func", bound=Callable)


def nested_checkpoint_scan(
    f: Callable[[Carry, Input], tuple[Carry, Output]],
    init: Carry,
    xs: Input,
    length: int | None = None,
    *,
    nested_lengths: Sequence[int],
    # scan_fn: typing.ScanFn = jax.lax.scan,
    # scan_fn: ScanFn = jax.lax.scan,
    scan_fn=jax.lax.scan,
    checkpoint_fn: Callable[[Func], Func] = jax.checkpoint,
    reverse: bool = False,
) -> tuple[Carry, Output]:
    """A version of lax.scan that supports recursive gradient checkpointing.

    The interface of `nested_checkpoint_scan` exactly matches lax.scan, except for
    the required `nested_lengths` argument.

    The key feature of `nested_checkpoint_scan` is that gradient calculations
    require O(max(nested_lengths)) memory, vs O(prod(nested_lengths)) for unnested
    scans, which it achieves by re-evaluating the forward pass
    `len(nested_lengths) - 1` times.

    `nested_checkpoint_scan` reduces to `lax.scan` when `nested_lengths` has a
    single element.

    Args:
      f: function to scan over.
      init: initial value.
      xs: scanned over values.
      length: leading length of all dimensions
      nested_lengths: required list of lengths to scan over for each level of
        checkpointing. The product of nested_lengths must match length (if
        provided) and the size of the leading axis for all arrays in ``xs``.
      scan_fn: function matching the API of lax.scan
      checkpoint_fn: function matching the API of jax.checkpoint.

    Returns:
      Carry and output values.
    """
    if length is not None and length != prod(nested_lengths):
        raise ValueError(f"inconsistent {length=} and {nested_lengths=}")

    def nested_reshape(x):
        x = jnp.asarray(x)
        new_shape = tuple(nested_lengths) + x.shape[1:]
        return x.reshape(new_shape)

    sub_xs = jax.tree_util.tree_map(nested_reshape, xs)
    return _inner_nested_scan(f, init, sub_xs, nested_lengths, scan_fn, checkpoint_fn, reverse=reverse)


def _inner_nested_scan(f, init, xs, lengths, scan_fn, checkpoint_fn, reverse=False):
    """Recursively applied scan function."""
    if len(lengths) == 1:
        return scan_fn(f, init, xs, lengths[0])

    @checkpoint_fn
    def sub_scans(carry, xs):
        return _inner_nested_scan(f, carry, xs, lengths[1:], scan_fn, checkpoint_fn, reverse=reverse)

    carry, out = scan_fn(sub_scans, init, xs, lengths[0])
    stacked_out = jax.tree_util.tree_map(jnp.concatenate, out)
    return carry, stacked_out
