"""Plaquette geometry shared by the EPS and EPDO models.

Which sites enter which plaquette depends only on the hyperparameters, so it
is worked out once with NumPy while tracing. A forward pass is then a gather
with constant indices: no integer convolution runs on the device.

The geometry follows ``jax.lax.conv_general_dilated`` (strides, padding, input
and kernel dilation), plus ``"CIRCULAR"`` padding as in ``flax.linen.Conv``.
"""

from collections.abc import Sequence
from math import prod

import jax.numpy as jnp
import numpy as np
from jax import lax

from ._base import TensorLayer, option


class PlaquetteLayer(TensorLayer):
    """A layer that reads its input plaquette by plaquette, like a convolution.

    Subclasses have a field ``filter_shape``, the shape of a plaquette.
    """

    window_strides: int | Sequence[int] = option(1)
    """The distance between neighboring plaquettes."""
    padding: str | Sequence[tuple[int, int]] = option("VALID")
    """The padding of the input, as in ``flax.linen.Conv``."""
    lhs_dilation: Sequence[int] | None = option(None)
    """The dilation of the input."""
    rhs_dilation: Sequence[int] | None = option(None)
    """The dilation of the plaquettes."""


def maybe_broadcast(x: int | Sequence[int] | None, filter_shape) -> tuple[int, ...]:
    """One value per filter axis; None means 1, as in ``lax.conv_general_dilated``."""
    match x:
        case None:
            return (1,) * len(filter_shape)
        case int():
            return (x,) * len(filter_shape)
        case _:
            return tuple(x)


def lattice_shape(sites, rank):
    """Side lengths of the hypercubic lattice with ``sites`` sites."""
    side = round(sites ** (1 / rank))
    if side**rank != sites:
        raise ValueError(f"{sites} sites do not form a {rank}-dimensional cube.")
    return (side,) * rank


def plaquette_sites(module, shape):
    """Flat site index of every entry of every plaquette of ``module``.

    ``module`` carries the convolution hyperparameters (``filter_shape``,
    ``window_strides``, ``padding``, ``lhs_dilation``, ``rhs_dilation``) and
    ``shape`` is the shape of the lattice, or its number of sites when it is
    hypercubic. Returns an integer array ``[*plaquettes, *filter_shape]``.
    Entries that fall on padding or between dilated inputs are -1: they read
    as zero.
    """
    if isinstance(module.filter_shape, int):
        raise TypeError(
            "Expected filter_shape to be a tuple/list of integers (eg.: [3, 3]) "
            f"but got {module.filter_shape}."
        )
    filter_shape = tuple(module.filter_shape)
    rank = len(filter_shape)
    if isinstance(shape, int):
        shape = lattice_shape(shape, rank)
    strides = maybe_broadcast(module.window_strides, filter_shape)
    lhs_dilation = maybe_broadcast(module.lhs_dilation, filter_shape)
    rhs_dilation = maybe_broadcast(module.rhs_dilation, filter_shape)
    span = [(k - 1) * r + 1 for k, r in zip(filter_shape, rhs_dilation)]
    padding = module.padding

    sites = np.arange(prod(shape)).reshape(shape)
    if isinstance(padding, str) and padding.upper() == "CIRCULAR":
        sites = np.pad(sites, [((k - 1) // 2, k // 2) for k in span], mode="wrap")
        padding = "VALID"

    dilated = np.full([(n - 1) * r + 1 for n, r in zip(sites.shape, lhs_dilation)], -1)
    dilated[tuple(slice(None, None, r) for r in lhs_dilation)] = sites

    if isinstance(padding, str):
        padding = lax.padtype_to_pads(dilated.shape, span, strides, padding.upper())
    elif isinstance(padding, int):
        padding = [(padding, padding)] * rank
    else:
        padding = [(p, p) if isinstance(p, int) else tuple(p) for p in padding]
    padded = np.pad(dilated, padding, constant_values=-1)

    index = []
    for axis, (n, k, r, s) in enumerate(
        zip(padded.shape, filter_shape, rhs_dilation, strides)
    ):
        start = np.arange((n - span[axis]) // s + 1) * s
        offsets = np.arange(k) * r
        # Plaquette positions on the leading axes, filter entries after them.
        shape = [1] * (2 * rank)
        shape[axis], shape[rank + axis] = len(start), k
        index.append((start[:, None] + offsets).reshape(shape))
    return padded[tuple(index)]


def gather_sites(values, sites):
    """Pick ``values[:, site]`` for every entry of ``sites``, zero where it is -1.

    Shapes: values [batch, n, ...] -> [batch, *sites.shape, ...].
    """
    picked = values[:, np.maximum(sites, 0)]
    if (sites >= 0).all():
        return picked
    mask = (sites >= 0).reshape(sites.shape + (1,) * (values.ndim - 2))
    return jnp.where(mask, picked, 0)


def plaquette_index(labels, sites, weights):
    """Number each plaquette configuration: sum_k weights[k] * labels[sites[p, k]].

    Shapes: labels [batch, n], sites [plaquettes, k], weights [k]; the result
    is [batch, plaquettes]. Labels are often int8, too narrow for the result.
    """
    picked = gather_sites(labels, sites).astype(jnp.int32)
    return (picked * jnp.asarray(weights, jnp.int32)).sum(axis=-1)


def digit_weights(base, filter_shape, order="C"):
    """Place values that read a plaquette as a number in ``base``.

    The first filter entry is the most significant digit; ``order`` says
    whether the entries are counted row-major ("C") or column-major ("F").
    The result is aligned with the row-major flattening of the filter.
    """
    weights = base ** np.arange(prod(filter_shape))[::-1]
    return weights.reshape(filter_shape, order=order).reshape(-1)


def select(tensors, index):
    """Pick one entry per plaquette.

    ``tensors`` is [plaquettes, configurations, ...], or [1, configurations,
    ...] when the plaquettes share one tensor; ``index`` is [batch,
    plaquettes]. Returns [batch, plaquettes, ...].
    """
    if tensors.shape[0] == 1:
        return tensors[0][index]
    return tensors[np.arange(index.shape[1]), index]


def combine(values, log):
    """Product over the plaquette axis, or the sum of complex logarithms."""
    if log:
        return jnp.log(values.astype(jnp.result_type(values, 1j))).sum(axis=-1)
    return values.prod(axis=-1)


def feature_patches(inputs, sites):
    """Feature vectors of every plaquette: [batch, *lattice, c] -> [batch, p, k, c].

    The entries of a plaquette are laid out feature-major and read back
    entry-major, which mixes entries and features when both number more than
    one. Stored parameters were trained with this layout, so it is kept.
    """
    batch, features = inputs.shape[0], inputs.shape[-1]
    picked = gather_sites(inputs.reshape(batch, -1, features), sites)
    return picked.swapaxes(-1, -2).reshape(picked.shape)


def kron_rows(vectors):
    """Kronecker product of the rows: [..., k, c] -> [..., c**k]."""
    if vectors.shape[-2] == 0:
        return jnp.ones((*vectors.shape[:-2], 1), vectors.dtype)
    out = vectors[..., -1, :]
    # Prepend one factor at a time, so the long axis stays the inner one.
    for i in reversed(range(vectors.shape[-2] - 1)):
        out = vectors[..., i, :, None] * out[..., None, :]
        out = out.reshape(*out.shape[:-2], -1)
    return out
