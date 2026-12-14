"""Layers of a deep entangled plaquette state.

The first layer reads a configuration and gives every plaquette a feature
vector. Middle layers contract the feature vectors of each plaquette of the
previous layer with a tensor, and the final layer reduces them to a number.
"""

from collections.abc import Sequence
from math import prod

import jax.numpy as jnp
from flax import linen as nn
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import Array, DType, NNInitFunc

from ._plaquette import (
    combine,
    digit_weights,
    feature_patches,
    kron_rows,
    plaquette_index,
    plaquette_sites,
    select,
)
from .utils import local_indices


class _EPSFirstLayer(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim_out: int
    """Number of output features."""
    filter_shape: Sequence[int]
    """Size of the EntanglePlaquette kernel."""
    window_strides: Sequence[int] = 1
    """Stride of the EntanglePlaquettes."""
    padding: str | Sequence[tuple[int, int]] = "VALID"
    """Padding mode for the EntanglePlaquettes."""
    lhs_dilation: Sequence[int] | None = None
    """Dilation rate for input of the EntanglePlaquettes."""
    rhs_dilation: Sequence[int] | None = None
    """Dilation rate for kernel of the EntanglePlaquettes."""
    param_dtype: DType = jnp.float64
    """Data type of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the EntanglePlaquette kernel."""

    shared_weights = False
    """Whether all plaquettes share one tensor (a regular convolution) or each
    has its own (a "locally connected layer")."""

    @nn.compact
    def __call__(self, x: Array):
        d = self.hilbert.local_size
        sites = plaquette_sites(self, self.hilbert.size)
        plaquettes = sites.shape[: len(self.filter_shape)]
        size = prod(self.filter_shape)

        shape = (d**size, self.bond_dim_out)
        if not self.shared_weights:
            shape = (*plaquettes, *shape)
        tensors = (
            self.param("EPS_first", self.kernel_init, shape, self.param_dtype) + 1
        ).reshape(-1, *shape[-2:])

        labels, _ = local_indices(self.hilbert, x)
        index = plaquette_index(
            labels, sites.reshape(-1, size), digit_weights(d, self.filter_shape)
        )
        out = select(tensors, index)
        return out.reshape(-1, *plaquettes, self.bond_dim_out)


class EPSFirstLayer(_EPSFirstLayer):
    """First layer with one tensor per plaquette."""


class EPSSharedFirstLayer(_EPSFirstLayer):
    """First layer with one tensor shared by all plaquettes."""

    shared_weights = True


def _contract_patches(module, name, inputs, out_shape):
    """Contract each plaquette of ``inputs`` with the layer tensor ``name``.

    ``inputs`` is [batch, *lattice, features] and the tensor of a plaquette
    has shape ``out_shape + (features**k,)``, its last axis indexed by the
    Kronecker product of the k feature vectors of the plaquette. Returns the
    plaquette shape and [batch, plaquettes, *out_shape].

    The product is never built in full: the first and the second half of the
    feature vectors are multiplied out separately and the tensor is contracted
    between them as a bilinear form. Forward and reverse mode then work on
    arrays of size features**(k/2) per sample instead of features**k.
    """
    sites = plaquette_sites(module, inputs.shape[1:-1])
    plaquettes = sites.shape[: len(module.filter_shape)]
    size = prod(module.filter_shape)
    patches = feature_patches(inputs, sites.reshape(-1, size))
    left, right = (
        kron_rows(patches[..., : size // 2, :]),
        kron_rows(patches[..., size // 2 :, :]),
    )

    split = (*out_shape, left.shape[-1], right.shape[-1])
    shape = (*out_shape, left.shape[-1] * right.shape[-1])
    if module.shared_weights:
        subscripts = "bpl,...lr,bpr->bp..."
    else:
        subscripts = "bpl,p...lr,bpr->bp..."
        shape, split = (*plaquettes, *shape), (-1, *split)
    tensors = module.param(name, module.kernel_init, shape, module.param_dtype) + 1
    out = jnp.einsum(
        subscripts, left, tensors.reshape(split), right, optimize="optimal"
    )
    return plaquettes, out


class _EPSMiddleLayer(nn.Module):
    bond_dim_out: int
    """Number of output features."""
    filter_shape: Sequence[int]
    """Size of the EntanglePlaquette kernel."""
    window_strides: Sequence[int] = 1
    """Stride of the EntanglePlaquettes."""
    padding: str | Sequence[tuple[int, int]] = "VALID"
    """Padding mode for the EntanglePlaquettes."""
    lhs_dilation: Sequence[int] | None = None
    """Dilation rate for input of the EntanglePlaquettes."""
    rhs_dilation: Sequence[int] | None = None
    """Dilation rate for kernel of the EntanglePlaquettes."""
    param_dtype: DType = jnp.float64
    """Data type of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the EntanglePlaquettes."""

    shared_weights = False
    """Whether all plaquettes share one tensor (a regular convolution) or each
    has its own (a "locally connected layer")."""

    @nn.compact
    def __call__(self, inputs: Array):
        plaquettes, out = _contract_patches(
            self, "EPS_middle", inputs, (self.bond_dim_out,)
        )
        return out.reshape(-1, *plaquettes, self.bond_dim_out)


class EPSMiddleLayer(_EPSMiddleLayer):
    """Middle layer with one tensor per plaquette."""


class EPSSharedMiddleLayer(_EPSMiddleLayer):
    """Middle layer with one tensor shared by all plaquettes."""

    shared_weights = True


class _EPSFinalLayer(nn.Module):
    filter_shape: Sequence[int]
    """EntanglePlaquettes size."""
    window_strides: Sequence[int] = 1
    """Stride of the EntanglePlaquettes."""
    padding: str | Sequence[tuple[int, int]] = "VALID"
    """Padding mode for the EntanglePlaquettes."""
    lhs_dilation: Sequence[int] | None = None
    """Input dilation rate for EntanglePlaquettes."""
    rhs_dilation: Sequence[int] | None = None
    """Kernel dilation rate for EntanglePlaquettes."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    shared_weights = False
    """Whether all plaquettes share one tensor (a regular convolution) or each
    has its own (a "locally connected layer")."""

    @nn.compact
    def __call__(self, inputs: Array):
        _, ψs = _contract_patches(self, "EPS_final", inputs, ())
        return combine(ψs, self.log_mode)


class EPSFinalLayer(_EPSFinalLayer):
    """Final layer with one tensor per plaquette."""


class EPSSharedFinalLayer(_EPSFinalLayer):
    """Final layer with one tensor shared by all plaquettes."""

    shared_weights = True
