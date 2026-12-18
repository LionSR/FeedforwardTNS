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


class EPSFirstLayer(nn.Module):
    """One feature vector per plaquette of the configuration."""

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

    @nn.compact
    def __call__(self, x: Array):
        d = self.hilbert.local_size
        sites = plaquette_sites(self, self.hilbert.size)
        plaquettes = sites.shape[: len(self.filter_shape)]
        size = prod(self.filter_shape)

        shape = (*plaquettes, d**size, self.bond_dim_out)
        tensors = (
            self.param("EPS_first", self.kernel_init, shape, self.param_dtype) + 1
        ).reshape(-1, *shape[-2:])

        labels, _ = local_indices(self.hilbert, x)
        index = plaquette_index(
            labels, sites.reshape(-1, size), digit_weights(d, self.filter_shape)
        )
        out = select(tensors, index)
        return out.reshape(-1, *plaquettes, self.bond_dim_out)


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

    shape = (*plaquettes, *out_shape, left.shape[-1] * right.shape[-1])
    split = (-1, *out_shape, left.shape[-1], right.shape[-1])
    tensors = module.param(name, module.kernel_init, shape, module.param_dtype) + 1
    out = jnp.einsum(
        "bpl,p...lr,bpr->bp...", left, tensors.reshape(split), right, optimize="optimal"
    )
    return plaquettes, out


class EPSMiddleLayer(nn.Module):
    """One feature vector per plaquette of the previous layer."""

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

    @nn.compact
    def __call__(self, inputs: Array):
        plaquettes, out = _contract_patches(
            self, "EPS_middle", inputs, (self.bond_dim_out,)
        )
        return out.reshape(-1, *plaquettes, self.bond_dim_out)


class EPSFinalLayer(nn.Module):
    """The product of one amplitude per plaquette of the previous layer."""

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

    @nn.compact
    def __call__(self, inputs: Array):
        _, ψs = _contract_patches(self, "EPS_final", inputs, ())
        return combine(ψs, self.log_mode)
