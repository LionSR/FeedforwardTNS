"""Entangled plaquette states and density operators, as one layer or as a deep network.

A plaquette holds one tensor entry per configuration of its sites. In the shallow
models the entry is a number (a Kraus vector for a density operator) and the state is
the product over the plaquettes. In the deep models the first layer reads a feature
vector per plaquette, middle layers contract the feature vectors of each plaquette of
the previous layer with a tensor, and the final layer reduces them to a number.
"""

from collections.abc import Sequence
from math import prod

import jax.numpy as jnp
from flax import linen as nn

from ._base import DensityOperator, TensorNetwork, option
from ._plaquette import (
    PlaquetteLayer,
    combine,
    digit_weights,
    feature_patches,
    kron_rows,
    plaquette_index,
    plaquette_sites,
    select,
)


class _Reader(PlaquetteLayer, TensorNetwork):
    """A layer that reads configurations.

    Subclasses have the field ``filter_shape``.
    """

    shared_weights = False
    """Whether all plaquettes share one tensor (a regular convolution) or each has
    its own (a "locally connected layer")."""

    def read(self, x, name, *features):
        """The entries of the tensor ``name`` that the configurations ``x`` select.

        Returns a list of arrays [batch, plaquettes, *features, *kraus], one for
        every array of ``labels(x)``, the lattice of the plaquettes and the batch
        shape of ``x``.
        """
        d, size = self.hilbert.local_size, prod(self.filter_shape)
        sites = plaquette_sites(self, self.hilbert.size)
        plaquettes = sites.shape[: len(self.filter_shape)]

        entry = (d**size, *features, *self.kraus)
        shape = entry if self.shared_weights else (*plaquettes, *entry)
        tensors = self.tensor(name, shape).reshape(-1, *entry)

        # A density operator numbers the sites of a plaquette column-major.
        order = "F" if self.kraus else "C"
        weights = digit_weights(d, self.filter_shape, order=order)
        labels, batch_shape = self.labels(x)
        sites = sites.reshape(-1, size)
        layers = [select(tensors, plaquette_index(s, sites, weights)) for s in labels]
        return layers, plaquettes, batch_shape


class EPS(_Reader):
    """Entangled plaquette state with one tensor per plaquette."""

    filter_shape: Sequence[int]
    """The shape of a plaquette."""
    log_mode: bool = option(False)
    """Whether to return the complex logarithm of the amplitude."""

    @nn.compact
    def __call__(self, x):
        (ψs,), _, batch_shape = self.read(x, "EPS")
        return combine(ψs, self.log_mode).reshape(batch_shape)


class EPS_shared(EPS):
    """Entangled plaquette state with one tensor shared by all plaquettes."""

    shared_weights = True


class EPDO(_Reader, DensityOperator):
    """Entangled plaquette density operator with one tensor per plaquette.

    Every plaquette of the lattice contributes a positive factor
    sum_k A[s_plaquette, k] conj(A[t_plaquette, k]); the density matrix element
    is the product of these factors.
    """

    filter_shape: Sequence[int]
    """The shape of a plaquette."""
    kraus_dim: int = option(2)
    """Kraus dimension of the tensors."""
    log_mode: bool = option(False)
    """Whether to return the complex logarithm of the matrix element."""

    @nn.compact
    def __call__(self, x):
        (rows, cols), _, batch_shape = self.read(x, "EPDO_tensors")
        ρs = jnp.sum(rows * cols.conj(), axis=-1)
        return combine(ρs, self.log_mode).reshape(batch_shape)


class EPDO_shared(EPDO):
    """Entangled plaquette density operator with one tensor for all plaquettes."""

    shared_weights = True


class EPSFirstLayer(_Reader):
    """One feature vector per plaquette of the configuration."""

    bond_dim_out: int
    """Number of output features."""
    filter_shape: Sequence[int]
    """The shape of a plaquette."""

    @nn.compact
    def __call__(self, x):
        (out,), plaquettes, _ = self.read(x, "EPS_first", self.bond_dim_out)
        return out.reshape(-1, *plaquettes, self.bond_dim_out)


class EPDOFirstLayer(_Reader, DensityOperator):
    """First layer of a deep EPDO: one positive matrix per plaquette.

    The output [batch, *plaquettes, D, D] holds
    sum_k A[s_plaquette, m, k] conj(A[t_plaquette, n, k]).
    """

    filter_shape: Sequence[int]
    """The shape of a plaquette."""
    bond_dim_out: int = option(2)
    """Dimension D of the output matrices."""
    kraus_dim: int = option(2)
    """Kraus dimension of the tensors."""

    @nn.compact
    def __call__(self, x):
        D = self.bond_dim_out
        (rows, cols), plaquettes, _ = self.read(x, "EPDO_first", D)
        out = jnp.einsum("bpmk,bpnk->bpmn", rows, cols.conj())
        return out.reshape(-1, *plaquettes, D, D)


class _FeatureLayer(PlaquetteLayer):
    """A layer that reads the features of the previous layer."""

    def contract(self, name, inputs, *out_shape):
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
        size = prod(self.filter_shape)
        sites = plaquette_sites(self, inputs.shape[1:-1])
        plaquettes = sites.shape[: len(self.filter_shape)]
        patches = feature_patches(inputs, sites.reshape(-1, size))
        left = kron_rows(patches[..., : size // 2, :])
        right = kron_rows(patches[..., size // 2 :, :])

        l, r = left.shape[-1], right.shape[-1]
        tensors = self.tensor(name, (*plaquettes, *out_shape, l * r))
        tensors = tensors.reshape(-1, *out_shape, l, r)
        out = jnp.einsum(
            "bpl,p...lr,bpr->bp...", left, tensors, right, optimize="optimal"
        )
        return plaquettes, out


class EPSMiddleLayer(_FeatureLayer):
    """One feature vector per plaquette of the previous layer."""

    bond_dim_out: int
    """Number of output features."""
    filter_shape: Sequence[int]
    """The shape of a plaquette."""

    @nn.compact
    def __call__(self, inputs):
        plaquettes, out = self.contract("EPS_middle", inputs, self.bond_dim_out)
        return out.reshape(-1, *plaquettes, self.bond_dim_out)


class EPSFinalLayer(_FeatureLayer):
    """The product of one amplitude per plaquette of the previous layer."""

    filter_shape: Sequence[int]
    """The shape of a plaquette."""
    log_mode: bool = option(False)
    """Whether to return the complex logarithm of the amplitude."""

    @nn.compact
    def __call__(self, inputs):
        _, ψs = self.contract("EPS_final", inputs)
        return combine(ψs, self.log_mode)
