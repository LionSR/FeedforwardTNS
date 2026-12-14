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
    plaquette_index,
    plaquette_sites,
    select,
)
from .utils import local_indices_mixed


class _EPDO(nn.Module):
    """
    The base class of EPDO (Entangled Plaquette Density Operator) model
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    filter_shape: Sequence[int]
    """The size of the EntangledPlaquette kernel."""
    window_strides: Sequence[int] = 1
    """The stride of the EntangledPlaquettes."""
    padding: str | Sequence[tuple[int, int]] = "VALID"
    """The padding used in the EntangledPlaquette transformation."""
    lhs_dilation: Sequence[int] | None = None
    """The dilation applied to the input."""
    rhs_dilation: Sequence[int] | None = None
    """The dilation applied to the EntangledPlaquette kernel."""
    kraus_dim: int = 2
    """The Kraus dimension of the EPDO."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the density matrix."""

    shared_weights = False
    """Whether all plaquettes share one tensor (a regular convolution) or each
    has its own (a "locally connected layer")."""

    @nn.compact
    def __call__(self, x: Array):
        d = self.hilbert.local_size
        sites = plaquette_sites(self, self.hilbert.size)
        plaquettes = sites.shape[: len(self.filter_shape)]
        size = prod(self.filter_shape)

        # One Kraus vector per configuration of a plaquette.
        shape = (d**size, self.kraus_dim)
        if not self.shared_weights:
            shape = (*plaquettes, *shape)
        tensors = (
            self.param("EPDO_tensors", self.kernel_init, shape, self.param_dtype) + 1
        ).reshape(-1, *shape[-2:])

        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        sites = sites.reshape(-1, size)
        # The plaquette entries are numbered column-major.
        weights = digit_weights(d, self.filter_shape, order="F")
        rows = select(tensors, plaquette_index(s, sites, weights))
        cols = select(tensors, plaquette_index(t, sites, weights))
        ρs = jnp.sum(rows * cols.conj(), axis=-1)
        return combine(ρs, self.log_mode).reshape(batch_shape)

    def __str__(self):
        attributes = [a for a in vars(self) if not a.startswith("_")]
        return (
            "EPDO(\n    # attributes\n"
            + "\n".join(f"    {a} = {getattr(self, a)}" for a in attributes)
            + "\n)"
        )


class EPDO(_EPDO):
    """Entangled plaquette density operator with one tensor per plaquette.

    Every plaquette of the lattice contributes a positive factor
    sum_k A[s_plaquette, k] conj(A[t_plaquette, k]); the density matrix element
    is the product of these factors.
    """

    def __str__(self):
        return super().__str__() + "\n+  shared: False"


class EPDO_shared(_EPDO):
    """Entangled plaquette density operator with one tensor for all plaquettes."""

    shared_weights = True

    def __str__(self):
        return super().__str__() + " + shared: True"
