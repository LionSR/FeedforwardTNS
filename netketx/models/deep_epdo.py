from collections.abc import Sequence
from math import prod

import jax.numpy as jnp
from flax import linen as nn
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import Array, DType, NNInitFunc

from ._plaquette import digit_weights, plaquette_index, plaquette_sites, select
from .utils import local_indices_mixed


class _EPDOFirstLayer(nn.Module):
    """First layer of a deep EPDO: one positive matrix per plaquette.

    The output [batch, *plaquettes, D, D] holds
    sum_k A[s_plaquette, m, k] conj(A[t_plaquette, n, k]).
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    filter_shape: Sequence[int]
    window_strides: Sequence[int] = 1
    padding: str | Sequence[tuple[int, int]] = "VALID"
    lhs_dilation: Sequence[int] | None = None
    rhs_dilation: Sequence[int] | None = None
    bond_dim_out: int = 2
    kraus_dim: int = 2
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""

    shared_weights = False
    """Whether all plaquettes share one tensor (a regular convolution) or each
    has its own (a "locally connected layer")."""

    @nn.compact
    def __call__(self, x: Array):
        d = self.hilbert.local_size
        D = self.bond_dim_out
        sites = plaquette_sites(self, self.hilbert.size)
        plaquettes = sites.shape[: len(self.filter_shape)]
        size = prod(self.filter_shape)

        shape = (d**size, D, self.kraus_dim)
        if not self.shared_weights:
            shape = (*plaquettes, *shape)
        tensors = (
            self.param("EPDO_first", self.kernel_init, shape, self.param_dtype) + 1
        ).reshape(-1, *shape[-3:])

        s, t, _ = local_indices_mixed(self.hilbert, x)
        sites = sites.reshape(-1, size)
        # The plaquette entries are numbered column-major.
        weights = digit_weights(d, self.filter_shape, order="F")
        rows = select(tensors, plaquette_index(s, sites, weights))
        cols = select(tensors, plaquette_index(t, sites, weights))
        out = jnp.einsum("bpmk,bpnk->bpmn", rows, cols.conj())
        return out.reshape(-1, *plaquettes, D, D)


class EPDOFirstLayer(_EPDOFirstLayer):
    """First EPDO layer with one tensor per plaquette."""


class EPDOSharedFirstLayer(_EPDOFirstLayer):
    """First EPDO layer with one tensor shared by all plaquettes."""

    shared_weights = True
