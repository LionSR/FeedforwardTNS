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
from .utils import local_indices


class _EPS(nn.Module):
    """
    The base class of EPS (Entangled Plaquette State) model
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
    def __call__(self, x: Array):
        d = self.hilbert.local_size
        sites = plaquette_sites(self, self.hilbert.size)
        plaquettes = sites.shape[: len(self.filter_shape)]
        size = prod(self.filter_shape)

        # One amplitude per configuration of a plaquette.
        shape = (d**size,) if self.shared_weights else (*plaquettes, d**size)
        tensors = self.param("EPS", self.kernel_init, shape, self.param_dtype) + 1

        labels, batch_shape = local_indices(self.hilbert, x)
        index = plaquette_index(
            labels, sites.reshape(-1, size), digit_weights(d, self.filter_shape)
        )
        ψs = select(tensors.reshape(-1, d**size), index)
        return combine(ψs, self.log_mode).reshape(batch_shape)

    def __str__(self):
        attributes = [a for a in vars(self) if not a.startswith("_")]
        return (
            "EPS(\n    # attributes\n"
            + "\n".join(f"    {a} = {getattr(self, a)}" for a in attributes)
            + "\n)"
        )


class EPS(_EPS):
    """Entangled plaquette state with one tensor per plaquette."""


class EPS_shared(_EPS):
    """Entangled plaquette state with one tensor shared by all plaquettes."""

    shared_weights = True
