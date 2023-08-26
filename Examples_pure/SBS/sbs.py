from typing import Any
from flax import linen as nn

import jax.numpy as jnp

from jax.nn.initializers import normal
from netket.utils.types import NNInitFunc
from netket.hilbert import HomogeneousHilbert

from netketx.models.mps import MPSPeriodic, MPSOpen
from netketx.models.orderings import get_orderings_2d_pure


class SnakeSBS(nn.Module):
    """
    The SnakeSBS class represents a String Bond State (SBS) model.
    It combines multiple MPSOpen/Periodic instances, each corresponding to a
    different snake ordering of sites, and computes the
    resulting state as a sum of the individual MPSOpen/Periodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    num_strings: int
    """The number of snake orderings (MPSOpen instances) to use."""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = True
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        N = self.hilbert.size
        D = self.bond_dim
        ma_class = MPSPeriodic if self.pbc else MPSOpen

        self.mps_list = [
            ma_class(
                hilbert=self.hilbert,
                bond_dim=D,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                log_mode=self.log_mode,
            )
            for _ in range(self.num_strings)
        ]

        self.orderings = get_orderings_2d_pure(N)

    def __call__(self, x):
        x = jnp.atleast_2d(x)

        if self.log_mode:
            log_ψ = 0.0
            for mps, ordering in zip(self.mps_list, self.orderings):
                log_ψ += mps(x[:, ordering])
            return log_ψ
        else:
            ψ = 1.0
            for mps, ordering in zip(self.mps_list, self.orderings):
                ψ *= mps(x[:, ordering])
            return ψ
