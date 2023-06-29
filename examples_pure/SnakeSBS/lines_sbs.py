from typing import Union, Any
from flax import linen as nn

import jax.numpy as jnp

from jax import vmap
from jax.nn.initializers import normal, constant
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import DiscreteHilbert, HomogeneousHilbert
from netket.jax import dtype_complex

from netketx.models.mps import MPSPeriodic, MPSOpen

import math

class Lines2DSBS(nn.Module):
    """
    The LinesSBSOpen class represents a String Bond State (SBS) model.
    It combines multiple MPSOpen/MPSPeriodic instances, each corresponding to a
    horizontal and vertical string of sites, and computes the
    resulting state as a sum of the individual MPSOpen/MPSPeriodic states.
    """
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    pbc: bool = False
    """Whether to use periodic boundary conditions."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = True
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        N, d, D = self.hilbert.size, self.local_size, self.bond_dim
        L = math.isqrt(N)
        self._N, self._d, self._D, self._L = N, d, D, L
        model_class = MPSPeriodic if self.pbc else MPSOpen
        
        self.horizontal_mps_list = [
            model_class(
                hilbert=self.hilbert,
                L=L,
                bond_dim=D,
                local_size=d,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                log_mode=self.log_mode,
            )
            for _ in range(L)
        ]
        self.vertical_mps_list = [
            model_class(
                hilbert=self.hilbert,
                L=L,
                bond_dim=D,
                local_size=d,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
                log_mode=self.log_mode,
            )
            for _ in range(L)
        ]


    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        x = x.reshape(x_shape[0], self._L, self._L)

        if self.log_mode:
            log_ψ = 0.0
            for mps, idx in zip(self.horizontal_mps_list, range(self._L)):
                log_ψ += mps(x[:, :, idx])
            for mps, idx in zip(self.vertical_mps_list, range(self._L)):
                log_ψ += mps(x[:, idx, :])
            return log_ψ
        else:
            ψ = 1.0
            for mps, idx in zip(self.horizontal_mps_list, range(self._L)):
                ψ *= mps(x[:, :, idx])
            for mps, idx in zip(self.vertical_mps_list, range(self._L)):
                ψ *= mps(x[:, idx, :])
            return ψ



