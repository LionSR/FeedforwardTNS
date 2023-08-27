from typing import Any
from functools import partial

from flax import linen as nn

import jax.numpy as jnp

from jax.nn.initializers import normal
from netket.utils.types import NNInitFunc
from netket.hilbert import HomogeneousHilbert

from netketx.models.mps import MPSPeriodic, MPSOpen
from netketx.models.utils import get_orderings_2d_pure

from math import isqrt


class Lifted2DSBS(nn.Module):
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
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, x):
        N, d, D = self.hilbert.size, self.local_size, self.bond_dim
        L = isqrt(N)
        ma_class = partial(
            MPSPeriodic if self.pbc else MPSOpen,
            hilbert=self.hilbert,
            L=L,
            bond_dim=D,
            local_size=d,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )
        VmapSBS_horizontal = nn.vmap(ma_class, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=1)
        VmapSBS_vertical = nn.vmap(ma_class, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=1)

        x = jnp.atleast_2d(x)
        x_shape = x.shape
        x = x.reshape(x_shape[0], L, L)
        print(f"x.shape = {x.shape}")
        x_transposed = x.transpose((0, 2, 1))

        ψs_horizontal = VmapSBS_horizontal(name="sbs_horizontal")(x)
        ψs_vertical = VmapSBS_vertical(name="sbs_vertical")(x_transposed)
        if self.log_mode:
            log_ψ = jnp.sum(ψs_horizontal, axis=0) + jnp.sum(ψs_vertical, axis=0)
            return log_ψ
        else:
            ψ = jnp.prod(ψs_horizontal, axis=0) * jnp.prod(ψs_vertical, axis=0)
            return ψ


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


class SnakeSBS_vmap(nn.Module):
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

    @nn.compact
    def __call__(self, x):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        orderings = get_orderings_2d_pure(N)
        # print(f"orderings.shape = {orderings.shape}")
        # print(f"orderings_selected.shape = {orderings[:self.num_strings, :].shape}")

        ma_class = partial(
            MPSPeriodic if self.pbc else MPSOpen,
            hilbert=self.hilbert,
            bond_dim=D,
            local_size=d,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )

        x = jnp.atleast_2d(x)
        # print(f"x.shape = {x.shape}")

        xs = jnp.array([x[:, orderings[idx]] for idx in range(self.num_strings)])
        # print(f"xs.shape = {xs.shape}")
        xs = xs.transpose(1, 0, 2)
        # print(f"xs.shape = {xs.shape}")

        # xs = jnp.take(x, orderings[:self.num_strings], axis=1)
        # print(f"xs.shape = {xs.shape}")
        # xs = xs.transpose(1, 0, 2)
        # print(f"xs.shape = {xs.shape}")

        VmapSnakeSBS = nn.vmap(ma_class, variable_axes={"params": 0}, split_rngs={"params": True}, in_axes=1)
        ψs = VmapSnakeSBS(name="sbs_snake")(xs)

        if self.log_mode:
            log_ψ = jnp.sum(ψs, axis=0)
            return log_ψ
        else:
            ψ = jnp.prod(ψs, axis=0)
            return ψ
