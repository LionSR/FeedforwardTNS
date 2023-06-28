from typing import Union, Any
from flax import linen as nn

import jax.numpy as jnp

from jax import vmap
from jax.nn.initializers import normal, constant
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import DiscreteHilbert, HomogeneousHilbert
from netket.jax import dtype_complex

from .mps import MPSPeriodic, MPSOpen
from .orderings import get_orderings_2d_pure


class SnakeSBSOpen(nn.Module):
    """
    The SnakeSBSOpen class represents a String Bond State (SBS) model.
    It combines multiple MPSOpen instances, each corresponding to a
    different snake ordering of sites, and computes the
    resulting state as a sum of the individual MPSOpen states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    num_strings: int
    """The number of snake orderings (MPSOpen instances) to use."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = True
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        N = self.hilbert.size
        D = self.bond_dim

        self.mps_list = [
            MPSOpen(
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


class SnakeSBSPeriodic(nn.Module):
    """
    The SnakeSBSPeriodic class represents a String Bond State (SBS) model with periodic boundary conditions.
    It combines multiple MPSPeriodic instances, each corresponding to a different snake ordering of sites,
    and computes the resulting state as a sum of the individual MPSPeriodic states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    num_strings: int
    """The number of snake orderings (MPSPeriodic instances) to use."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = True
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        N, D = self.hilbert.size, self.bond_dim

        self.mps_list = [
            MPSPeriodic(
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

        # here it is possible to do a vmap/lifted trasnformation
        # maybe also possible to use the jit function with static_argnums.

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


class SBSDiag(nn.Module):
    """
    The SBSDiag class represents a String Bond State (SBS) model with diagonal tensors.
    It uses multiple strings and diagonal MPDO tensors to compute the state.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 1
    """The number of strings"""
    bond_dim: Union[float, int] = 2
    """Bond dimension of the MPDO tensors."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = True
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_tensors = jnp.ones((self.num_strings, N, d, D), dtype=self.param_dtype)
        self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, N, d, D), self.param_dtype) + iden_tensors

    def __call__(self, x: Array):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)

        def select_tensor(tensor, index):
            return tensor[index]

        def psi_all_tensors(all_tensors, indices):
            return jnp.sum(
                jnp.prod(vmap(vmap(select_tensor), (0, None))(all_tensors, indices), axis=-2),
                axis=-1,
            )

        out = vmap(psi_all_tensors, (None, 0))(self.all_tensors, qn_x)
        if self.log_mode:
            out = out.astype(self.param_dtype_cplx)
            log_ψ = jnp.sum(jnp.log(out), axis=-1)
            return log_ψ
        else:
            ψ = jnp.prod(out, axis=-1)
            return ψ


class SBSDiag_optimal(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 1
    """The number of strings"""
    bond_dim: Union[float, int] = 2
    """Bond dimension of the MPDO tensors."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = True
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_tensors = jnp.ones((self.num_strings, N, d, D), dtype=self.param_dtype)
        self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, N, d, D), self.param_dtype) + iden_tensors

    def __call__(self, x: Array):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)

        def select_tensor(tensor, index):
            return tensor[index]

        def psi_all_tensors(all_tensors, indices):
            return jnp.sum(
                jnp.prod(vmap(vmap(select_tensor), (0, None))(all_tensors, indices), axis=-2),
                axis=-1,
            )

        out = vmap(psi_all_tensors, (None, 0))(self.all_tensors, qn_x)
        if self.log_mode:
            out = out.astype(self.param_dtype_cplx)
            log_ψ = jnp.sum(jnp.log(out), axis=-1)
            return log_ψ
        else:
            ψ = jnp.prod(out, axis=-1)
            return ψ
