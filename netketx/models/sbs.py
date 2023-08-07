from typing import Union, Any
from functools import partial

from flax import linen as nn

import jax.numpy as jnp

from jax import vmap
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex

from .mps import MPSPeriodic, MPSOpen
from .orderings import get_orderings_2d_pure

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
        x_transposed = x.transpose((0, 2, 1))

        ψ_horizontal = VmapSBS_horizontal(name="sbs_horizontal")(x)
        ψ_vertical = VmapSBS_vertical(name="sbs_vertical")(x_transposed)
        if self.log_mode:
            log_ψ = jnp.sum(ψ_horizontal, axis=0) + jnp.sum(ψ_vertical, axis=0)
            return log_ψ
        else:
            ψ = jnp.prod(ψ_horizontal, axis=0) * jnp.prod(ψ_vertical, axis=0)
            return ψ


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
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        N, d, D = self.hilbert.size, self.local_size, self.bond_dim
        L = isqrt(N)
        self._N, self._d, self._D, self._L = N, d, D, L
        ma_class = MPSPeriodic if self.pbc else MPSOpen

        self.horizontal_mps_list = [
            ma_class(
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
            ma_class(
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


class DiagSBS(nn.Module):
    """
    The DiagSBS class represents a String Bond State (SBS) model with diagonal tensors.
    It uses multiple strings and diagonal MPDO tensors to compute the state.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 2
    """The number of strings"""
    bond_dim: Union[float, int] = 2
    """Bond dimension of the MPDO tensors."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        self._N, self._d, self._D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_tensors = jnp.ones((self.num_strings, self._N, self._d, self._D), dtype=self.param_dtype)
        self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, self._N, self._d, self._D), self.param_dtype) + iden_tensors

        # self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, N, d, D), self.param_dtype)

    def __call__(self, x: Array):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        selected_tensors = vmap(vmap(select_all_tensors, (0, None)), (None, 0))(self.all_tensors, qn_x)
        out = jnp.sum(jnp.prod(selected_tensors, axis=-2), axis=-1)

        if self.log_mode:
            out = out.astype(self.param_dtype_cplx)
            log_ψ = jnp.sum(jnp.log(out), axis=-1)
            return log_ψ
        else:
            ψ = jnp.prod(out, axis=-1)
            return ψ


class DiagSBS_take(nn.Module):
    """
    The DiagSBS class represents a String Bond State (SBS) model with diagonal tensors.
    It uses multiple strings and diagonal MPDO tensors to compute the state.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 2
    """The number of strings"""
    bond_dim: Union[float, int] = 2
    """Bond dimension of the MPDO tensors."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        self._N, self._d, self._D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_tensors = jnp.ones((self.num_strings, self._N, self._d, self._D), dtype=self.param_dtype)
        self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, self._N, self._d, self._D), self.param_dtype) + iden_tensors
        
        # self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, self._N, self._d, self._D), self.param_dtype)

    def __call__(self, x: Array):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)

        def select_tensor(tensor, indices):
            return jnp.take(tensor, indices, axis=1)

        selected_tensors = vmap(select_tensor, (1, 1), 2)(self.all_tensors, qn_x)

        out = jnp.sum(jnp.prod(selected_tensors, axis=-2), axis=-1)

        if self.log_mode:
            out = out.astype(self.param_dtype_cplx)
            log_ψ = jnp.sum(jnp.log(out), axis=0)
            return log_ψ
        else:
            ψ = jnp.prod(out, axis=0)
            return ψ
