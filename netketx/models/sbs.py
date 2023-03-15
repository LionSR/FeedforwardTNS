from typing import Union, Any
from flax import linen as nn

import jax.numpy as jnp

from jax import vmap
from jax.nn.initializers import normal, constant
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import AbstractHilbert
from netket.jax import dtype_complex

from .mps import MPSPeriodic, MPSOpen
from .orderings import get_orderings_2d_pure


class SnakeSBSOpen(nn.Module):
    """
    The SnakeSBSOpen class represents a String Bond State (SBS) model.
    It combines multiple MPSOpen instances, each corresponding to a 
    different snake ordering of sites, and computes the
    resulting state as a sum of the individual MPSOpen states.

    Attributes:
        hilbert: AbstractHilbert
            The Hilbert space on which the state is defined.
        bond_dim: int
            The virtual dimension of the MPS tensors.
        num_strings: int
            The number of snake orderings (MPSOpen instances) to use.
        param_dtype: Any, default=jnp.float64
            The dtype of the weights.
        kernel_init: NNInitFunc, default=normal(stddev=0.01)
            The initializer for the weights.
    """
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    num_strings: int
    """The number of snake orderings (MPSOpen instances) to use."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    def setup(self):
        N = self.hilbert.size
        D = self.bond_dim

        self.mps_list = [
            MPSOpen(
                hilbert=self.hilbert,
                bond_dim=D,
                param_dtype=self.param_dtype,
                kernel_init=self.kernel_init,
            )
            for _ in range(self.num_strings)
        ]

        self.orderings = get_orderings_2d_pure(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        log_ψ = 0.0
        for mps, ordering in zip(self.mps_list, self.orderings):
            log_ψ += mps(x[:, ordering])

        return log_ψ



class SnakeSBSOpen1(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    def setup(self):
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        self.mps1 = MPSOpen(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )

        (
            self.ordering1,
            self.ordering2,
            self.ordering3,
            self.ordering4,
        ) = get_orderings_2d_pure(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        x1 = x[:, self.ordering1]
        return self.mps1(x1)


class SnakeSBSOpen2(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    def setup(self):
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        self.mps1 = MPSOpen(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.mps2 = MPSOpen(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )

        (
            self.ordering1,
            self.ordering2,
            self.ordering3,
            self.ordering4,
        ) = get_orderings_2d_pure(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        x1 = x[:, self.ordering1]
        x2 = x[:, self.ordering2]
        return self.mps1(x1) + self.mps2(x2)
    


class SnakeSBSOpen4(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    def setup(self):
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        self.mps1 = MPSOpen(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.mps2 = MPSOpen(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.mps3 = MPSOpen(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.mps4 = MPSOpen(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )

        (
            self.ordering1,
            self.ordering2,
            self.ordering3,
            self.ordering4,
        ) = get_orderings_2d_pure(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        x1 = x[:, self.ordering1]
        x2 = x[:, self.ordering2]
        x3 = x[:, self.ordering3]
        x4 = x[:, self.ordering4]
        return self.mps1(x1) + self.mps2(x2) + self.mps3(x3) + self.mps4(x4)


class SnakeSBSPeriodic(nn.Module):
    """
    The SnakeSBSPeriodic class represents a String Bond State (SBS) model with periodic boundary conditions.
    It combines multiple MPSPeriodic instances, each corresponding to a different snake ordering of sites,
    and computes the resulting state as a sum of the individual MPSPeriodic states.

    Attributes:
        hilbert: AbstractHilbert
            The Hilbert space on which the state is defined.
        bond_dim: int
            The virtual dimension of the MPS tensors.
        num_strings: int
            The number of snake orderings (MPSPeriodic instances) to use.
        param_dtype: Any, default=jnp.float64
            The dtype of the weights.
        kernel_init: NNInitFunc, default=normal(stddev=0.01)
            The initializer for the weights.
    """
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    num_strings: int
    """The number of snake orderings (MPSPeriodic instances) to use."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    def setup(self):
        N = self.hilbert.size
        D = self.bond_dim

        self.mps_list = [
            MPSPeriodic(hilbert=self.hilbert, bond_dim=D, param_dtype=self.param_dtype, kernel_init=self.kernel_init,)
            for _ in range(self.num_strings)
        ]

        self.orderings = get_orderings_2d_pure(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        # here it is possible to do a vmap
        # maybe also possible to use the jit function with static_argnums. 
        log_ψ = 0
        for mps, ordering in zip(self.mps_list, self.orderings):
            log_ψ += mps(x[:, ordering])

        return log_ψ



class SnakeSBSPeriodic1(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    def setup(self):
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        self.mps1 = MPSPeriodic(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )

        (
            self.ordering1,
            self.ordering2,
            self.ordering3,
            self.ordering4,
        ) = get_orderings_2d_pure(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        x1 = x[:, self.ordering1]
        return self.mps1(x1)


class SnakeSBSPeriodic2(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    def setup(self):
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        self.mps1 = MPSPeriodic(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.mps2 = MPSPeriodic(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )

        (
            self.ordering1,
            self.ordering2,
            self.ordering3,
            self.ordering4,
        ) = get_orderings_2d_pure(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        x1 = x[:, self.ordering1]
        x2 = x[:, self.ordering2]
        return self.mps1(x1) + self.mps2(x2)


class SnakeSBSPeriodic4(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    def setup(self):
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        self.mps1 = MPSPeriodic(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.mps2 = MPSPeriodic(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.mps3 = MPSPeriodic(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )
        self.mps4 = MPSPeriodic(
            hilbert=self.hilbert,
            bond_dim=D,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
        )

        (
            self.ordering1,
            self.ordering2,
            self.ordering3,
            self.ordering4,
        ) = get_orderings_2d_pure(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        x1 = x[:, self.ordering1]
        x2 = x[:, self.ordering2]
        x3 = x[:, self.ordering3]
        x4 = x[:, self.ordering4]
        return self.mps1(x1) + self.mps2(x2) + self.mps3(x3) + self.mps4(x4)


class SBSDiagonal(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 1
    """The number of strings"""
    bond_dim: Union[float, int] = 3
    """Virtual dimension of the MPDO tensors."""
    param_dtype: DType = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    @nn.compact
    def __call__(self, x: Array):
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)

        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        iden_tensors = jnp.ones((self.num_strings, N, d, D), dtype=self.param_dtype)
        all_tensors = (
            self.param(
                "tensor",
                self.kernel_init,
                (self.num_strings, N, d, D),
                self.param_dtype,
            )
            + iden_tensors
        )

        def select_tensor(tensor, index):
            return tensor[index]

        def psi_all_tensors(all_tensors, indices):
            return jnp.sum(
                jnp.prod(
                    vmap(vmap(select_tensor), (0, None))(all_tensors, indices), axis=-2
                ),
                axis=-1,
            )

        y = vmap(psi_all_tensors, (None, 0))(all_tensors, qn_x)
        y = y.astype(dtype_complex(self.param_dtype))
        log_ψ = jnp.sum(jnp.log(y), axis=-1)
        return log_ψ
