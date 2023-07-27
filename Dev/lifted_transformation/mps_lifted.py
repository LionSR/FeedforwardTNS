from typing import Any, Optional

import numpy as np

import jax
import flax
from flax import linen as nn
from jax.nn.initializers import normal
from jax import random, numpy as jnp
from netket.utils.types import NNInitFunc

from netket.hilbert import DiscreteHilbert, HomogeneousHilbert

from functools import partial


class MPSPeriodicCell(nn.Module):
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""

    def setup(self):
        D = self.bond_dim
        d = self.local_size
        self._D = D
        self._d = d
        self.tensors = self.param("tensors", self.kernel_init, (d, D, D), self.param_dtype)

    def __call__(self, carry, qn_x):
        tensors_selected = jnp.take(self.tensors, qn_x, axis=0)
        carry = jnp.einsum("bij,bjk->bik", carry, tensors_selected)
        return carry, None


class MPSPeriodic(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """The initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """Complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, x):
        qn_x = self.hilbert.states_to_local_indices(x)

        ScanMPSPeriodic = nn.scan(
            MPSPeriodicCell,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=1,
            out_axes=1,
        )

        mps = ScanMPSPeriodic(
            bond_dim=self.bond_dim, local_size=self.local_size, kernel_init=self.kernel_init, param_dtype=self.param_dtype, name="mps"
        )
        carry = jnp.repeat(jnp.eye(self.bond_dim, dtype=self.param_dtype)[jnp.newaxis, :, :], qn_x.shape[0], axis=0)

        carry, _ = mps(carry, qn_x)
        psi = jnp.trace(carry, axis1=1, axis2=2)
        return psi


class MPSOpenCell(nn.Module):
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""

    def setup(self):
        D = self.bond_dim
        d = self.local_size
        self._D = D
        self._d = d
        self.tensors = self.param("tensors", self.kernel_init, (d, D, D), self.param_dtype)

    def __call__(self, carry, qn_x):
        tensors_selected = jnp.take(self.tensors, qn_x, axis=0)
        carry = jnp.einsum("bj,bjk->bk", carry, tensors_selected)
        return carry, None


class MPSOpen(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """The initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """Complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        # D = self.bond_dim
        d, D = self.local_size, self.bond_dim
        self._D = D
        self._d = d
        self.left_tensors = self.param("left_tensors", self.kernel_init, (d, D), self.param_dtype)
        self.right_tensors = self.param("right_tensors", self.kernel_init, (d, D), self.param_dtype)

        self.mps = nn.scan(
            MPSOpenCell,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=1,
            out_axes=1,
        )(bond_dim=self.bond_dim, local_size=self.local_size, kernel_init=self.kernel_init, param_dtype=self.param_dtype, name="mps")

    def __call__(self, x):
        qn_x = self.hilbert.states_to_local_indices(x)

        left_edge = jnp.take(self.left_tensors, qn_x[:, 0], axis=0)
        right_edge = jnp.take(self.right_tensors, qn_x[:, -1], axis=0)

        carry, _ = self.mps(left_edge, qn_x[:, 1:-1])

        psi = jnp.einsum("bi,bi->b", carry, right_edge)
        return psi
