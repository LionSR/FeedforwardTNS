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


class MPDOPeriodicCell(nn.Module):
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""

    def setup(self):
        D = self.bond_dim
        d = self.local_size
        Χ = self.kraus_dim
        self._D = D
        self._d = d
        self._Χ = Χ
        self.tensors = self.param("tensors", self.kernel_init, (d, D, D, Χ), self.param_dtype)
    
    @nn.checkpoint
    def __call__(self, carry, qn_r, qn_c):
        tensors_selected_r = jnp.take(self.tensors, qn_r, axis=0)
        tensors_selected_c = jnp.conj(jnp.take(self.tensors, qn_c, axis=0))

        tensor_contracted = jnp.einsum("bijk,blmk->biljm", tensors_selected_r, tensors_selected_c)
        matrix = tensor_contracted.reshape(-1, self._D**2, self._D**2)
        carry = jnp.einsum("bij,bjk->bik", carry, matrix)
        return carry, None


class MPDOPeriodic(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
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
        qn = self.hilbert.states_to_local_indices(x)
        qn_r, qn_c = jnp.split(qn, 2, axis=-1)

        ScanMPDOPeriodic = nn.scan(
            MPDOPeriodicCell,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=1,
            out_axes=1,
        )

        mpdo = ScanMPDOPeriodic(
            bond_dim=self.bond_dim, kraus_dim=self.kraus_dim, local_size=self.local_size, kernel_init=self.kernel_init, param_dtype=self.param_dtype
        )
        carry = jnp.repeat(jnp.eye(self.bond_dim**2, dtype=self.param_dtype)[jnp.newaxis, :, :], qn.shape[0], axis=0)

        carry, _ = mpdo(carry, qn_r, qn_c)
        rho = jnp.einsum("bij->b", carry)
        return rho


class MPDOOpenCell(nn.Module):
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""

    def setup(self):
        D = self.bond_dim
        d = self.local_size
        Χ = self.kraus_dim
        self._D = D
        self._d = d
        self._Χ = Χ
        self.tensors = self.param("tensors", self.kernel_init, (d, D, D, Χ), self.param_dtype)
    
    @nn.checkpoint
    def __call__(self, carry, qn_r, qn_c):
        tensors_selected_r = jnp.take(self.tensors, qn_r, axis=0)
        tensors_selected_c = jnp.conj(jnp.take(self.tensors, qn_c, axis=0))

        triangle_tensor = jnp.einsum("bijk,bil->bjkl", tensors_selected_r, carry)
        carry = jnp.einsum("bjkl,blmk->bjm", triangle_tensor, tensors_selected_c)
        return carry, None



class MPDOOpen(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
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
        d, D, Χ = self.local_size, self.bond_dim, self.kraus_dim
        self._D = D
        self._d = d
        self.left_tensors = self.param("left_tensors", self.kernel_init, (d, D, Χ), self.param_dtype)
        self.right_tensors = self.param("right_tensors", self.kernel_init, (d, D, Χ), self.param_dtype)

        self.mpdo = nn.scan(
            MPDOOpenCell,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=1,
            out_axes=1,
        )(
            bond_dim=self.bond_dim,
            kraus_dim=self.kraus_dim,
            local_size=self.local_size,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
            name="mpdo",
        )

    def __call__(self, x):
        qn = self.hilbert.states_to_local_indices(x)
        qn_r, qn_c = jnp.split(qn, 2, axis=-1)

        left_edge_r = jnp.take(self.left_tensors, qn_r[:, 0], axis=0)
        left_edge_c = jnp.take(self.left_tensors, qn_c[:, 0], axis=0)

        right_edge_r = jnp.take(self.right_tensors, qn_r[:, -1], axis=0)
        right_edge_c = jnp.take(self.right_tensors, qn_c[:, -1], axis=0)

        left_edge = jnp.einsum("bij,bkj->bik", left_edge_r, jnp.conj(left_edge_c))
        right_edge = jnp.einsum("bij,bkj->bik", right_edge_r, jnp.conj(right_edge_c))

        carry, _ = self.mpdo(left_edge, qn_r[:, 1:-1], qn_c[:, 1:-1])

        rho = jnp.einsum("bij, bij->b", carry, right_edge)
        return rho