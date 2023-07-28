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

import math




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
    
    
    def __call__(self, carry, qn_r, qn_c):
        tensors_selected_r = jnp.take(self.tensors, qn_r, axis=0)
        tensors_selected_c = jnp.conj(jnp.take(self.tensors, qn_c, axis=0))

        tensor_contracted = jnp.einsum("bijk,blmk->biljm", tensors_selected_r, tensors_selected_c)
        matrix = tensor_contracted.reshape(-1, self._D**2, self._D**2)
        carry = jnp.einsum("bij,bjk->bik", carry, matrix)
        return carry, None
    
    
    
class MPDOPeriodicCarry(nn.Module):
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
    def __call__(self, qn_r, qn_c):
        # qn = self.hilbert.states_to_local_indices(x)
        # qn_r, qn_c = jnp.split(qn, 2, axis=-1)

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
        carry = jnp.repeat(jnp.eye(self.bond_dim**2, dtype=self.param_dtype)[jnp.newaxis, :, :], qn_r.shape[0], axis=0)

        carry, _ = mpdo(carry, qn_r, qn_c)
        return carry
    
    
    
class MPDOPeriodicParallel(nn.Module):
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
        
        N = qn_r.shape[1]
        L = math.isqrt(N)
        
        qn_r = qn_r.reshape(-1, L, L)
        qn_c = qn_c.reshape(-1, L, L)

        VmapMPDOPeriodic = nn.vmap(
            nn.checkpoint(MPDOPeriodicCarry),
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=1,
            out_axes=1,
        )

        parallel_mpdo = VmapMPDOPeriodic(
            bond_dim=self.bond_dim, 
            kraus_dim=self.kraus_dim, 
            local_size=self.local_size, 
            kernel_init=self.kernel_init, param_dtype=self.param_dtype
        )
        carrys = parallel_mpdo(qn_r, qn_c)
        
        def scan_func(edge, tensor):
            edge = jnp.einsum("bij,bjk->bik", edge, tensor)
            return edge, None
        
        init_carry = jnp.repeat(
            jnp.eye(self.bond_dim**2, dtype=self.param_dtype)[jnp.newaxis, :, :],
            qn_r.shape[0],
            axis=0,
        )
        
        carrys = jnp.swapaxes(carrys, 0, 1)
        # carrys = carrys.swapaxis(0, 1)
        
        edge, _ = jax.lax.scan(scan_func, init_carry, carrys)
        rho = jnp.einsum("bij->b", edge)
        
        return rho