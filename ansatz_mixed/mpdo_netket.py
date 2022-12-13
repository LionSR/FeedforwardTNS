from typing import Any
import warnings

import igraph as ig
from flax import linen as nn
import jax
from jax import numpy as jnp
import numpy as np
from jax.nn.initializers import normal

from netket.utils import deprecate_dtype
from netket.graph import AbstractGraph, Chain
from netket.hilbert import AbstractHilbert
from netket.utils.types import NNInitFunc


class MPDOPeriodic(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """
    
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPDO tensors."""
    kraus_dim: int
    """Virtual dimension of the MPDO tensors."""
    diag: bool = False
    """Whether or not to use diagonal matrices in the MPDO tensors."""
    symperiod: bool = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    kernel_init: NNInitFunc = normal(
        stddev=0.01
    )  # default standard deviation equals 1e-2
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    
    def setup(self):
        L = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim
        Χ = self.kraus_dim

        self._L = L
        self._d = d
        self._D = D
        self._Χ = Χ
        
        # determine shape of unit cell
        if self.symperiod is None:
            self._symperiod = L
        else:
            self._symperiod = self.symperiod
            
        if L % self._symperiod == 0 and self._symperiod > 0:
            if self.diag:
                unit_cell_shape = (self._symperiod, d, D, Χ)
            else:
                unit_cell_shape = (self._symperiod, d, D, D, Χ)
        else:
            raise AssertionError(
                "The number of degrees of freedom of the Hilbert space needs to be a multiple of the period of the MPS"
            )
            
        # define diagonal tensors with correct unit cell shape
        if self.diag:
            iden_tensors = jnp.ones((self._symperiod, d, D, Χ), dtype=self.param_dtype)
        else:
            iden_tensors = jnp.repeat(
                jnp.eye(self.bond_dim, dtype=self.param_dtype)[jnp.newaxis, :, :],
                self._symperiod * d * Χ,
                axis=0,
            )
            iden_tensors = iden_tensors.reshape(self._symperiod, d, D, D, Χ)
        
        self.kernel = (
            self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)
            + iden_tensors
        )
            
    def __call__(self, x):
        # expand diagonal to square matrices if diagonal mps
        if self.diag:
            params = jnp.einsum(
                "ijkm,kl->ijklm", self.kernel, jnp.eye(self.kernel.shape[-2])
            )
        else:
            params = self.kernel
            
        # create all tensors in mps from unit cell
        all_tensors = jnp.tile(params, (self._L // self._symperiod, 1, 1, 1, 1))
        
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
            
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        
        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)
        
        def select_tensor(tensor, index):
            return tensor[index]

        def select_all_tensors(all_tensors, indices):
            return jax.vmap(select_tensor)(all_tensors, indices)
        
        selected_tensors_r = jax.vmap(select_all_tensors, (None, 0))(all_tensors, qn_r)
        selected_tensors_c = jax.vmap(select_all_tensors, (None, 0))(all_tensors, qn_c)
        
        def contract_tensors(up_tensor, down_tensor):
            return jnp.einsum("ijk,lmk->iljm", up_tensor, jnp.conj(down_tensor))

        def contract_all_tensors(all_tensors_r, all_tensors_c):
            return jax.vmap(contract_tensors)(all_tensors_r, all_tensors_c)

        contracted_tensors = jax.vmap(contract_all_tensors)(selected_tensors_r, selected_tensors_c)
        contracted_tensors = contracted_tensors.reshape([-1, self._L, self._D**2, self._D**2])
        
        edges = jnp.repeat(
            jnp.eye(self._D**2, dtype=self.param_dtype)[jnp.newaxis, :, :],
            contracted_tensors.shape[0],
            axis=0,)
        
        def trace_mpdo(tensors, edge):
            def multiply_tensors(left_tensor, right_tensor):
                return jnp.einsum("ij,jk->ik", left_tensor, right_tensor), None

            edge, _ = jax.lax.scan(multiply_tensors, edge, tensors)

            return jnp.trace(edge)
        
        ρ = jax.vmap(trace_mpdo)(contracted_tensors, edges)
        return jnp.log(ρ)
        
        
        
        
class MPDODiagonal(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """
    
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPDO tensors."""
    kraus_dim: int
    """Virtual dimension of the MPDO tensors."""
    symperiod: bool = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    kernel_init: NNInitFunc = normal(
        stddev=0.01
    )  # default standard deviation equals 1e-2
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    
    def setup(self):
        L = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim
        Χ = self.kraus_dim

        self._L = L
        self._d = d
        self._D = D
        self._Χ = Χ
        
        # determine shape of unit cell
        if self.symperiod is None:
            self._symperiod = L
        else:
            self._symperiod = self.symperiod
            
        if L % self._symperiod == 0 and self._symperiod > 0:
            unit_cell_shape = (self._symperiod, d, D, Χ)
        else:
            raise AssertionError(
                "The number of degrees of freedom of the Hilbert space needs to be a multiple of the period of the MPS"
            )
            
        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._symperiod, d, D, Χ), dtype=self.param_dtype)
        self.tensors = (
            self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)
            + iden_tensors
        )
            
    def __call__(self, x):                
        # create all tensors in mps from unit cell
        all_tensors = jnp.tile(self.tensors, (self._L // self._symperiod, 1, 1, 1))
        
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
            
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)
        
        def select_tensor(tensor, index):
            return tensor[index]

        def select_all_tensors(all_tensors, indices):
            return jax.vmap(select_tensor)(all_tensors, indices)
        
        selected_tensors_r = jax.vmap(select_all_tensors, (None, 0))(all_tensors, qn_r)
        selected_tensors_c = jax.vmap(select_all_tensors, (None, 0))(all_tensors, qn_c)
        
        def contract_tensors(up_tensor, down_tensor):
            return jnp.einsum("ik,lk->il", up_tensor, jnp.conj(down_tensor))

        def contract_all_tensors(all_tensors_r, all_tensors_c):
            return jax.vmap(contract_tensors)(all_tensors_r, all_tensors_c)

        contracted_tensors = jax.vmap(contract_all_tensors)(selected_tensors_r, selected_tensors_c)
        
        edges = jnp.repeat(jnp.ones((self._D, self._D), dtype=self.param_dtype)[jnp.newaxis, :, :],
            contracted_tensors.shape[0], axis=0,)
        
        def trace_mpdo(tensors, edge):
            def multiply_tensors(left_tensor, right_tensor):
                return jnp.multiply(left_tensor, right_tensor), None
            
            edge, _ = jax.lax.scan(multiply_tensors, edge, tensors)
            return jnp.sum(edge)
        
        ρ = jax.vmap(trace_mpdo)(contracted_tensors, edges)
        return jnp.log(ρ)