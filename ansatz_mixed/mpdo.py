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
            self.param("kernel", self.kernel_init, unit_cell_shape, self.param_dtype)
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
        
        qn = self.hilbert.states_to_local_indices(x)
        
        
        def trace_mpdo(tensors, qns):
            edge = jnp.eye(self._D**2, dtype=tensors.dtype)
            edge = edge.reshape([self._D**2, self._D, self._D]);
            def scan_func(edge, pair):
                tensor, qn_r, qn_c = pair
                tensor_up = tensor[qn_r, :]
                tensor_down = tensor[qn_c, :]

                triangle_tensor = jnp.einsum("ijk,nil->nljk", tensor_up, edge)
                edge = jnp.einsum("nljk,lmk->njm", triangle_tensor, jnp.conj(tensor_down))

                return edge, None
            qn_r, qn_c = jax.numpy.split(qns, 2, axis=-1)
            edge, _  = jax.lax.scan(scan_func, edge, (all_tensors, qn_r, qn_c))
            edge = edge.reshape([self._D**2, self._D**2]);
            return jnp.trace(edge)
                
        ρ = jax.vmap(trace_mpdo, (None, 0))(all_tensors, qn)
        
        return jnp.log(ρ)
        
        
        