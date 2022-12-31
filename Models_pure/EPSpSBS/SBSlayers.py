from typing import Any
import warnings

import igraph as ig
from flax import linen as nn
import jax
from jax import numpy as jnp
import numpy as np
from jax.nn.initializers import normal
from jax import vmap

from netket.utils import deprecate_dtype
from netket.graph import AbstractGraph, Chain
from netket.hilbert import AbstractHilbert
from netket.utils.types import NNInitFunc

class MPSLayer(nn.Module):
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPS are real or complex."""
            
      
    @nn.compact
    def __call__(self, x):
        x_shape = x.shape
        L = x_shape[-2]
        d = x_shape[-1]
        D = self.bond_dim
                
        MPS_tensors_shape = (L, d, D, D)
        iden_tensors = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :],
               L*d, axis=0)
        iden_tensors = iden_tensors.reshape(x_shape[-2], x_shape[-1], D, D)
        
        MPS_tensors = (
            self.param("tensor", self.kernel_init, MPS_tensors_shape, self.param_dtype)
            + iden_tensors
        )
        
        def contract_mps(vecs):
            edge = jnp.eye(D, dtype=self.param_dtype)

            def scan_func(edge, pair):
                tensor, vec = pair
                matrix = jnp.einsum("i,ijk->jk", vec, tensor)
                edge = edge @ matrix
                return edge, None

            edge, _ = jax.lax.scan(scan_func, edge, (MPS_tensors, vecs))

            return jnp.trace(edge)
        
        ψ = jax.vmap(contract_mps)(x)
        return jnp.log(ψ)
    
    
class MPSDiagLayer(nn.Module):
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPS are real or complex."""
            
      
    @nn.compact
    def __call__(self, x):
        x_shape = x.shape
        L = x_shape[-2]
        d = x_shape[-1]
        D = self.bond_dim
                
        MPSDiag_tensors_shape = (L, d, D)
        iden_tensors = jnp.ones(MPSDiag_tensors_shape, dtype=self.param_dtype)
        
        MPSDiag_tensors = (
            self.param("tensor", self.kernel_init, MPSDiag_tensors_shape, self.param_dtype)
            + iden_tensors
        )
        
        def contract_tensor_diagonal(vec, tensor):
            return vec @ tensor
        
        out = vmap(vmap(contract_tensor_diagonal), (0, None))(x, MPSDiag_tensors)
        ψ = jnp.sum(jnp.prod(out, axis=-2), axis=-1)
        return jnp.log(ψ)
    
class SBSDiagLayer(nn.Module):
    features: int = 2
    """The number of strings"""
    bond_dim: int = 3
    """Virtual dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPS are real or complex."""
            
      
    @nn.compact
    def __call__(self, x):
        x_shape = x.shape
        L = x_shape[-2]
        d = x_shape[-1]
        D = self.bond_dim
                
        SBSDiag_tensors_shape = (self. features, L, d, D)
        
        
        SBSDiag_tensors =  self.param("tensor", self.kernel_init, SBSDiag_tensors_shape, self.param_dtype)
        
        # iden_tensors = jnp.ones(SBSDiag_tensors_shape, dtype=self.param_dtype)
        # SBSDiag_tensors = (
        #     self.param("tensor", self.kernel_init, SBSDiag_tensors_shape, self.param_dtype)
        #     + iden_tensors
        # )
        
        def contract_tensor_diagonal(vec, tensor):
            return vec @ tensor
        
        out = vmap(vmap(vmap(contract_tensor_diagonal), (0, None)), (None, 0))(x, SBSDiag_tensors)
        ψ = jnp.sum(jnp.prod(out, axis=-2), axis=-1)
        log_ψ = jnp.sum(jnp.log(ψ), axis=0)
        return log_ψ