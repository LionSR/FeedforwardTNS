from typing import Union, Any
import jax.numpy as jnp
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import AbstractHilbert

import math

class EPS_conv1d(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    param_dtype: DType = jnp.complex128
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal()
    """Initializer for the weights."""
    width: int = 3
    strides: int = 1
    dilation: int = 1
        
    @nn.compact
    def __call__(self, x: Array):
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        
        x_indices = self.hilbert.states_to_local_indices(x)
        x_indices = jnp.expand_dims(x_indices, axis=-1)
        
        N = self.hilbert.size
        d = self.hilbert.local_size
        w = self.width
        
        EPS_shape = (N-w+self.strides, d**w)
        
        initializer = normal(stddev=1/jnp.sqrt(d**w))
        EPS = self.param("EPS", initializer, EPS_shape, self.param_dtype)
        
        dn = lax.conv_dimension_numbers(x_indices.shape, (w, 1, 1),
                                ('NWC', 'WIO', 'NWC'))
        
        out = lax.conv_general_dilated_patches(x_indices,   # lhs = image tensor
                                           (w,),
                                           (self.strides,),   # window strides
                                           # 'SAME', # padding mode
                                           'VALID', # padding mode
                                           (self.dilation,),   # lhs/image dilation
                                           (self.dilation,),   # rhs/kernel dilation
                                           dn)     # dimension_numbers = lhs, rhs, out dimension permutation

        
        two_powered = 2**jnp.arange(w)[::-1]
        out = out.dot(two_powered)
        
        def select_tensor(tensor, index):
            return tensor[index.astype(int)]
        
        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

#         def logpsi_all_tensors(all_tensors, indices):
#             return jnp.sum(jnp.log(vmap(vmap(select_tensor), (0, None))(all_tensors, out), axis=-1))
        selected_tensors = vmap(select_all_tensors, (None, 0))(EPS, out)
        y = jnp.sum(jnp.log(selected_tensors), axis=-1)
        return y
    
    
class EPS_conv2d(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    param_dtype: DType = jnp.complex128
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal()
    """Initializer for the weights."""
    width: int = 3
    height: int = 3
    strides: int = 1
    dilation: int = 1
        
    @nn.compact
    def __call__(self, x: Array):
        N = self.hilbert.size
        L = math.isqrt(N) # currently only support square lattice
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        x_shape = x.shape
        
        x_indices = self.hilbert.states_to_local_indices(x)
        x_indices = x_indices.reshape(x_shape[0], L, L, 1)
        # print("x_indices.shape=",x_indices.shape)
        d = self.hilbert.local_size
        h = self.height
        w = self.width
        
        EPS_shape = (L-h+self.strides, L-w+self.strides, d**(w+h))
        # print("EPS_shape=",EPS_shape)
        
        initializer = normal(stddev=1/jnp.sqrt(d**(w+h)))
        EPS = self.param("EPS", initializer, EPS_shape, self.param_dtype)
        
        dn = lax.conv_dimension_numbers(x_indices.shape, (h, w, 1, 1),
                                ('NHWC', 'HWIO', 'NHWC'))
        
        out = lax.conv_general_dilated_patches(x_indices,   # lhs = image tensor
                                           (h,w),
                                           (self.strides,self.strides),   # window strides
                                           # 'SAME', # padding mode
                                           'VALID', # padding mode
                                           (self.dilation,self.dilation),   # lhs/image dilation
                                           (self.dilation,self.dilation),   # rhs/kernel dilation
                                           dn)     # dimension_numbers = lhs, rhs, out dimension permutation

        # print("out.shape=",out.shape)
        two_powered = 2**jnp.arange(w*h)[::-1]
        out = out.dot(two_powered)
        # print("out.shape=",out.shape)
        
        def select_tensor(tensor, index):
            return tensor[index.astype(int)]
        
        def select_all_tensors(all_tensors, indices):
            return vmap(vmap(select_tensor, (0, 0)), (0, 0))(all_tensors, indices)

        selected_tensors = vmap(select_all_tensors, (None, 0))(EPS, out)
        y = jnp.sum(jnp.log(selected_tensors), axis=[-1,-2])
        return y