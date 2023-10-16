from typing import Sequence, Union

import jax.numpy as jnp
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal

from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex

from math import isqrt


class EPS_1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    width: int = 3
    window_strides: Union[None, int, Sequence[int]] = 1
    dilation: int = 1
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, x: Array):
        N = self.hilbert.size
        d = self.hilbert.local_size
        w = self.width

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = jnp.expand_dims(qn_x, axis=-1)
        qn_x = jnp.asarray(qn_x, dtype=jnp.int8)

        EPS_shape = (N - w + self.window_strides, d**w)

        initializer = normal(stddev=1 / jnp.sqrt(d**w))
        EPS_tensors = self.param("EPS", initializer, EPS_shape, self.param_dtype)

        dn = lax.conv_dimension_numbers(qn_x.shape, (w, 1, 1), ("NWC", "WIO", "NWC"))

        patches = lax.conv_general_dilated_patches(
            qn_x,  # lhs = image tensor
            (w,),
            (self.window_strides,),  # window stride
            # 'SAME', # padding mode
            "VALID",  # padding mode
            (self.dilation,),  # lhs/image dilation
            (self.dilation,),  # rhs/kernel dilation
            dn,
        )  # dimension_numbers = lhs, rhs, out dimension permutation

        two_powered = 2 ** jnp.arange(w)[::-1]
        idx_patches = patches.dot(two_powered)

        def select_tensor(tensor, index):
            return tensor[index]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        out = vmap(select_all_tensors, (None, 0))(EPS_tensors, idx_patches)
        if self.log_mode:
            out = out.astype(dtype_complex(self.param_dtype))
            log_ψ = jnp.sum(jnp.log(out), axis=-1)
            return log_ψ
        else:
            ψ = jnp.prod(out, axis=-1)
            return ψ


class EPS_2d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    width: int = 3
    height: int = 3
    window_strides: Union[None, int, Sequence[int]] = 1
    dilation: int = 1
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, x: Array):
        N = self.hilbert.size
        L = isqrt(N)  # currently only support square lattice
        d = self.hilbert.local_size
        h = self.height
        w = self.width

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        x_shape = x.shape

        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.reshape(x_shape[0], L, L, 1)
        qn_x = jnp.asarray(qn_x, dtype=jnp.int8)

        # print("qn_x.shape=",qn_x.shape)

        EPS_shape = (L - h + self.window_strides, L - w + self.window_strides, d ** (w + h))
        # print("EPS_shape=",EPS_shape)

        initializer = normal(stddev=1 / jnp.sqrt(d ** (w + h)))
        EPS_tensors = self.param("EPS", initializer, EPS_shape, self.param_dtype)

        dn = lax.conv_dimension_numbers(qn_x.shape, (h, w, 1, 1), ("NHWC", "HWIO", "NHWC"))

        patches = lax.conv_general_dilated_patches(
            qn_x,  # lhs = image tensor
            (h, w),
            (self.window_strides, self.stride),  # window stride
            # 'SAME', # padding mode
            "VALID",  # padding mode
            (self.dilation, self.dilation),  # lhs/image dilation
            (self.dilation, self.dilation),  # rhs/kernel dilation
            dn,
        )  # dimension_numbers = lhs, rhs, out dimension permutation

        # print("out.shape=",out.shape)
        two_powered = 2 ** jnp.arange(w * h)[::-1]
        idx_patches = patches.dot(two_powered)
        # print("out.shape=",out.shape)

        def select_tensor(tensor, index):
            return tensor[index]

        def select_all_tensors(all_tensors, indices):
            return vmap(vmap(select_tensor))(all_tensors, indices)

        out = vmap(select_all_tensors, (None, 0))(EPS_tensors, idx_patches)

        if self.log_mode:
            out = out.astype(dtype_complex(self.param_dtype))
            log_ψ = jnp.sum(jnp.log(out), axis=[-1, -2])
            return log_ψ
        else:
            ψ = jnp.prod(out, axis=[-1, -2])
            return ψ
