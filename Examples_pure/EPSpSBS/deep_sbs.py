from typing import Any

from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import normal
from jax import vmap

from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex


class DiagSBSLayer(nn.Module):
    num_strings: int = 2
    """The number of strings"""
    bond_dim: int = 2
    """Bond dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """Whether to return the log of the wavefunction."""

    @nn.compact
    def __call__(self, x):
        x_shape = x.shape
        L = x_shape[-2]
        d = x_shape[-1]
        D = self.bond_dim

        DiagSBS_tensors_shape = (self.num_strings, L, d, D)

        # DiagSBS_tensors = self.param("tensors", self.kernel_init, DiagSBS_tensors_shape, self.param_dtype)

        iden_tensors = jnp.ones(DiagSBS_tensors_shape, dtype=self.param_dtype) / self.bond_dim
        DiagSBS_tensors = self.param("tensors", self.kernel_init, DiagSBS_tensors_shape, self.param_dtype) + iden_tensors

        def contract_tensor_diagonal(vec, tensor):
            return vec @ tensor

        out = vmap(vmap(vmap(contract_tensor_diagonal), (0, None)), (None, 0))(x, DiagSBS_tensors)
        ψs = jnp.sum(jnp.prod(out, axis=-2), axis=-1)

        if self.log_mode:
            ψs = ψs.astype(dtype_complex(self.param_dtype))
            log_ψ = jnp.sum(jnp.log(ψs), axis=0)
            return log_ψ
        else:
            ψ = jnp.prod(ψs, axis=0)
            return ψ
