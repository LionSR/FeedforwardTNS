from typing import Any

from flax import linen as nn
import jax
from jax import numpy as jnp
from jax.nn.initializers import normal
from jax import vmap

from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex


class MPSLayer(nn.Module):
    bond_dim: int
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

        MPS_tensors_shape = (L, d, D, D)
        iden_tensors = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :], L * d, axis=0)
        iden_tensors = iden_tensors.reshape(x_shape[-2], x_shape[-1], D, D)

        MPS_tensors = self.param("tensors", self.kernel_init, MPS_tensors_shape, self.param_dtype) + iden_tensors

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
        if self.log_mode:
            ψ = ψ.astype(dtype_complex(self.param_dtype))
            return jnp.log(ψ)
        else:
            return ψ


class DiagMPSLayer(nn.Module):
    bond_dim: int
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

        DiagMPS_tensors_shape = (L, d, D)
        iden_tensors = jnp.ones(DiagMPS_tensors_shape, dtype=self.param_dtype)

        DiagMPS_tensors = self.param("tensors", self.kernel_init, DiagMPS_tensors_shape, self.param_dtype) + iden_tensors

        def contract_tensor_diagonal(vec, tensor):
            return vec @ tensor

        out = vmap(vmap(contract_tensor_diagonal), (0, None))(x, DiagMPS_tensors)
        ψ = jnp.sum(jnp.prod(out, axis=-2), axis=-1)
        if self.log_mode:
            ψ = ψ.astype(dtype_complex(self.param_dtype))
            return jnp.log(ψ)
        else:
            return ψ


class DiagSBSLayer(nn.Module):
    num_strs: int = 2
    """The number of strings"""
    bond_dim: int = 3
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

        DiagSBS_tensors_shape = (self.num_strs, L, d, D)

        DiagSBS_tensors = self.param("tensors", self.kernel_init, DiagSBS_tensors_shape, self.param_dtype)

        # iden_tensors = jnp.ones(DiagSBS_tensors_shape, dtype=self.param_dtype)
        # DiagSBS_tensors = (
        #     self.param("tensors", self.kernel_init, DiagSBS_tensors_shape, self.param_dtype)
        #     + iden_tensors
        # )

        def contract_tensor_diagonal(vec, tensor):
            return vec @ tensor

        out = vmap(vmap(vmap(contract_tensor_diagonal), (0, None)), (None, 0))(x, DiagSBS_tensors)
        ψ = jnp.sum(jnp.prod(out, axis=-2), axis=-1)
        if self.log_mode:
            ψ = ψ.astype(dtype_complex(self.param_dtype))
            log_ψ = jnp.sum(jnp.log(ψ), axis=0)
            return log_ψ
        else:
            return ψ
