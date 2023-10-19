from typing import Any
import jax.numpy as jnp
from jax import lax

from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from netket import nn as nknn


class DiagMPDOLayer(nn.Module):
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    @nn.compact
    def __call__(self, x):
        if jnp.ndim(x) == 5:
            x = lax.collapse(x, 1, 3)
        x_shape = x.shape

        L = x_shape[-3]
        d = x_shape[-1]
        D = self.bond_dim

        DiagMPS_tensors_shape = (L, d, D)

        # DiagMPS_tensors =  self.param("tensors", self.kernel_init, DiagMPS_tensors_shape, self.param_dtype)
        iden_tensors = jnp.ones(DiagMPS_tensors_shape, dtype=self.param_dtype)
        DiagMPS_tensors = self.param("tensors", self.kernel_init, DiagMPS_tensors_shape, self.param_dtype) + iden_tensors

        out = jnp.einsum("ijkl,jkm,jln->ijmn", x, DiagMPS_tensors, jnp.conj(DiagMPS_tensors))
        out_prod = jnp.prod(out, axis=-3)
        ρ = jnp.sum(out_prod, axis=(-1, -2))

        if self.log_mode:
            ρ = ρ.astype(dtype_complex(self.param_dtype))
            log_ρ = jnp.log(ρ)
            return log_ρ
        else:
            return ρ


class DiagSBDOLayer(nn.Module):
    num_strings: int = 2
    """The number of strings"""
    bond_dim: int = 2
    """Bond dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    @nn.compact
    def __call__(self, x):
        x_shape = x.shape
        # print(f"x.shape={x_shape}")
        if jnp.ndim(x) == 5:
            x = lax.collapse(x, 1, 3)
        x_shape = x.shape
        # print(f"x.shape={x.shape}")

        L = x_shape[-3]
        d = x_shape[-1]

        DiagSBS_tensors_shape = (self.num_strings, L, d, self.bond_dim)

        # print(f"DiagSBS_tensors_shape={DiagSBS_tensors_shape}")
        # DiagSBS_tensors = self.param("tensors", self.kernel_init, DiagSBS_tensors_shape, self.param_dtype)
        iden_tensors = jnp.ones(DiagSBS_tensors_shape, dtype=self.param_dtype)
        DiagSBS_tensors = self.param("tensors", self.kernel_init, DiagSBS_tensors_shape, self.param_dtype) + iden_tensors

        out = jnp.einsum("ijkl,sjkm,sjln->sijmn", x, DiagSBS_tensors, jnp.conj(DiagSBS_tensors))
        out_prod = jnp.prod(out, axis=-3)
        ρs = jnp.sum(out_prod, axis=(-1, -2))

        if self.log_mode:
            ρs = ρs.astype(dtype_complex(self.param_dtype))
            log_ρ = jnp.sum(jnp.log(ρs), axis=0)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=0)
            return ρ


class MixedDenseLayer(nn.Module):
    features: int = 2
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x):
        if jnp.ndim(x) == 5:
            x = lax.collapse(x, 1, 3)
        x_shape = x.shape

        D = x_shape[-1]
        L = x_shape[-3]

        kernel_shape = (self.features, L, D)
        # ones_kernel = jnp.ones(kernel_shape, dtype=self.param_dtype)
        kernel = self.param(
            "kernel",
            self.kernel_init,
            kernel_shape,
            self.param_dtype,
        ) # + ones_kernel
        

        ρs = jnp.einsum("bicd,sic,sid->bs", x, kernel, jnp.conj(kernel))
        # ρs = nknn.cosh(ρs)
        if self.log_mode:
            ρs = ρs.astype(dtype_complex(self.param_dtype))
            log_ρ = jnp.sum(jnp.log(ρs), axis=-1)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=-1)
            return ρ
