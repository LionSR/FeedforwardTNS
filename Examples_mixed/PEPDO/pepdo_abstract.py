from abc import ABC, abstractmethod

from typing import Any

from flax import linen as nn
import jax
from jax import numpy as jnp

from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from math import isqrt


DEFAULT_EPS = 1e-12


class AbstractPEPDOOpen(nn.Module, ABC):
    hilbert: HomogeneousHilbert
    bond_dim: int
    kraus_dim: int
    eps: float = DEFAULT_EPS
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        L = isqrt(N)
        self._N, self._d, self._D, self._Χ = N, d, D, Χ
        self._L = L

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        corner_shape = (d, D, D, Χ)
        iden_corner = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :], d * Χ, axis=0)
        iden_corner = iden_corner.reshape(corner_shape)
        self.left_up_corner = self.param("left_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.left_dn_corner = self.param("left_dn_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_dn_corner = self.param("right_dn_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner

        border_shape = (L - 2, d, D, D, D, Χ)
        iden_border = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :], (L - 2) * d * D * Χ, axis=0)
        iden_border = iden_border.reshape(border_shape)
        self.up_border = self.param("up_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.left_border = self.param("left_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.right_border = self.param("right_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.dn_border = self.param("dn_border", self.kernel_init, border_shape, self.param_dtype) + iden_border

        grid_shape = (L - 2, L - 2, d, D, D, D, D, Χ)
        iden_grid = jnp.repeat(jnp.eye(D**2, dtype=self.param_dtype)[jnp.newaxis, :, :], (L - 2) * (L - 2) * d * Χ, axis=0)
        iden_grid = iden_grid.reshape(grid_shape)
        self.grid = self.param("grid", self.kernel_init, (L - 2, L - 2, d, D, D, D, D, Χ), self.param_dtype) + iden_grid

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)

        qn_r, qn_c = jax.numpy.split(qn_x, 2, axis=-1)

        qn_r = qn_r.reshape(-1, self._L, self._L)
        qn_c = qn_c.reshape(-1, self._L, self._L)

        ρ = jax.vmap(self.contract_pepdo)(qn_r, qn_c)
        ρ = ρ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ρ.astype(self.param_dtype_cplx))
        else:
            return ρ

    @abstractmethod
    def contract_pepdo(self, qn_r, qn_c):
        pass


class PEPDOOpenDummy(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        return 0
