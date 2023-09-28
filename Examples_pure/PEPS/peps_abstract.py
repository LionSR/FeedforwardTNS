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


class AbstractPEPSOpen(nn.Module, ABC):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    eps: float = DEFAULT_EPS
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self._N, self._d, self._D = N, d, D
        L = isqrt(N)
        self._L = L

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        corner_shape = (d, D, D)
        iden_corner = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, ...], d, axis=0)
        iden_corner = iden_corner.reshape(corner_shape)

        self.left_up_corner = self.param("left_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.left_dn_corner = self.param("left_dn_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner
        self.right_dn_corner = self.param("right_dn_corner", self.kernel_init, corner_shape, self.param_dtype) + iden_corner

        border_shape = (L - 2, d, D, D, D)
        iden_border = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, ...], (L - 2) * d * D, axis=0)
        iden_border = iden_border.reshape(border_shape)
        self.up_border = self.param("up_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.left_border = self.param("left_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.right_border = self.param("right_border", self.kernel_init, border_shape, self.param_dtype) + iden_border
        self.dn_border = self.param("dn_border", self.kernel_init, border_shape, self.param_dtype) + iden_border

        grid_shape = (L - 2, L - 2, d, D, D, D, D)
        iden_grid = jnp.repeat(jnp.eye(D**2, dtype=self.param_dtype)[jnp.newaxis, :, :], (L - 2) * (L - 2) * d, axis=0)
        iden_grid = iden_grid.reshape(grid_shape)
        self.grid = self.param("grid", self.kernel_init, grid_shape, self.param_dtype) + iden_grid

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.reshape((-1, self._L, self._L))

        ψ = jax.vmap(self.contract_peps)(qn_x)
        ψ = ψ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    @abstractmethod
    def contract_peps(self, qn):
        pass


class PEPSOpenDummy(AbstractPEPSOpen):
    def contract_peps(self, qn):
        return 0
