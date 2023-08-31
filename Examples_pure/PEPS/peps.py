from typing import Any, Optional

from flax import linen as nn
import jax
from jax import numpy as jnp
import numpy as np
from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from math import isqrt


class PEPSOpen(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    Lx: Optional[int] = None
    Ly: Optional[int] = None
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self._N, self._d, self._D = N, d, D
        if self.Lx is None and self.Ly is None:
            L = isqrt(N)
            Lx = L
            Ly = L
            self._L = L
            self._Lx = Lx
            self._Ly = Ly

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # Left up corner
        self.left_up_corner_tensor = self.param("left_up_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Up border
        self.up_border_tensors = self.param("up_border", self.kernel_init, (Lx - 2, d, D, D, D), self.param_dtype)

        # Right up corner
        self.right_up_corner_tensor = self.param("right_up_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Left border
        self.left_border_tensors = self.param("left_border", self.kernel_init, (Ly - 2, d, D, D, D), self.param_dtype)

        # Right border
        self.right_border_tensors = self.param("right_border", self.kernel_init, (Ly - 2, d, D, D, D), self.param_dtype)

        # Left down corner
        self.left_down_corner_tensor = self.param("left_down_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Down border
        self.down_border_tensors = self.param("down_border", self.kernel_init, (Lx - 2, d, D, D, D), self.param_dtype)

        # Right down corner
        self.right_down_corner_tensor = self.param("right_down_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Grid
        self.grid_tensors = self.param("grid", self.kernel_init, (Lx - 2, Ly - 2, d, D, D, D, D), self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)

        ψ = jax.vmap(self.contract_peps)(qn_x)
        ψ = ψ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    def contract_peps(self, qn):
        return 0

    def contract_mps(left_tensors, right_tensors, middle_tensors, qn):
        edge = left_tensors[qn[0], :]

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor, qn = pair
            edge = edge @ tensor[qn, :]
            return edge, None

        edge, _ = jax.lax.scan(scan_func, edge, (middle_tensors, qn[1:-1]))
        psi = right_tensors[qn[-1], :] @ edge

        return psi

    def contract_mpdo(left_tensors, right_tensors, middle_tensors, qn):
        qn_r, qn_c = jnp.split(qn, 2, axis=-1)
        left_edge = left_tensors[qn_r[0], :] @ jnp.conj(left_tensors[qn_c[0], :]).T
        right_edge = right_tensors[qn_r[-1], :] @ jnp.conj(right_tensors[qn_c[-1], :]).T

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor, qn_r, qn_c = pair
            triangle_tensor = jnp.einsum("ijk,il->jkl", tensor[qn_r, :], edge)
            edge = jnp.einsum("jkl,lmk->jm", triangle_tensor, jnp.conj(tensor[qn_c, :]))
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (middle_tensors, qn_r[1:-1], qn_c[1:-1]))

        rho = jnp.einsum("ij,ij->", edge, right_edge)
        return rho
