from typing import Any

from flax import linen as nn

import jax
import jax.numpy as jnp
from jax import vmap
from jax.nn.initializers import normal

from netket.utils.types import NNInitFunc
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex

from math import isqrt


class Lines2DSBSOpen(nn.Module):
    """
    The LinesSBSOpen class represents a String Bond State (SBS) model.
    It combines multiple MPSOpen instances, each corresponding to a
    horizontal and vertical string of sites, and computes the
    resulting state as a sum of the individual MPSOpen states.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    param_dtype: Any = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wave-function."""

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        L = isqrt(N)
        self._N, self._d, self._D, self._L = N, d, D, L
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_boundary_tensor = jnp.ones((L, d, D), dtype=self.param_dtype)
        self.left_tensors_horizontal = self.param("left_tensors_horizontal", self.kernel_init, (L, D, d), self.param_dtype) + iden_boundary_tensor
        self.right_tensors_horizontal = self.param("right_tensors_horizontal", self.kernel_init, (L, D, d), self.param_dtype) + iden_boundary_tensor
        self.left_tensors_vertical = self.param("left_tensors_vertical", self.kernel_init, (L, D, d), self.param_dtype) + iden_boundary_tensor
        self.right_tensors_vertical = self.param("right_tensors_vertical", self.kernel_init, (L, D, d), self.param_dtype) + iden_boundary_tensor

        # determine shape of unit cell
        unit_cell_shape = (L - 2, L, D, D, d)
        self.middle_tensors_horizontal = self.param("middle_tensors_horizontal", self.kernel_init, unit_cell_shape, self.param_dtype)
        self.middle_tensors_vertical = self.param("middle_tensors_vertical", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.reshape(x_shape[0], self._L, self._L)

        log_ψ = 0.0
        log_ψ += vmap(self.trace_LinesSBS_horizontal)(qn_x)
        log_ψ += vmap(self.trace_LinesSBS_vertical)(qn_x)  # Transpose qn_x for vertical direction
        return log_ψ

    def trace_LinesSBS_horizontal(self, qn):
        def select_edge(edge, qn):
            return edge[:, qn]

        qn_left_horizontal = qn[:, 0]
        qn_right_horizontal = qn[:, -1]
        left_edge_horizontal = vmap(select_edge)(self.left_tensors_horizontal, qn_left_horizontal)
        right_edge_horizontal = vmap(select_edge)(self.right_tensors_horizontal, qn_right_horizontal)

        def select_middle(edge, qn):
            return edge[:, :, qn]

        def scan_func(edge, pair):
            tensor, qn = pair
            # tensor shape: (L,D,D,d)
            # qn shape: (L)
            selected_tensor = vmap(select_middle)(self.tensor, qn)
            # selected tenosor shape: (L,D,D)
            # edge shape: (L,D,D)
            edge = jnp.einsum("ijk,ikl->ijl", edge, selected_tensor)
            return edge, None

        edge_horizontal, _ = jax.lax.scan(scan_func, left_edge_horizontal, (self.middle_tensors_horizontal, qn[:, 1:-1]))
        psi_horizontal = edge_horizontal @ right_edge_horizontal
        return psi_horizontal

    def trace_LinesSBS_vertical(self, qn):
        qn = qn.T

        def select_edge(edge, qn):
            return edge[:, qn]

        qn_left_vertical = qn[:, 0]
        qn_right_vertical = qn[:, -1]
        left_edge_vertical = vmap(select_edge)(self.left_tensors_vertical, qn_left_vertical)
        right_edge_vertical = vmap(select_edge)(self.right_tensors_vertical, qn_right_vertical)

        def select_middle(edge, qn):
            return edge[:, :, qn]

        def scan_func(edge, pair):
            tensor, qn = pair
            # tensor shape: (L,D,D,d)
            # qn shape: (L)
            selected_tensor = vmap(select_middle)(self.tensor, qn)
            # selected tenosor shape: (L,D,D)
            # edge shape: (L,D,D)
            edge = jnp.einsum("ijk,ikl->ijl", edge, selected_tensor)
            return edge, None

        edge_vertical, _ = jax.lax.scan(scan_func, left_edge_vertical, (self.middle_tensors_vertical, qn[:, 1:-1]))
        psi_vertical = edge_vertical @ right_edge_vertical
        return psi_vertical
