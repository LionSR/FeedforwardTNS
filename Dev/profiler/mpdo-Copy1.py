from typing import Any, Optional

from flax import linen as nn
import jax
from jax import numpy as jnp
import numpy as np
from jax.nn.initializers import normal

from netket.hilbert import DiscreteHilbert, HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from typing import Optional

from functools import partial

# from nested_checkpoint_scan import nested_checkpoint_scan


class MPDOOpen(nn.Module):
    # class MPDOOpen(eqx.Module):
    r"""
    A Matrix Product Density Operator (MPDO) with open boundary conditions for a quantum mixed state of discrete
    degrees of freedom, wrapped as a Jax machine.

    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \sum_{\alpha_1, \dots, \alpha_{N-1}} A[s_1, s_1']^{\alpha_1} \dots A[s_N, s_N']^{\alpha_{N-1}},

    for arbitrary local quantum numbers :math:`s_i`, where :math:`A^{\alpha_i}[s_i, s_i']` is a tensor
    of dimensions (bdim, bdim), depending on the value of the local quantum number :math:`s_i` and the bond index :math:`\alpha_{i}` connecting the adjacent tensors.

    The open boundary conditions imply that there are no connections between the first and the last tensors:
    .. math:: A[s_1, s_1']^{\alpha_0} = A[s_N, s_N']^{\alpha_N} = \delta_{s_1, s_1'} \delta_{s_N, s_N'}
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    unroll: int = 1
    """the number of scan iterations to unroll within a single iteration of a loop."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self._L, self._d, self._D, self._Χ = L, d, D, Χ
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # iden_boundary_tensor = jnp.ones((d, D, Χ), dtype=self.param_dtype)
        # self.left_tensors = self.param("left_tensors", self.kernel_init, (d, D, Χ), self.param_dtype) + iden_boundary_tensor
        # self.right_tensors = self.param("right_tensors", self.kernel_init, (d, D, Χ), self.param_dtype) + iden_boundary_tensor

        self.left_tensors = self.param("left_tensors", self.kernel_init, (d, D, Χ), self.param_dtype)
        self.right_tensors = self.param("right_tensors", self.kernel_init, (d, D, Χ), self.param_dtype)

        # determine shape of unit cell
        unit_cell_shape = (L - 2, d, D, D, Χ)

        # define diagonal tensors with correct unit cell shape
        # iden_tensors = jnp.repeat(
        #     jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :],
        #     (L - 2) * d * Χ,
        #     axis=0,
        # )
        # iden_tensors = iden_tensors.reshape(L - 2, d, D, D, Χ)
        # self.middle_tensors = self.param("middle_tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

        self.middle_tensors = self.param("middle_tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)
        ρ = jax.vmap(self.trace_mpdo)(qn_x)
        return ρ

    def trace_mpdo(self, qn):
        qn_r, qn_c = jnp.split(qn, 2, axis=-1)

        left_edge = (
            jax.lax.dynamic_index_in_dim(self.left_tensors, jax.lax.index_in_dim(qn_r, 0, keepdims=False), keepdims=False)
            @ jnp.conj(jax.lax.dynamic_index_in_dim(self.left_tensors, jax.lax.index_in_dim(qn_c, 0, keepdims=False), keepdims=False)).T
        )
        right_edge = (
            jax.lax.dynamic_index_in_dim(self.right_tensors, jax.lax.index_in_dim(qn_r, self._L - 1, keepdims=False), keepdims=False)
            @ jnp.conj(jax.lax.dynamic_index_in_dim(self.right_tensors, jax.lax.index_in_dim(qn_c, self._L - 1, keepdims=False), keepdims=False)).T
        )

        # left_edge = jax.lax.dynamic_index_in_dim(self.left_tensors, qn_r[0], keepdims=False) @ jnp.conj(jax.lax.dynamic_index_in_dim(self.left_tensors, qn_c[0], keepdims=False)).T
        # right_edge = jax.lax.dynamic_index_in_dim(self.right_tensors, qn_r[self._L-1], keepdims=False) @ jnp.conj(jax.lax.dynamic_index_in_dim(self.right_tensors, qn_c[self._L-1], keepdims=False)).T

        # left_edge = self.left_tensors[qn_r[0], :] @ jnp.conj(self.left_tensors[qn_c[0], :]).T
        # right_edge = self.right_tensors[qn_r[-1], :] @ jnp.conj(self.right_tensors[qn_c[-1], :]).T

        # @jax.checkpoint
        # def scan_func(edge, pair):
        #     tensor, qn_r, qn_c = pair
        #     triangle_tensor = jnp.einsum("ijk,il->jkl", tensor[qn_r, :], edge)
        #     edge = jnp.einsum("jkl,lmk->jm", triangle_tensor, jnp.conj(tensor[qn_c, :]))
        #     return edge, None

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor, qn_r, qn_c = pair
            # tensor_r = tensor[qn_r, :]
            # tensor_c = jnp.conj(tensor[qn_c, :])
            tensor_r = jax.lax.dynamic_index_in_dim(tensor, qn_r, keepdims=False)
            tensor_c = jnp.conj(jax.lax.dynamic_index_in_dim(tensor, qn_c, keepdims=False))

            triangle_tensor = jnp.einsum("ijk,il->jkl", tensor_r, edge)
            edge = jnp.einsum("jkl,lmk->jm", triangle_tensor, tensor_c)

            # edge = jnp.einsum("ijk,il,lmk->jm", tensor_r, edge, tensor_c, optimize='optimal')

            return edge, None

        edge, _ = jax.lax.scan(
            scan_func,
            left_edge,
            (self.middle_tensors, jax.lax.slice_in_dim(qn_r, 1, self._L - 1), jax.lax.slice_in_dim(qn_c, 1, self._L - 1)),
            unroll=self.unroll,
        )

        # edge, _ = jax.lax.scan(scan_func, left_edge, (self.middle_tensors, qn_r[1:-1], qn_c[1:-1]), unroll=self.unroll)

        # edge, _ = nested_checkpoint_scan(scan_func, left_edge, (self.middle_tensors, qn_r[1:-1], qn_c[1:-1]), nested_lengths=[2, 2, 2, 2, 2, 2, 2])

        ρ = jnp.einsum("ij,ij->", edge, right_edge)
        return ρ
