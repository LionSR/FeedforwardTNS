from typing import Any

from flax import linen as nn
import jax
from jax import numpy as jnp
from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex


class MPSOpen_last(nn.Module):
    r"""
    An open Matrix Product State (MPS) for a quantum state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPS is defined as
    .. math:: \Psi(s_1,\dots s_N) = \mathrm{Tr} \left[ A[s_1]\dots A[s_N] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1]` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        L, d, D = self.L, self.local_size, self.bond_dim
        self._L, self._d, self._D = L, d, D
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_boundary_tensor = jnp.ones((D, d), dtype=self.param_dtype)
        self.left_tensors = self.param("left_tensors", self.kernel_init, (D, d), self.param_dtype) + iden_boundary_tensor
        self.right_tensors = self.param("right_tensors", self.kernel_init, (D, d), self.param_dtype) + iden_boundary_tensor

        # determine shape of unit cell
        unit_cell_shape = (L - 2, D, D, d)

        # iden_tensors = jnp.repeat(
        #     jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :],
        #     (L - 2) * d,
        #     axis=0,
        # )
        # iden_tensors = iden_tensors.reshape(L - 2, D, D, d)
        # self.middle_tensors = (
        #     self.param(
        #         "middle_tensors", self.kernel_init, unit_cell_shape, self.param_dtype
        #     )
        #     + iden_tensors
        # )

        self.middle_tensors = self.param("middle_tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)

        ψ = jax.vmap(self.trace_mps)(qn_x)
        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    def trace_mps(self, qn):
        edge = self.left_tensors[:, qn[0]]

        def scan_func(edge, pair):
            tensor, qn = pair
            # print(f"edge.shape: {edge.shape}, tensor.shape: {tensor.shape}", f"qn.shape: {qn.shape}")
            edge = edge @ tensor[..., qn]
            return edge, None

        edge, _ = jax.lax.scan(scan_func, edge, (self.middle_tensors, qn[1:-1]))
        psi = self.right_tensors[:, qn[-1]] @ edge
        return psi
