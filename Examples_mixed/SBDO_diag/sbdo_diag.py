from typing import Any

import jax
from jax import numpy as jnp
from jax import vmap
from jax.nn.initializers import normal
from flax import linen as nn

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex


class DiagSBDO(nn.Module):
    r"""
    A String Bond Density Operator (SBDO) model with diagonal tensors.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 1
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self._L, self._d, self._D, self._Χ = L, d, D, Χ
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self.num_strings, L, d, D, Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

        # encountered numerical instability with the following initialization
        # self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)

        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)

        def select_tensor(tensor, indices):
            return jnp.take(tensor, indices, axis=0)

        selected_tensors_r = jax.vmap(select_tensor, (1, 1), 2)(self.tensors, qn_r)
        selected_tensors_c = jax.vmap(select_tensor, (1, 1), 2)(self.tensors, qn_c)

        def contract_tensors(up_tensor, down_tensor):
            return jnp.einsum("sik,mlk->sil", up_tensor, jnp.conj(down_tensor))

        def contract_all_tensors(all_tensors_r, all_tensors_c):
            return jax.vmap(contract_tensors)(all_tensors_r, all_tensors_c)

        contracted_tensors = jax.vmap(contract_all_tensors)(selected_tensors_r, selected_tensors_c)

        out = jnp.sum(jnp.prod(contracted_tensors, axis=2), axis=(2, 3))

        if self.log_mode:
            log_ρ = jnp.sum(jnp.log(out.astype(self.param_dtype_cplx)), axis=1)
            return log_ρ
        else:
            ρ = jnp.prod(out, axis=1)
            return ρ


class DiagSBDO_scan(nn.Module):
    r"""
    A String Bond Density Operator (SBDO) model with diagonal tensors.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 1
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self._L, self._d, self._D, self._Χ = L, d, D, Χ
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self.num_strings, L, d, D, Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

        # encountered numerical instability with the following initialization
        # self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        all_tensors = self.tensors
        x = jnp.atleast_2d(x)

        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)

        def select_tensor(tensor, index):
            return tensor[index]

        def select_all_tensors(all_tensors, indices):
            return jax.vmap(select_tensor)(all_tensors, indices)

        selected_tensors_r = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(all_tensors, qn_r)
        selected_tensors_c = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(all_tensors, qn_c)

        def contract_tensors(up_tensor, down_tensor):
            return jnp.einsum("mik,mlk->mil", up_tensor, jnp.conj(down_tensor))

        def contract_all_tensors(all_tensors_r, all_tensors_c):
            return jax.vmap(contract_tensors)(all_tensors_r, all_tensors_c)

        contracted_tensors = jax.vmap(contract_all_tensors)(selected_tensors_r, selected_tensors_c)

        edges = jnp.repeat(
            jnp.ones((self._D, self._D), dtype=self.param_dtype)[jnp.newaxis, :, :],
            contracted_tensors.shape[1],
            axis=0,
        )

        def trace_diagonal_mpdo(tensors, edge):
            def multiply_tensors(left_tensor, right_tensor):
                return jnp.multiply(left_tensor, right_tensor), None

            edge, _ = jax.lax.scan(multiply_tensors, edge, tensors)
            return jnp.sum(edge)

        out = vmap(vmap(trace_diagonal_mpdo), (0, None))(contracted_tensors, edges)
        if self.log_mode:
            log_ρ = jnp.sum(jnp.log(out.astype(self.param_dtype_cplx)), axis=0)
            return log_ρ
        else:
            ρ = jnp.prod(out, axis=0)
            return ρ
