from typing import Union
from flax import linen as nn

import jax.numpy as jnp

from jax import vmap
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex


class DiagSBS_take(nn.Module):
    """
    The DiagSBS class represents a String Bond State (SBS) model with diagonal tensors.
    It uses multiple strings and diagonal MPDO tensors to compute the state.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 2
    """The number of strings"""
    bond_dim: Union[float, int] = 2
    """Bond dimension of the MPDO tensors."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        self._N, self._d, self._D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_tensors = jnp.ones((self.num_strings, self._N, self._d, self._D), dtype=self.param_dtype)
        self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, self._N, self._d, self._D), self.param_dtype) + iden_tensors
        # self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, self._N, self._d, self._D), self.param_dtype)

    def __call__(self, x: Array):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)

        def select_tensor(tensor, indices):
            return jnp.take(tensor, indices, axis=1)

        selected_tensors = vmap(select_tensor, (1, 1), 2)(self.all_tensors, qn_x)

        out = jnp.sum(jnp.prod(selected_tensors, axis=-2), axis=-1)

        if self.log_mode:
            out = out.astype(self.param_dtype_cplx)
            log_ψ = jnp.sum(jnp.log(out), axis=0)
            return log_ψ
        else:
            ψ = jnp.prod(out, axis=0)
            return ψ


class DiagSBS_vmap(nn.Module):
    """
    The DiagSBS class represents a String Bond State (SBS) model with diagonal tensors.
    It uses multiple strings and diagonal MPDO tensors to compute the state.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 2
    """The number of strings"""
    bond_dim: Union[float, int] = 2
    """Bond dimension of the MPDO tensors."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        self._N, self._d, self._D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_tensors = jnp.ones((self.num_strings, self._N, self._d, self._D), dtype=self.param_dtype)
        self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, self._N, self._d, self._D), self.param_dtype) + iden_tensors
        # self.all_tensors = self.param("tensors", self.kernel_init, (self.num_strings, self._N, self._d, self._D), self.param_dtype)

    def __call__(self, x: Array):
        x = jnp.atleast_2d(x)
        qn_x = self.hilbert.states_to_local_indices(x)

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        # selected_tensors = vmap(vmap(select_all_tensors, (0, None)), (None, 0))(self.all_tensors, qn_x)
        # out = jnp.sum(jnp.prod(selected_tensors, axis=-2), axis=-1)

        selected_tensors = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(self.all_tensors, qn_x)
        out = jnp.sum(jnp.prod(selected_tensors, axis=-2), axis=-1)

        # def psi_all_tensors(all_tensors, indices):
        #     return jnp.sum(
        #         jnp.prod(vmap(vmap(select_tensor), (0, None))(all_tensors, indices), axis=-2),
        #         axis=-1,
        #     )

        # out = vmap(psi_all_tensors, (None, 0))(self.all_tensors, qn_x)

        if self.log_mode:
            out = out.astype(self.param_dtype_cplx)
            # log_ψ = jnp.sum(jnp.log(out), axis=-1)
            log_ψ = jnp.sum(jnp.log(out), axis=0)
            return log_ψ
        else:
            # ψ = jnp.prod(out, axis=-1)
            ψ = jnp.prod(out, axis=0)
            return ψ
