from typing import Any

from flax import linen as nn
import jax
from jax import numpy as jnp
import numpy as np
from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex


class DiagMPS(nn.Module):
    r"""
    A diagonal Matrix Product State (MPS) for a quantum state of discrete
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
    kernel_init: NNInitFunc = normal(stddev=0.03)
    """the initializer for the MPS weights."""
    param_dtype: Any = np.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        self._L, self._d, self._D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # determine shape of unit cell
        unit_cell_shape = (self._L, self._d, self._D)
        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._L, self._d, self._D), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors
        # self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        # transform input to indices
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)

        def select_tensor(tensor, indices):
            return jnp.take(tensor, indices, axis=0)

        # selected_tensors = jax.vmap(select_tensor, (0, 1), 1)(self.tensors, qn_x)
        # ψ = jnp.sum(jnp.prod(selected_tensors, axis=-2), axis=-1)

        selected_tensors = jax.vmap(select_tensor, (0, 1), 0)(self.tensors, qn_x)
        ψ = jnp.sum(jnp.prod(selected_tensors, axis=-3), axis=-1)

        if self.log_mode:
            ψ = ψ.astype(self.param_dtype_cplx)
            log_ψ = jnp.log(ψ)
            return log_ψ
        else:
            return ψ


class DiagMPS_old(nn.Module):
    r"""
    A diagonal Matrix Product State (MPS) for a quantum state of discrete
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
    param_dtype: Any = np.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        self._L, self._d, self._D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # determine shape of unit cell
        unit_cell_shape = (self._L, self._d, self._D)

        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._L, self._d, self._D), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors
        # self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        # transform input to indices
        qn_x = self.hilbert.states_to_local_indices(x)

        def select_tensor(tensor, index):
            return tensor[index]

        def select_all_tensors(all_tensors, indices):
            return jax.vmap(select_tensor)(all_tensors, indices)

        selected_tensors = jax.vmap(select_all_tensors, (None, 0))(self.tensors, qn_x)
        ψ = jnp.sum(jnp.prod(selected_tensors, axis=-2), axis=-1)

        # def psi_all_tensors(all_tensor, indices):
        #     selected_tensor = jax.vmap(select_tensor)(all_tensor, indices)
        #     return jnp.sum(jnp.prod(selected_tensor, axis=-2), axis=-1)
        # ψ = jax.vmap(psi_all_tensors, (None, 0))(all_tensors, qn_x)

        if self.log_mode:
            ψ = ψ.astype(self.param_dtype_cplx)
            log_ψ = jnp.log(ψ)
            return log_ψ
        else:
            return ψ
