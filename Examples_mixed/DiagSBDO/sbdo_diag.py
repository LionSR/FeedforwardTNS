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
    num_strings: int = 2
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self.num_strings, self._L, self._d, self._D, self._Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype)
        self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

        # encountered numerical instability with the following initialization
        # self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        # print(f"x.shape = {x.shape}")

        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)
        # print(f"qn_r.shape = {qn_r.shape}")
        # print(f"qn_c.shape = {qn_c.shape}")

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        # selected_tensors_r = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(self.all_tensors, qn_r)
        # selected_tensors_c = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(self.all_tensors, qn_c)

        selected_tensors_r = vmap(vmap(select_all_tensors, (0, None)), (None, 0))(self.all_tensors, qn_r)
        selected_tensors_c = vmap(vmap(select_all_tensors, (0, None)), (None, 0))(self.all_tensors, qn_c)

        # print(f"selected_tensors_r.shape = {selected_tensors_r.shape}")
        # print(f"selected_tensors_c.shape = {selected_tensors_c.shape}")

        # einsum_patten = "sbnik,sbnlk->sbnil"
        einsum_patten = "bsnik,bsnlk->bsnil"
        contracted_tensors = jnp.einsum(einsum_patten, selected_tensors_r, jnp.conj(selected_tensors_c))
        # print(f"contracted_tensors.shape = {contracted_tensors.shape}")

        ρs = jnp.sum(jnp.prod(contracted_tensors, axis=-3), axis=(-2, -1))
        # print(f"ρs.shape = {ρs.shape}")

        # axis = 0
        axis = -1
        if self.log_mode:
            ρs = ρs.astype(self.param_dtype_cplx)
            log_ρ = jnp.sum(jnp.log(ρs), axis=axis)
            # log_ρ = log_ρ.reshape(x_shape[:-1])
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=axis)
            # ρ = ρ.reshape(x_shape[:-1])
            # print(f"ρ.shape = {ρ.shape}")
            return ρ


class DiagSBDO_take(nn.Module):
    r"""
    A String Bond Density Operator (SBDO) model with diagonal tensors.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self._L, self._d, self.num_strings, self._D, self._Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype)
        self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

        # encountered numerical instability with the following initialization
        # self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        # print(f"x.shape = {x.shape}")

        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)
        # print(f"qn_r.shape = {qn_r.shape}")
        # print(f"qn_c.shape = {qn_c.shape}")

        qn_r = qn_r.swapaxes(0, 1)
        qn_c = qn_c.swapaxes(0, 1)

        # def select_tensor(tensor, indices):
        #     return jnp.take(tensor, indices, axis=0)

        def select_tensor(tensor, index):
            # print(f"tensor.shape = {tensor.shape}")
            # print(f"index.shape = {index.shape}")
            # print(f"tensor[index, :].shape = {tensor[index, :].shape}")
            return tensor[index, :]

        # selected_tensors_r = jax.vmap(select_tensor, (0, 1), 1)(self.all_tensors, qn_r)
        # selected_tensors_c = jax.vmap(select_tensor, (0, 1), 1)(self.all_tensors, qn_c)

        selected_tensors_r = jax.vmap(select_tensor, (0, 0), 1)(self.all_tensors, qn_r)
        selected_tensors_c = jax.vmap(select_tensor, (0, 0), 1)(self.all_tensors, qn_c)

        # print(f"selected_tensors_r.shape = {selected_tensors_r.shape}")
        # print(f"selected_tensors_c.shape = {selected_tensors_c.shape}")

        # einsum_patten = "sbnik,sbnlk->sbnil"
        # einsum_patten = "bsnik,bsnlk->bsnil"
        contracted_tensors = jnp.einsum("bnsik,bnslk->bnsil", selected_tensors_r, jnp.conj(selected_tensors_c))
        # print(f"contracted_tensors.shape = {contracted_tensors.shape}")

        ρs = jnp.sum(jnp.prod(contracted_tensors, axis=1), axis=(-2, -1))
        # ρs = jnp.sum(jnp.prod(contracted_tensors, axis=2), axis=(-2, -1))
        # print(f"ρs.shape = {ρs.shape}")

        # axis = 0
        axis = -1
        if self.log_mode:
            ρs = ρs.astype(self.param_dtype_cplx)
            log_ρ = jnp.sum(jnp.log(ρs), axis=axis)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=axis)
            # print(f"ρ.shape = {ρ.shape}")
            return ρ


class DiagSBDO_take2(nn.Module):
    r"""
    A String Bond Density Operator (SBDO) model with diagonal tensors.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self._L, self._d, self.num_strings, self._D, self._Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype) / (self._D**2)
        self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

        # encountered numerical instability with the following initialization
        # self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        # print(f"x.shape = {x.shape}")

        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)
        # print(f"qn_r.shape = {qn_r.shape}")
        # print(f"qn_c.shape = {qn_c.shape}")

        def select_tensor(tensor, indices):
            return jnp.take(tensor, indices, axis=0)

        selected_tensors_r = jax.vmap(select_tensor, (0, 1), 1)(self.all_tensors, qn_r)
        selected_tensors_c = jax.vmap(select_tensor, (0, 1), 1)(self.all_tensors, qn_c)

        # print(f"selected_tensors_r.shape = {selected_tensors_r.shape}")
        # print(f"selected_tensors_c.shape = {selected_tensors_c.shape}")

        contracted_tensors = jnp.einsum("bsnik,bsnlk->bsnil", selected_tensors_r, jnp.conj(selected_tensors_c))
        # print(f"contracted_tensors.shape = {contracted_tensors.shape}")

        # ρs = jnp.sum(jnp.prod(contracted_tensors, axis=1), axis=(2, 3))
        ρs = jnp.sum(jnp.prod(contracted_tensors, axis=1), axis=(-2, -1))
        # print(f"ρs.shape = {ρs.shape}")

        # axis = 0
        axis = -1
        if self.log_mode:
            ρs = ρs.astype(self.param_dtype_cplx)
            log_ρ = jnp.sum(jnp.log(ρs), axis=axis)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=axis)
            # print(f"ρ.shape = {ρ.shape}")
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
    num_strings: int = 2
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self._L, self._d, self.num_strings, self._D, self._Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype) / (self._D**2)
        self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

        # encountered numerical instability with the following initialization
        # self.all_tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        # print(f"x.shape = {x.shape}")

        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)
        # print(f"qn_r.shape = {qn_r.shape}")
        # print(f"qn_c.shape = {qn_c.shape}")

        ρs = jax.vmap(self.trace_diag_sbdo)(qn_r, qn_c)

        axis = -1
        if self.log_mode:
            ρs = ρs.astype(self.param_dtype_cplx)
            log_ρ = jnp.sum(jnp.log(ρs), axis=axis)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=axis)
            # print(f"ρ.shape = {ρ.shape}")
            return ρ

    def trace_diag_sbdo(self, qn_r, qn_c):
        edge = jnp.ones((self.num_strings, self._D, self._D), dtype=jnp.float64)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor, qn_r, qn_c = pair
            tensor_up = tensor[qn_r, :]
            tensor_down = tensor[qn_c, :]
            tensor_contracted = jnp.einsum("sik,slk->sil", tensor_up, jnp.conj(tensor_down))
            edge = jnp.multiply(edge, tensor_contracted)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, edge, (self.all_tensors, qn_r, qn_c))
        return jnp.sum(edge, axis=(-2, -1))
