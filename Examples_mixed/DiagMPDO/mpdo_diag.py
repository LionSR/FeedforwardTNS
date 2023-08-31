from typing import Any

from flax import linen as nn
import jax
from jax import numpy as jnp
from jax import vmap
from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex


class DiagMPDO_take_einsum(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Bond dimension of the MPDO tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # determine shape of unit cell
        unit_cell_shape = (self._L, self._d, self._D, self._Χ)
        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._L, self._d, self._D, self._Χ), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)
        qn_r, qn_c = jax.numpy.split(qn_x, 2, axis=-1)

        def select_tensor(tensor, indices):
            # print the shape of tensor using f-strs
            # print(f"tensor.shape = {tensor.shape}")
            # print the shape of indices using f-strs
            # print(f"indices.shape = {indices.shape}")
            return jnp.take(tensor, indices, axis=0)

        selected_tensors_r = vmap(select_tensor, (0, 1), 1)(self.tensors, qn_r)
        selected_tensors_c = vmap(select_tensor, (0, 1), 1)(self.tensors, qn_c)
        # print(f"selected_tensors_r.shape = {selected_tensors_r.shape}")
        # print(f"selected_tensors_c.shape = {selected_tensors_c.shape}")

        contracted_tensors = jnp.einsum("bnik,bnlk->bnil", selected_tensors_r, jnp.conj(selected_tensors_c))
        # print(f"contracted_tensors.shape = {contracted_tensors.shape}")

        out = jnp.prod(contracted_tensors, axis=-3)
        # print(f"out.shape = {out.shape}")
        ρ = jnp.sum(out, axis=(-2, -1))
        # print(f"ρ.shape = {ρ.shape}")

        if self.log_mode:
            log_ρ = jnp.log(ρ.astype(self.param_dtype_cplx))
            return log_ρ
        else:
            return ρ


class DiagMPDO_select_einsum(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Bond dimension of the MPDO tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # determine shape of unit cell
        unit_cell_shape = (self._L, self._d, self._D, self._Χ)
        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._L, self._d, self._D, self._Χ), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)
        qn_r, qn_c = jax.numpy.split(qn_x, 2, axis=-1)

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        selected_tensors_r = vmap(select_all_tensors, (None, 0))(self.tensors, qn_r)
        selected_tensors_c = vmap(select_all_tensors, (None, 0))(self.tensors, qn_c)

        contracted_tensors = jnp.einsum("bnik,bnlk->bnil", selected_tensors_r, jnp.conj(selected_tensors_c))
        # print(f"contracted_tensors.shape = {contracted_tensors.shape}")

        out = jnp.prod(contracted_tensors, axis=-3)
        # print(f"out.shape = {out.shape}")
        ρ = jnp.sum(out, axis=(-2, -1))
        # print(f"ρ.shape = {ρ.shape}")

        if self.log_mode:
            log_ρ = jnp.log(ρ.astype(self.param_dtype_cplx))
            return log_ρ
        else:
            return ρ


class DiagMPDO_select_scan(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Bond dimension of the MPDO tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # determine shape of unit cell
        unit_cell_shape = (self._L, self._d, self._D, self._Χ)

        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._symperiod, self._d, self._D, self._Χ), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)

        ρ = vmap(self.contract_mpdo)(qn_x)

        if self.log_mode:
            log_ρ = jnp.log(ρ.astype(self.param_dtype_cplx))
            return log_ρ
        else:
            return ρ

    def contract_mpdo(self, qn):
        edge = jnp.ones((self._D, self._D), dtype=self.param_dtype)

        def scan_func(edge, pair):
            tensor, qn_r, qn_c = pair
            # tensor_contracted = tensor[qn_r, :] @ jnp.conj(tensor[qn_c, :]).T
            tensor_up = tensor[qn_r, :]
            tensor_down = tensor[qn_c, :]
            tensor_contracted = jnp.einsum("ik,lk->il", tensor_up, jnp.conj(tensor_down))
            # matrix = tensor_contracted.reshape(self._D, self._D)
            edge = jnp.multiply(edge, tensor_contracted)
            return edge, None

        qn_r, qn_c = jax.numpy.split(qn, 2, axis=-1)
        edge, _ = jax.lax.scan(scan_func, edge, (self.tensors, qn_r, qn_c))
        return jnp.sum(edge)


class DiagMPDO_select_scan2(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Bond dimension of the MPDO tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    def setup(self):
        self._L, self._d, self._D, self._Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # determine shape of unit cell
        unit_cell_shape = (self._L, self._d, self._D, self._Χ)

        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._symperiod, self._d, self._D, self._Χ), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        selected_tensors_r = vmap(select_all_tensors, (None, 0))(self.tensors, qn_r)
        selected_tensors_c = vmap(select_all_tensors, (None, 0))(self.tensors, qn_c)

        contracted_tensors = jnp.einsum("bnik,bnlk->bnil", selected_tensors_r, jnp.conj(selected_tensors_c))

        edges = jnp.repeat(
            jnp.ones((self._D, self._D), dtype=self.param_dtype)[jnp.newaxis, :, :],
            contracted_tensors.shape[0],
            axis=0,
        )

        def contract_mpdo(tensors, edge):
            def multiply_tensors(left_tensor, right_tensor):
                return jnp.multiply(left_tensor, right_tensor), None

            edge, _ = jax.lax.scan(multiply_tensors, edge, tensors)
            return jnp.sum(edge)

        ρ = vmap(contract_mpdo)(contracted_tensors, edges)

        if self.log_mode:
            log_ρ = jnp.log(ρ.astype(self.param_dtype_cplx))
            return log_ρ
        else:
            return ρ
