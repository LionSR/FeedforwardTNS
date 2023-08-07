from typing import Any, Optional

from flax import linen as nn
import jax
from jax import numpy as jnp
from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex


class DiagMPDO(nn.Module):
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
    symperiod: Optional[bool] = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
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

        # determine shape of unit cell
        if self.symperiod is None:
            self._symperiod = L
        else:
            self._symperiod = self.symperiod

        if L % self._symperiod == 0 and self._symperiod > 0:
            unit_cell_shape = (self._symperiod, d, D, Χ)
        else:
            raise AssertionError("The number of degrees of freedom of the Hilbert space needs to be a multiple of the period of the MPS")

        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._symperiod, d, D, Χ), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        tensors = self.tensors

        # create all tensors in mps from unit cell
        all_tensors = jnp.tile(tensors, (self._L // self._symperiod, 1, 1, 1))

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

        selected_tensors_r = jax.vmap(select_tensor, (0, 1), 1)(all_tensors, qn_r)
        selected_tensors_c = jax.vmap(select_tensor, (0, 1), 1)(all_tensors, qn_c)
        # print(f"selected_tensors_r.shape = {selected_tensors_r.shape}")
        # print(f"selected_tensors_c.shape = {selected_tensors_c.shape}")

        def contract_tensors(up_tensor, down_tensor):
            return jnp.einsum("ik,lk->il", up_tensor, jnp.conj(down_tensor))

        def contract_all_tensors(all_tensors_r, all_tensors_c):
            return jax.vmap(contract_tensors)(all_tensors_r, all_tensors_c)

        contracted_tensors = jax.vmap(contract_all_tensors)(selected_tensors_r, selected_tensors_c)
        # print(f"contracted_tensors.shape = {contracted_tensors.shape}")

        out = jnp.prod(contracted_tensors, axis=1)
        # print(f"out.shape = {out.shape}")
        ρ = jnp.sum(out, axis=(1, 2))
        # print(f"ρ.shape = {ρ.shape}")

        if self.log_mode:
            log_ρ = jnp.log(ρ.astype(self.param_dtype_cplx))
            return log_ρ
        else:
            return ρ


class DiagMPDO_scan(nn.Module):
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
    symperiod: Optional[bool] = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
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

        # determine shape of unit cell
        if self.symperiod is None:
            self._symperiod = L
        else:
            self._symperiod = self.symperiod

        if L % self._symperiod == 0 and self._symperiod > 0:
            unit_cell_shape = (self._symperiod, d, D, Χ)
        else:
            raise AssertionError("The number of degrees of freedom of the Hilbert space needs to be a multiple of the period of the MPS")

        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._symperiod, d, D, Χ), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        tensors = self.tensors

        # create all tensors in mps from unit cell
        all_tensors = jnp.tile(tensors, (self._L // self._symperiod, 1, 1, 1))

        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)

        def trace_mpdo(qn):
            edge = jnp.ones((self._D, self._D), dtype=self.param_dtype)

            def scan_func(edge, pair):
                tensor, qn_r, qn_c = pair
                tensor_up = tensor[qn_r, :]
                tensor_down = tensor[qn_c, :]
                tensor_contracted = jnp.einsum("ik,lk->il", tensor_up, jnp.conj(tensor_down))
                # matrix = tensor_contracted.reshape(self._D, self._D)
                edge = jnp.multiply(edge, tensor_contracted)
                return edge, None

            qn_r, qn_c = jax.numpy.split(qn, 2, axis=-1)
            edge, _ = jax.lax.scan(scan_func, edge, (all_tensors, qn_r, qn_c))
            return jnp.sum(edge)

        ρ = jax.vmap(trace_mpdo)(qn_x)

        if self.log_mode:
            log_ρ = jnp.log(ρ.astype(self.param_dtype_cplx))
            return log_ρ
        else:
            return ρ


class DiagMPDO_netket(nn.Module):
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
    symperiod: Optional[bool] = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    def setup(self):
        L, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self._L, self._d, self._D, self._Χ = L, d, D, Χ
        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # determine shape of unit cell
        if self.symperiod is None:
            self._symperiod = L
        else:
            self._symperiod = self.symperiod

        if L % self._symperiod == 0 and self._symperiod > 0:
            unit_cell_shape = (self._symperiod, d, D, Χ)
        else:
            raise AssertionError("The number of degrees of freedom of the Hilbert space needs to be a multiple of the period of the MPS")

        # define diagonal tensors with correct unit cell shape
        iden_tensors = jnp.ones((self._symperiod, d, D, Χ), dtype=self.param_dtype)
        self.tensors = self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype) + iden_tensors

    def __call__(self, x):
        # create all tensors in mps from unit cell
        all_tensors = jnp.tile(self.tensors, (self._L // self._symperiod, 1, 1, 1))

        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        σr, σc = jax.numpy.split(x, 2, axis=-1)
        qn_r = self.hilbert.states_to_local_indices(σr)
        qn_c = self.hilbert.states_to_local_indices(σc)

        def select_tensor(tensor, index):
            return tensor[index]

        def select_all_tensors(all_tensors, indices):
            return jax.vmap(select_tensor)(all_tensors, indices)

        selected_tensors_r = jax.vmap(select_all_tensors, (None, 0))(all_tensors, qn_r)
        selected_tensors_c = jax.vmap(select_all_tensors, (None, 0))(all_tensors, qn_c)

        def contract_tensors(up_tensor, down_tensor):
            return jnp.einsum("ik,lk->il", up_tensor, jnp.conj(down_tensor))

        def contract_all_tensors(all_tensors_r, all_tensors_c):
            return jax.vmap(contract_tensors)(all_tensors_r, all_tensors_c)

        contracted_tensors = jax.vmap(contract_all_tensors)(selected_tensors_r, selected_tensors_c)

        edges = jnp.repeat(
            jnp.ones((self._D, self._D), dtype=self.param_dtype)[jnp.newaxis, :, :],
            contracted_tensors.shape[0],
            axis=0,
        )

        def trace_mpdo(tensors, edge):
            def multiply_tensors(left_tensor, right_tensor):
                return jnp.multiply(left_tensor, right_tensor), None

            edge, _ = jax.lax.scan(multiply_tensors, edge, tensors)
            return jnp.sum(edge)

        ρ = jax.vmap(trace_mpdo)(contracted_tensors, edges)

        if self.log_mode:
            log_ρ = jnp.log(ρ.astype(self.param_dtype_cplx))
            return log_ρ
        else:
            return ρ
