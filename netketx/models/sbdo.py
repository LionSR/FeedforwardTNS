from typing import Any
import warnings

import igraph as ig
from flax import linen as nn
import jax
from jax import numpy as jnp
import numpy as np
from jax import vmap
from jax.nn.initializers import normal

from netket.utils import deprecate_dtype
from netket.graph import AbstractGraph, Chain
from netket.hilbert import AbstractHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from .mpdo import MPDOPeriodic, MPDOOpen_triangle
from .orderings import get_orderings_2d_mixed


class SnakeSBDOOpen(nn.Module):
    """
    The SnakeSBDOOpen class represents a String Bond Density Operator (SBDO) model.
    It combines multiple MPDOOpen_triangle instances, each corresponding to a 
    different snake ordering of sites, and computes the
    resulting state as a sum of the individual MPDOOpen_triangle states.
    """
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of snake orderings (MPDOOpen instances) to use."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    
    def setup(self):
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim
        Χ = self.kraus_dim

        self.mpdo_list = [
            MPDOOpen_triangle(
                hilbert=self.hilbert,
                bond_dim=D,
                kraus_dim=Χ,
                param_dtype=self.param_dtype,
            )
            for _ in range(self.num_strings)
        ]

        self.orderings = get_orderings_2d_mixed(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        log_ρ = 0.0
        for mpdo, ordering in zip(self.mpdo_list, self.orderings):
            log_ρ += mpdo(x[:, ordering])

        return log_ρ

        # x_orderings = [x[:, ordering] for ordering in self.orderings]
        # return sum(mpdo(x_ordered) for mpdo, x_ordered in zip(self.mpdo_list, x_orderings))


class SnakeSBDOPeriodic(nn.Module):
    """
    The SnakeSBDOPeriodic class represents a String Bond Density Operator (SBDO) model
    with periodic boundary conditions. It combines multiple MPDOPeriodic instances, each 
    corresponding to a different snake ordering of sites, and computes the
    resulting state as a sum of the individual MPDOPeriodic states.
    """
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 2
    """The number of snake orderings (MPDOPeriodic instances) to use."""
    param_dtype: Any = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    
    def setup(self):
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim
        Χ = self.kraus_dim

        self.mpdo_list = [
            MPDOPeriodic(
                hilbert=self.hilbert,
                bond_dim=D,
                kraus_dim=Χ,
                param_dtype=self.param_dtype,
            )
            for _ in range(self.num_strings)
        ]

        self.orderings = get_orderings_2d_mixed(N)

    def __call__(self, x):
        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        log_ρ = 0.0
        for mpdo, ordering in zip(self.mpdo_list, self.orderings):
            log_ρ += mpdo(x[:, ordering])

        return log_ρ



class SBDODiagonal(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPDO tensors."""
    kraus_dim: int
    """Purification dimension of the MPDO tensors."""
    num_strings: int = 1
    """The number of strings"""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    def setup(self):
        L = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim
        Χ = self.kraus_dim

        self._L = L
        self._d = d
        self._D = D
        self._Χ = Χ

        # define diagonal tensors with correct unit cell shape
        unit_cell_shape = (self.num_strings, L, d, D, Χ)
        iden_tensors = jnp.ones(unit_cell_shape, dtype=self.param_dtype)
        self.tensors = (
            self.param("tensors", self.kernel_init, unit_cell_shape, self.param_dtype)
            + iden_tensors
        )

    def __call__(self, x):
        all_tensors = self.tensors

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

        selected_tensors_r = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(
            all_tensors, qn_r
        )
        selected_tensors_c = vmap(vmap(select_all_tensors, (None, 0)), (0, None))(
            all_tensors, qn_c
        )

        def contract_tensors(up_tensor, down_tensor):
            return jnp.einsum("mik,mlk->mil", up_tensor, jnp.conj(down_tensor))

        def contract_all_tensors(all_tensors_r, all_tensors_c):
            return jax.vmap(contract_tensors)(all_tensors_r, all_tensors_c)

        contracted_tensors = jax.vmap(contract_all_tensors)(
            selected_tensors_r, selected_tensors_c
        )

        edges = jnp.repeat(
            jnp.ones((self._D, self._D), dtype=self.param_dtype)[jnp.newaxis, :, :],
            contracted_tensors.shape[1],
            axis=0,
        )

        def trace_mpdo(tensors, edge):
            def multiply_tensors(left_tensor, right_tensor):
                return jnp.multiply(left_tensor, right_tensor), None

            edge, _ = jax.lax.scan(multiply_tensors, edge, tensors)
            return jnp.sum(edge)

        ρ = jax.vmap(jax.vmap(trace_mpdo), (0, None))(contracted_tensors, edges)
        ρ = ρ.astype(dtype_complex(self.param_dtype))
        log_ρ = jnp.sum(jnp.log(ρ), axis=0)
        return log_ρ
