from typing import Any

from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc

from ._chain import (
    closed_chain_mixed,
    contract,
    diagonal_chain_mixed,
    identity_offset,
    open_chain_mixed,
)
from .utils import _unit_cell_period, local_indices_mixed


class MPDOPeriodic(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) with periodic boundary conditions for a quantum mixed state of discrete
    degrees of freedom, wrapped as a Jax machine.

    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \sum_{\alpha_1, \dots, \alpha_{N-1}} A^{\alpha_1}[s_1, s_1']
    \dots A^{\alpha_{N-1}}[s_N, s_N'] \dots A^{\alpha_N}[s_1, s_1'],

    for arbitrary local quantum numbers :math:`s_i`, where :math:`A^{\alpha_i}[s_i, s_i']` is a tensor
    of dimensions (bdim, bdim), depending on the value of the local quantum number :math:`s_i` and
    the bond index :math:`\alpha_{i}` connecting the adjacent tensors.

    The periodic boundary conditions imply that there are connections between the first and the last tensors:
    .. math:: A^{\alpha_N}[s_1, s_1'] = A^{\alpha_1}[s_1, s_1'] \delta_{s_N, s_N'}
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    L: int | None = None
    """Number of sites in the MPS chain (which can be used to re-define the length)."""
    symperiod: int | None = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    unroll: int = 1
    """Unused: the contraction chooses how many sites to advance per scan step."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""

    def setup(self):
        d, D, Χ = self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self._L = self.hilbert.size if self.L is None else self.L
        self._symperiod = _unit_cell_period(self._L, self.symperiod)
        shape = (self._symperiod, d, D, D, Χ)
        self.tensors = self.param(
            "tensors", self.kernel_init, shape, self.param_dtype
        ) + identity_offset((D, D, Χ), D, self.param_dtype)

    def chain(self):
        """Site tensors of the whole chain, [L, d, D, D, K]."""
        return jnp.tile(self.tensors, (self._L // self._symperiod, 1, 1, 1, 1))

    def __call__(self, x):
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        ρ = contract(closed_chain_mixed, self.chain(), s, t, log=self.log_mode)
        return ρ.reshape(batch_shape)


class MPDOOpen(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) with open boundary conditions for a quantum mixed state of discrete
    degrees of freedom, wrapped as a Jax machine.

    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \sum_{\alpha_1, \dots, \alpha_{N-1}}
    A[s_1, s_1']^{\alpha_1} \dots A[s_N, s_N']^{\alpha_{N-1}},

    for arbitrary local quantum numbers :math:`s_i`, where :math:`A^{\alpha_i}[s_i, s_i']` is a tensor
    of dimensions (bdim, bdim), depending on the value of the local quantum number :math:`s_i`
    and the bond index :math:`\alpha_{i}` connecting the adjacent tensors.

    The open boundary conditions imply that there are no connections between the first and the last tensors:
    .. math:: A[s_1, s_1']^{\alpha_0} = A[s_N, s_N']^{\alpha_N} = \delta_{s_1, s_1'} \delta_{s_N, s_N'}
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    local_size: int = 2
    """Size of the local degrees of freedom"""
    L: int | None = None
    """Number of sites in the MPS chain (which can be used to re-define the length)."""
    unroll: int = 1
    """Unused: the contraction chooses how many sites to advance per scan step."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        d, D, Χ = self.hilbert.local_size, self.bond_dim, self.kraus_dim
        L = self.hilbert.size if self.L is None else self.L
        init, dtype = self.kernel_init, self.param_dtype
        self.left_tensors = self.param("left_tensors", init, (d, D, Χ), dtype) + 1
        self.right_tensors = self.param("right_tensors", init, (d, D, Χ), dtype) + 1
        self.middle_tensors = self.param(
            "middle_tensors", init, (L - 2, d, D, D, Χ), dtype
        ) + identity_offset((D, D, Χ), D, dtype)

    def chain(self):
        """Boundary tensors [d, D, K] around the bulk tensors [L - 2, d, D, D, K]."""
        return self.left_tensors, self.middle_tensors, self.right_tensors

    def __call__(self, x):
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        ρ = contract(open_chain_mixed, self.chain(), s, t, log=self.log_mode)
        return ρ.reshape(batch_shape)


class DiagMPDO_take(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) with diagonal matrices,
    .. math:: \rho(s, s') = \sum_{a,b} \prod_i \sum_k A_i[s_i]_{a k} \overline{A_i[s_i']_{b k}} ,
    for arbitrary local quantum numbers :math:`s_i`.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    def setup(self):
        shape = (
            self.hilbert.size,
            self.hilbert.local_size,
            self.bond_dim,
            self.kraus_dim,
        )
        self.tensors = (
            self.param("tensors", self.kernel_init, shape, self.param_dtype) + 1
        )

    def __call__(self, x):
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        ρ = contract(diagonal_chain_mixed, self.tensors, s, t, log=self.log_mode)
        return ρ.reshape(batch_shape)


class DiagMPDO_scan(DiagMPDO_take):
    """Same state and parameters as :class:`DiagMPDO_take`."""

    unroll: int = 1
    """Unused: kept so existing configurations still construct."""


DiagMPDO = DiagMPDO_take
