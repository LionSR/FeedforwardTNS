from typing import Any

from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc

from ._chain import closed_chain_mixed, contract, diagonal_chain_mixed, identity_offset
from .utils import _unit_cell_period, local_indices_mixed


def _tile(tensors, length):
    """Repeat the unit cell [period, ...] along the chain: [length, ...]."""
    return jnp.tile(tensors, (length // len(tensors),) + (1,) * (tensors.ndim - 1))


class MPDOPeriodicNK(nn.Module):
    r"""
    A Matrix Product Density Operator (MPDO) for a quantum mixed state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPDO is defined as
    .. math:: \rho(s_1,\dots s_N, s_1',\dots s_N') = \mathrm{Tr} \left[ A[s_1,s_1']\dots A[s_N, s_N'] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1, s_1']` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.

    Always returns the logarithm of the density matrix element.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    diag: bool = False
    """Whether or not to use diagonal matrices in the MPDO tensors."""
    symperiod: int | None = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPDO weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    def setup(self):
        d, D, Χ = self.hilbert.local_size, self.bond_dim, self.kraus_dim
        period = _unit_cell_period(self.hilbert.size, self.symperiod)
        if self.diag:
            # Only the diagonals of the matrices are stored.
            shape, offset = (period, d, D, Χ), 1
        else:
            shape = (period, d, D, D, Χ)
            offset = identity_offset(shape[2:], D, self.param_dtype)
        self.kernel = (
            self.param("tensors", self.kernel_init, shape, self.param_dtype) + offset
        )

    def __call__(self, x):
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        kernel = diagonal_chain_mixed if self.diag else closed_chain_mixed
        tensors = _tile(self.kernel, self.hilbert.size)
        return contract(kernel, tensors, s, t, log=True).reshape(batch_shape)


class DiagMPDONK(nn.Module):
    r"""
    An MPDO of diagonal matrices: the element is the product over the sites of
    :math:`\sum_k A[s_i, m, k] A^*[s_i', n, k]`, summed over both bonds m and n.

    Always returns the logarithm of the density matrix element.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    symperiod: int | None = None
    """
    Periodicity in the chain of MPDO tensors.
    The chain of MPDO tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPDO weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPDO are real or complex."""

    def setup(self):
        period = _unit_cell_period(self.hilbert.size, self.symperiod)
        shape = (period, self.hilbert.local_size, self.bond_dim, self.kraus_dim)
        self.tensors = (
            self.param("tensors", self.kernel_init, shape, self.param_dtype) + 1
        )

    def __call__(self, x):
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        tensors = _tile(self.tensors, self.hilbert.size)
        ρ = contract(diagonal_chain_mixed, tensors, s, t, log=True)
        return ρ.reshape(batch_shape)
