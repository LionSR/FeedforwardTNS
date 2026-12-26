from typing import Any

import jax
from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc

from netketx.chains import Chains, as_paths, double, pack
from netketx.chains.kernels import diagonal

from ._chain import (
    closed_chain,
    contract,
    diagonal_chain,
    open_chain,
)
from .utils import _unit_cell_period, local_indices


def chain_network(tensors, paths, closed, dtype=None, impl="auto", mixed=False):
    """``Chains`` from chains stacked along a leading axis, as they come from ``chain()``.

    A chain of a density matrix (``mixed``) has a Kraus leg. Its states are ``s * d + t`` for the row state
    ``s`` and the column state ``t``. With ``impl="diagonal"`` its states are instead the ``s`` of the
    elements ``rho(s, s)``, and a replaced state is one of the row, see ``chains.kernels.diagonal``.
    """
    tensors = tensors if closed else pack(*tensors)
    tensors = tensors.astype(dtype or tensors.dtype)
    if mixed and impl == "diagonal":
        return Chains(tensors, as_paths(paths), closed, diagonal)
    return Chains.build(double(tensors) if mixed else tensors, paths, closed, impl)


def single_chain_network(module, closed, dtype=None, impl="auto", mixed=False):
    """``chain_network`` of the one chain of an MPS or MPDO, which runs through the sites in order."""
    path = range(module.hilbert.size if module.L is None else module.L)
    tensors = jax.tree.map(lambda a: a[None], module.chain())
    return chain_network(tensors, (path,), closed, dtype, impl, mixed)


class MPSPeriodic(nn.Module):
    r"""
    A periodic Matrix Product State (MPS) for a quantum state of discrete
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
    L: int | None = None
    """Number of sites in the MPS chain (which can be used to re-define the length)."""
    symperiod: int | None = None
    """
    Periodicity in the chain of MPS tensors.
    The chain of MPS tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        d, D = self.hilbert.local_size, self.bond_dim
        self._L = self.hilbert.size if self.L is None else self.L
        self._symperiod = _unit_cell_period(self._L, self.symperiod)
        shape = (self._symperiod, d, D, D)
        self.tensors = self.param(
            "tensors", self.kernel_init, shape, self.param_dtype
        ) + jnp.eye(D, dtype=self.param_dtype)

    def chain(self):
        """Site tensors of the whole chain, [L, d, D, D]."""
        return jnp.tile(self.tensors, (self._L // self._symperiod, 1, 1, 1))

    def network(self, dtype=None, impl="auto"):
        """What the sampler, operator and driver for strings contract, in the precision ``dtype``."""
        return single_chain_network(self, True, dtype, impl)

    def __call__(self, x):
        labels, batch_shape = local_indices(self.hilbert, x)
        ψ = contract(closed_chain, self.chain(), labels, log=self.log_mode)
        return ψ.reshape(batch_shape)


class MPSOpen(nn.Module):
    r"""
    An open Matrix Product State (MPS) for a quantum state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPS is defined as
    .. math:: \Psi(s_1,\dots s_N) = l[s_1] A[s_2]\dots A[s_{N-1}] r[s_N] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_i]` is a matrix
    of dimension (bdim,bdim) and :math:`l[s_1]`, :math:`r[s_N]` are vectors.
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Bond dimension of the MPS tensors."""
    L: int | None = None
    """Number of sites in the MPS chain (which can be used to re-define the length)."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.float64
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    def setup(self):
        d, D = self.hilbert.local_size, self.bond_dim
        L = self.hilbert.size if self.L is None else self.L
        init, dtype = self.kernel_init, self.param_dtype
        self.left_tensors = self.param("left_tensors", init, (d, D), dtype) + 1
        self.right_tensors = self.param("right_tensors", init, (d, D), dtype) + 1
        self.middle_tensors = self.param(
            "middle_tensors", init, (L - 2, d, D, D), dtype
        ) + jnp.eye(D, dtype=dtype)

    def chain(self):
        """Boundary vectors [d, D] around the bulk tensors [L - 2, d, D, D]."""
        return self.left_tensors, self.middle_tensors, self.right_tensors

    def network(self, dtype=None, impl="auto"):
        """What the sampler, operator and driver for strings contract, in the precision ``dtype``."""
        return single_chain_network(self, False, dtype, impl)

    def __call__(self, x):
        labels, batch_shape = local_indices(self.hilbert, x)
        ψ = contract(open_chain, self.chain(), labels, log=self.log_mode)
        return ψ.reshape(batch_shape)


class DiagMPS(nn.Module):
    r"""
    A Matrix Product State with diagonal matrices,
    .. math:: \Psi(s_1,\dots s_N) = \sum_a \prod_i A_i[s_i]_a ,
    for arbitrary local quantum numbers :math:`s_i`.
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
        shape = (self.hilbert.size, self.hilbert.local_size, self.bond_dim)
        self.tensors = (
            self.param("tensors", self.kernel_init, shape, self.param_dtype) + 1
        )

    def __call__(self, x):
        labels, batch_shape = local_indices(self.hilbert, x)
        ψ = contract(diagonal_chain, self.tensors, labels, log=self.log_mode)
        return ψ.reshape(batch_shape)
