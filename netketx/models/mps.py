"""Matrix product states and matrix product density operators."""

import jax
import jax.numpy as jnp
from flax import linen as nn

from netketx.chains import Chains, as_paths, double, pack
from netketx.chains.kernels import diagonal

from ._base import DensityOperator, TensorNetwork, option
from ._chain import (
    closed_chain,
    closed_chain_mixed,
    contract,
    diagonal_chain,
    diagonal_chain_mixed,
    identity_offset,
    open_chain,
    open_chain_mixed,
)


def chain_network(tensors, paths, closed, dtype=None, impl="auto", mixed=False):
    """The ``Chains`` of tensors as ``chain()`` returns them, stacked along a leading axis.

    A chain of a density operator (``mixed``) has a Kraus axis. Its states are
    ``s * d + t`` for the row state ``s`` and the column state ``t``. With
    ``impl="diagonal"`` its states are instead the ``s`` of the elements ``rho(s, s)``,
    and a replaced state is one of the row, see ``chains.kernels.diagonal``.
    """
    tensors = tensors if closed else pack(*tensors)
    tensors = tensors.astype(dtype or tensors.dtype)
    if mixed and impl == "diagonal":
        return Chains(tensors, as_paths(paths), closed, diagonal)
    return Chains.build(double(tensors) if mixed else tensors, paths, closed, impl)


class _Chain(TensorNetwork):
    """One chain of site tensors, contracted by the function ``kernel``.

    Subclasses set ``kernel``, define the method ``chain``, which returns the
    tensors, and have the field ``bond_dim``.
    """

    log_mode: bool = option(False)
    """Whether to return the complex logarithm of the value."""

    def __call__(self, x):
        labels, batch_shape = self.labels(x)
        value = contract(self.kernel, self.chain(), *labels, log=self.log_mode)
        return value.reshape(batch_shape)


class _Matrices(_Chain):
    """A chain of matrices. Subclasses set ``closed`` and have the field ``L``."""

    @property
    def length(self):
        return self.hilbert.size if self.L is None else self.L

    def network(self, dtype=None, impl="auto"):
        """The ``netketx.chains.Chains`` that samplers, operators and drivers contract.

        Args:
            dtype: precision of its tensors, by default that of the parameters.
            impl: implementation of the contractions, see ``netketx.chains.kernels``.
        """
        tensors = jax.tree.map(lambda a: a[None], self.chain())
        path, mixed = range(self.length), bool(self.kraus)
        return chain_network(tensors, (path,), self.closed, dtype, impl, mixed)

    def bulk(self, name, sites):
        """Tensors [sites, d, D, D, *kraus], stored relative to `identity_offset`."""
        bonds = (self.bond_dim, self.bond_dim, *self.kraus)
        return self.tensor(
            name,
            (sites, self.hilbert.local_size, *bonds),
            identity_offset(bonds, self.bond_dim, self.param_dtype),
        )


class _Open(_Matrices):
    closed = False

    @nn.compact
    def chain(self):
        """Boundary tensors [d, D, *kraus] around the bulk [L - 2, d, D, D, *kraus]."""
        boundary = (self.hilbert.local_size, self.bond_dim, *self.kraus)
        left = self.tensor("left_tensors", boundary)
        right = self.tensor("right_tensors", boundary)
        return left, self.bulk("middle_tensors", self.length - 2), right


class _Periodic(_Matrices):
    closed = True

    @nn.compact
    def chain(self):
        """Site tensors of the whole chain, [L, d, D, D, *kraus]."""
        L = self.length
        period = L if self.symperiod is None else self.symperiod
        if period <= 0 or L % period:
            raise ValueError(f"symperiod={period} does not divide the length {L}.")
        cell = self.bulk("tensors", period)
        return jnp.tile(cell, (L // period, *(1,) * (cell.ndim - 1)))


class _Diagonal(_Chain):
    @nn.compact
    def chain(self):
        """The diagonals of the site matrices, [L, d, D, *kraus]."""
        hi = self.hilbert
        return self.tensor(
            "tensors", (hi.size, hi.local_size, self.bond_dim, *self.kraus)
        )


class MPSOpen(_Open):
    r"""A matrix product state with open boundary conditions,

    .. math:: \Psi(s_1, \dots, s_N) = l[s_1] A_2[s_2] \dots A_{N-1}[s_{N-1}] r[s_N] ,

    with a matrix :math:`A_i[s]` of dimension (bond_dim, bond_dim) for every local
    quantum number :math:`s` and vectors :math:`l[s]` and :math:`r[s]` at the ends.
    """

    kernel = staticmethod(open_chain)

    bond_dim: int
    """Bond dimension of the MPS tensors."""
    L: int | None = None
    """Length of the chain; by default the number of sites of ``hilbert``."""


class MPSPeriodic(_Periodic):
    r"""A matrix product state with periodic boundary conditions,

    .. math:: \Psi(s_1, \dots, s_N) = \mathrm{Tr} \left[ A_1[s_1] \dots A_N[s_N] \right] ,

    with a matrix :math:`A_i[s]` of dimension (bond_dim, bond_dim) for every local
    quantum number :math:`s`.
    """

    kernel = staticmethod(closed_chain)

    bond_dim: int
    """Bond dimension of the MPS tensors."""
    L: int | None = None
    """Length of the chain; by default the number of sites of ``hilbert``."""
    symperiod: int | None = None
    """Number of tensors in the unit cell that the chain repeats; by default every
    site has its own tensor."""


class DiagMPS(_Diagonal):
    r"""A matrix product state with diagonal matrices,

    .. math:: \Psi(s_1, \dots, s_N) = \sum_a \prod_i A_i[s_i]_a .
    """

    kernel = staticmethod(diagonal_chain)

    bond_dim: int
    """Bond dimension of the MPS tensors."""


class MPDOOpen(_Open, DensityOperator):
    r"""A matrix product density operator with open boundary conditions,

    .. math:: \rho(s, s') = T_1[s_1, s_1'] \dots T_N[s_N, s_N'] ,
        \quad T_i[s, s'] = \sum_k A_i[s]_k \otimes \overline{A_i[s']_k} ,

    where :math:`A_i[s]_k` is a matrix of dimension (bond_dim, bond_dim) in the bulk
    and a vector on the first and the last site. The sum over the kraus_dim values of
    :math:`k` makes :math:`\rho` positive semidefinite.
    """

    kernel = staticmethod(open_chain_mixed)

    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    L: int | None = None
    """Length of the chain; by default the number of sites of ``hilbert``."""


class MPDOPeriodic(_Periodic, DensityOperator):
    r"""A matrix product density operator with periodic boundary conditions,

    .. math:: \rho(s, s') = \mathrm{Tr} \left[ T_1[s_1, s_1'] \dots T_N[s_N, s_N'] \right] ,

    with the site matrices :math:`T_i` of `MPDOOpen`.
    """

    kernel = staticmethod(closed_chain_mixed)

    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
    L: int | None = None
    """Length of the chain; by default the number of sites of ``hilbert``."""
    symperiod: int | None = None
    """Number of tensors in the unit cell that the chain repeats; by default every
    site has its own tensor."""


class DiagMPDO(_Diagonal, DensityOperator):
    r"""A matrix product density operator with diagonal matrices,

    .. math:: \rho(s, s') = \sum_{a, b} \prod_i \sum_k
        A_i[s_i]_{a k} \overline{A_i[s_i']_{b k}} .
    """

    kernel = staticmethod(diagonal_chain_mixed)

    bond_dim: int
    """Bond dimension of the MPDO tensors."""
    kraus_dim: int = 2
    """Kraus dimension of the MPDO tensors."""
