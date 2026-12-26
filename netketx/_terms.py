"""The local terms of NetKet's operators in one form."""

import numpy as np
from netket.operator import AbstractOperator
from netket.operator._hamiltonian import SpecialHamiltonian
from netket.operator._ising.base import IsingBase
from netket.operator._local_operator.base import LocalOperatorBase
from netket.utils.dispatch import dispatch
from scipy.sparse import issparse


@dispatch
def local_terms(operator: AbstractOperator):
    """The terms of a sum of local operators and its constant, on the host.

    Returns:
        A list of pairs (sites, matrix) and a number. The matrix has the row labels ``s`` of
        ``<s|O|t>`` first, and the first of the ``sites`` changes slowest. None if the operator is not
        known to be a sum of local terms. Register a method for an operator of your own.
    """
    return


@dispatch
def local_terms(operator: LocalOperatorBase):  # noqa: F811
    # Products of NetKet operators store sparse matrices.
    matrices = (
        m.toarray() if issparse(m) else np.asarray(m) for m in operator.operators
    )
    sites = (tuple(map(int, sites)) for sites in operator.acting_on)
    return list(zip(sites, matrices, strict=True)), operator.constant


@dispatch
def local_terms(operator: SpecialHamiltonian):  # noqa: F811
    return local_terms(operator.to_local_operator())


@dispatch
def local_terms(operator: IsingBase):  # noqa: F811
    # The conversion of NetKet adds up one operator per term, which takes a second for 256 sites.
    # Ising operators compare the local states and do not use their values.
    z = np.diag([-1, 1])
    field = -np.asarray(operator.h) * (1 - np.eye(2))
    coupling = np.asarray(operator.J) * np.kron(z, z)
    terms = [((i,), field) for i in range(operator.hilbert.size)]
    terms += [(tuple(edge), coupling) for edge in np.asarray(operator.edges).tolist()]
    return terms, 0
