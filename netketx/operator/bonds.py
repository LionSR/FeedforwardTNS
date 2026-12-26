"""Nearest-neighbour operators on an open chain as one matrix per bond."""

import numpy as np
from netket.operator import DiscreteOperator, IsingJax, LocalOperatorJax
from netket.utils.dispatch import dispatch
from scipy.sparse import issparse


def _on_bonds(hilbert, terms, constant):
    """Add up (sites, matrix) terms, or return None if one does not fit on a bond."""
    n, d = hilbert.size, hilbert.local_size
    if n < 2:
        return None
    eye = np.eye(d)
    bonds = []
    for sites, matrix in terms:
        if len(sites) == 1:
            (i,) = sites
            # The last site has no bond to its right.
            pair = (eye, matrix) if i == n - 1 else (matrix, eye)
            bonds.append((min(i, n - 2), np.kron(*pair)))
        elif len(sites) == 2 and abs(sites[0] - sites[1]) == 1:
            matrix = matrix.reshape(d, d, d, d)
            if sites[0] > sites[1]:
                matrix = matrix.transpose(1, 0, 3, 2)
            bonds.append((min(sites), matrix.reshape(d * d, d * d)))
        else:
            return None
    bonds.append((0, constant * np.eye(d * d)))
    total = np.zeros((n - 1, d * d, d * d), np.result_type(*(m for _, m in bonds)))
    for i, matrix in bonds:
        total[i] += matrix
    return total.reshape(n - 1, d, d, d, d)


@dispatch
def bond_matrices(operator: DiscreteOperator):
    """Matrices h with ``operator`` = Σᵢ hᵢ, where hᵢ acts on the sites i and i + 1.

    The shape is [size - 1, d, d, d, d], with the row labels of the two sites before
    the column labels. Returns None if the operator is not known to have this form.
    """
    return


@dispatch
def bond_matrices(operator: LocalOperatorJax):  # noqa: F811
    # Products of NetKet operators store sparse matrices.
    matrices = (m.toarray() if issparse(m) else m for m in operator.operators)
    terms = zip(operator.acting_on, matrices, strict=True)
    return _on_bonds(operator.hilbert, terms, operator.constant)


@dispatch
def bond_matrices(operator: IsingJax):  # noqa: F811
    hilbert = operator.hilbert
    # IsingJax compares the local states and does not use their values.
    z = np.diag([-1, 1])
    field = -np.asarray(operator.h) * (1 - np.eye(2))
    coupling = np.asarray(operator.J) * np.kron(z, z)
    terms = [((i,), field) for i in range(hilbert.size)]
    terms += [(tuple(edge), coupling) for edge in operator.edges.tolist()]
    return _on_bonds(hilbert, terms, 0)
