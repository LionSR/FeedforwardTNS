"""Nearest-neighbour operators on an open chain as one matrix per bond."""

import numpy as np

from netketx._terms import local_terms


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


def bond_matrices(operator):
    """Matrices h with ``operator`` = Σᵢ hᵢ, where hᵢ acts on the sites i and i + 1.

    The shape is [size - 1, d, d, d, d], with the row labels of the two sites before
    the column labels. Returns None if the operator is not known to have this form.
    """
    split = local_terms(operator)
    return None if split is None else _on_bonds(operator.hilbert, *split)
