"""Open square lattice, Glasser et al., Phys. Rev. X 8, 011006 (2018), Eq. (35)."""

from collections import Counter
from itertools import combinations

import netket as nk
import numpy as np

from .hamiltonians import _DOT, _X, _Y, _Z


def plaquette_triangles(L):
    """Four counterclockwise triples per plaquette, site (x, y) = x*L + y."""
    if L < 2:
        raise ValueError("The chiral square lattice requires L >= 2.")
    for x in range(L - 1):
        for y in range(L - 1):
            i = x * L + y
            yield from combinations((i, i + L, i + L + 1, i + 1), 3)


def chiral_exchange_weights(L: int, graph) -> dict[tuple[int, int], int]:
    """Count exchange slots of the square CSL without constructing operator rows.

    Use the open nearest-neighbor graph returned by `chiral_spin_liquid`.
    For nonzero Heisenberg and chiral terms each bond contributes one slot
    per unlike pair and each triangle contributes one per unlike edge.
    With the term decomposition here, weighting native ExchangeRule by these
    counts gives the Hamiltonian proposal conditioned on changing spins.
    This counts slots, not the magnitude of the summed matrix element.
    """
    weights = Counter(tuple(sorted(edge)) for edge in graph.edges())
    for triangle in plaquette_triangles(L):
        weights.update(combinations(sorted(triangle), 2))
    return dict(sorted(weights.items()))


_CHI = sum(
    np.kron(a, np.kron(b, c) - np.kron(c, b))
    for a, b, c in ((_X, _Y, _Z), (_Y, _Z, _X), (_Z, _X, _Y))
)


def Si_dot_Sj_cross_Sk(hi, i, j, k):
    """Legacy normalization: the triple product of Pauli matrices, not S."""
    return nk.operator.LocalOperator(hi, _CHI, [i, j, k])


def obs_chiral(L, hi):
    """Sum of oriented Pauli triples. Divide by 8 for spin-1/2 chirality."""
    if hi.size != L * L:
        raise ValueError("Hilbert space size must equal L**2.")
    triples = list(plaquette_triangles(L))
    return nk.operator.LocalOperator(hi, [_CHI] * len(triples), triples)


def chiral_spin_liquid(L=10, J=1.0, Jc=1.0, total_sz=0.0):
    """Return H, spin Hilbert space and graph. Use total_sz=None for all sectors."""
    hi = nk.hilbert.Spin(s=0.5, N=L * L, total_sz=total_sz)
    lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=False)
    heis = nk.operator.GraphOperator(hi, graph=lattice, bond_ops=[_DOT])
    return (J / 4) * heis + (Jc / 8) * obs_chiral(L, hi), hi, lattice
