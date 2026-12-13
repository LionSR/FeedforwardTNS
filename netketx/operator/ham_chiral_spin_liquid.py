"""Open square lattice, Glasser et al., Phys. Rev. X 8, 011006 (2018), Eq. (35)."""

from itertools import combinations

import netket as nk
import numpy as np


def plaquette_triangles(L):
    """Four counterclockwise triples per plaquette, site (x, y) = x*L + y."""
    if L < 2:
        raise ValueError("The chiral square lattice requires L >= 2.")
    for x in range(L - 1):
        for y in range(L - 1):
            i = x * L + y
            yield from combinations((i, i + L, i + L + 1, i + 1), 3)


# Build the two local matrices once, not six products of extensive operators
# per triangle. All sites use the same local spin basis.
_X = np.array([[0, 1], [1, 0]])
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1])
_PAULI = (_X, _Y, _Z)
_DOT = sum(np.kron(a, a) for a in _PAULI).real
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
    hi = nk.hilbert.Spin(s=0.5, N=L * L, total_sz=total_sz, inverted_ordering=False)
    lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=False)
    heis = nk.operator.GraphOperator(hi, graph=lattice, bond_ops=[_DOT])
    return (J / 4) * heis + (Jc / 8) * obs_chiral(L, hi), hi, lattice
