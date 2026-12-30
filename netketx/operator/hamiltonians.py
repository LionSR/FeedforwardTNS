"""Spin-1/2 Hamiltonians that NetKet lacks.

The square lattice with chirality is the model of Glasser et al., Phys. Rev. X 8,
011006 (2018), Eq. (35), with open boundaries.
"""

from collections import Counter
from collections.abc import Sequence
from itertools import combinations

import netket as nk
import numpy as np
from netket.graph import AbstractGraph
from netket.hilbert import DiscreteHilbert
from netket.operator import GraphOperator
from netket.utils.types import DType

_X = np.array([[0, 1], [1, 0]])
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1])
_ZZ = np.kron(_Z, _Z)
_EXCHANGE = (np.kron(_X, _X) + np.kron(_Y, _Y)).real
_DOT = _EXCHANGE + _ZZ
_CHI = sum(
    np.kron(a, np.kron(b, c) - np.kron(c, b))
    for a, b, c in ((_X, _Y, _Z), (_Y, _Z, _X), (_Z, _X, _Y))
)


def quantum_ising(N, J=1.0, hx=-1.05, hz=0.5, pbc=False):
    """Ising chain in a tilted field, and its Hilbert space."""
    hi = nk.hilbert.Spin(s=0.5, N=N)
    # Keep one bond per site on a ring, including the two-site convention.
    bonds = [(i, i + 1) for i in range(N - 1)]
    if pbc and N > 1:
        bonds.append((N - 1, 0))
    ham = nk.operator.LocalOperator(
        hi,
        [hx * _X + hz * _Z] * N + [J * _ZZ] * len(bonds),
        [(i,) for i in range(N)] + bonds,
        constant=J if pbc and N == 1 else 0,
    )
    return ham, hi


def XY(
    hilbert: DiscreteHilbert,
    graph: AbstractGraph,
    J: float | Sequence[float] = -1.0,
    dtype: DType | None = None,
    *,
    acting_on_subspace: list[int] | int | None = None,
):
    """Construct an XY operator, optionally with one coupling per edge colour."""
    if isinstance(J, Sequence):
        if len(J) != max(graph.edge_colors) + 1:
            raise ValueError("Provide one coupling per edge colour.")
        bond_ops = [j * _EXCHANGE for j in J]
        colors = list(range(len(J)))
    else:
        bond_ops, colors = [J * _EXCHANGE], []
    return GraphOperator(
        hilbert,
        graph,
        bond_ops=bond_ops,
        bond_ops_colors=colors,
        dtype=dtype,
        acting_on_subspace=acting_on_subspace,
    )


def long_range(graph, bond, alpha, field=None):
    """Σ_{i<j} ``bond`` / r_ij^α on spins 1/2, and their Hilbert space.

    r_ij is the Euclidean distance. ``bond`` is a 4 x 4 matrix. ``field`` adds a
    2 x 2 matrix on every site, or one matrix per site.
    """
    n = graph.n_nodes
    hi = nk.hilbert.Spin(s=0.5, N=n)
    # Use the actual bond strengths: NetKet's graph colours are labels, not weights.
    distances = graph.distances_euclidean()
    operators, sites = [], []
    if field is not None:
        operators.extend(np.broadcast_to(field, (n, 2, 2)))
        sites.extend((i,) for i in range(n))
    for i, j in combinations(range(n), 2):
        operators.append(bond / distances[i, j] ** alpha)
        sites.append((i, j))
    return nk.operator.LocalOperator(hi, operators, sites), hi


def rydberg(graph, Omega=1.0, Delta=0.0, V=1.0, alpha=6.0):
    """Σ_i (Ω X_i − Δ_i n_i) + Σ_{i<j} V n_i n_j / r_ij^α, and the Hilbert space.

    n = (1 + Z) / 2, and ``Delta`` is one number or one per site.
    """
    number = (np.eye(2) + _Z) / 2
    detuning = np.broadcast_to(Delta, (graph.n_nodes,))
    field = Omega * _X - detuning[:, None, None] * number
    return long_range(graph, V * np.kron(number, number), alpha, field)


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
