"""Spin interactions on any lattice that decay with a power of the distance."""

from itertools import combinations

import netket as nk
import numpy as np

from .hamiltonians import _X, _Z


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
