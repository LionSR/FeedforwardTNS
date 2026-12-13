"""Power-law spin interactions at unit lattice spacing."""

from itertools import combinations

import netket as nk
import numpy as np

from .hamiltonians import _DOT, _EXCHANGE, _X, _Z, _ZZ


def _power_law(graph, bond, alpha, field=None):
    """Use actual bond strengths: NetKet graph colours are labels, not weights."""
    n = graph.n_nodes
    hi = nk.hilbert.Spin(s=0.5, N=n)
    distances = graph.distances_euclidean()
    operators, sites = [], []
    if field is not None:
        operators.extend(np.broadcast_to(field, (n, 2, 2)))
        sites.extend((i,) for i in range(n))
    for i, j in combinations(range(n), 2):
        operators.append(bond / distances[i, j] ** alpha)
        sites.append((i, j))
    return nk.operator.LocalOperator(hi, operators, sites), hi


def _field(hx, hz):
    return hx * _X if hz is None else hx * _X + hz * _Z


def long_range_Ising1D(L, hx=1.0, hz=1.0, J=1.0, alpha=2.0, pbc=False):
    return _power_law(nk.graph.Chain(L, pbc=pbc), J * _ZZ, alpha, _field(hx, hz))


def long_range_Ising2D(L, hx=1.0, hz=1.0, J=1.0, alpha=2.0, pbc=False):
    return _power_law(nk.graph.Square(L, pbc=pbc), J * _ZZ, alpha, _field(hx, hz))


def long_range_XY1D(N, hx=1.0, hz=1.0, J=1.0, alpha=2.0, pbc=False):
    return _power_law(nk.graph.Chain(N, pbc=pbc), J * _EXCHANGE, alpha, _field(hx, hz))


def long_range_XY2D(L, hx=1.0, hz=None, J=1.0, alpha=2.0, pbc=False):
    return _power_law(nk.graph.Square(L, pbc=pbc), J * _EXCHANGE, alpha, _field(hx, hz))


def _rydberg(graph, drive, Delta, V, alpha):
    number = (np.eye(2) + _Z) / 2
    detuning = np.broadcast_to(0.0 if Delta is None else Delta, (graph.n_nodes,))
    field = drive * _X - detuning[:, None, None] * number
    return _power_law(graph, V * np.kron(number, number), alpha, field)


def long_range_Rydberg1D(N, Omega=1.0, Delta=None, V=1.0, alpha=6.0, pbc=False):
    """Ω X − Δ n plus V n_i n_j / r^α, with n = (1 + Z) / 2."""
    return _rydberg(nk.graph.Chain(N, pbc=pbc), Omega, Delta, V, alpha)


def long_range_Rydberg2D(L, Omega=1.0, Delta=1.0, V=1.0, alpha=6, pbc=False):
    """As in 1D but retaining the square lattice's Ω X / 2 drive convention."""
    return _rydberg(nk.graph.Square(L, pbc=pbc), Omega / 2, Delta, V, alpha)


def long_range_heisenberg1D(N, J=1.0, alpha=6, pbc=False):
    return _power_law(nk.graph.Chain(N, pbc=pbc), J * _DOT, alpha)


def long_range_heisenberg2D(L, J=1.0, alpha=6, pbc=False):
    return _power_law(nk.graph.Square(L, pbc=pbc), J * _DOT, alpha)
