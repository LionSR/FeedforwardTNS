from collections.abc import Sequence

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


def quantum_ising(N, J=1.0, hx=-1.05, hz=0.5, pbc=False, jax_op=False):
    """Tilted Ising chain. NetKet now defaults to JAX for either jax_op value."""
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


def quantum_ising2D(L, J, h, pbc=False, jax_op=False):
    """Square-lattice Ising model. The default operator already uses JAX."""
    g = nk.graph.Square(L, pbc=pbc)
    hi = nk.hilbert.Spin(s=0.5, N=g.n_nodes)
    return nk.operator.Ising(hi, graph=g, J=J, h=h), hi


def _heisenberg(graph, sign_rule):
    hi = nk.hilbert.Spin(s=0.5, N=graph.n_nodes)
    return nk.operator.Heisenberg(hi, graph=graph, sign_rule=sign_rule), hi


def heisenberg1D(N, pbc=False, sign_rule=True):
    return _heisenberg(nk.graph.Chain(N, pbc=pbc), sign_rule)


def heisenberg2D(L, pbc=False, sign_rule=True):
    return _heisenberg(nk.graph.Square(L, pbc=pbc), sign_rule)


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
