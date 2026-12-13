from netket.operator.spin import sigmax, sigmaz
import netket as nk
import numpy as np

# XY model
from collections.abc import Sequence
from netket.utils.types import DType

from netket.graph import AbstractGraph
from netket.operator import GraphOperator
from netket.hilbert import DiscreteHilbert


def quantum_ising(N, J=1.0, hx=-1.05, hz=0.5, pbc=False, jax_op=False):
    """
    The Hamiltonian of the quantum Ising model with transverse and tilted field
    """
    hi = nk.hilbert.Spin(s=1 / 2, N=N)
    ham = sum([hx * sigmax(hi, i) for i in range(N)])
    ham += sum([hz * sigmaz(hi, i) for i in range(N)])
    if pbc:
        ham += sum([J * sigmaz(hi, i) * sigmaz(hi, (i + 1) % N) for i in range(N)])
    else:
        ham += sum([J * sigmaz(hi, i) * sigmaz(hi, i + 1) for i in range(N - 1)])

    if jax_op:
        ham = ham.to_jax_operator()
    return ham, hi


def quantum_ising2D(L, J, h, pbc=False, jax_op=False):
    """
    The Hamiltonian of the quantum Ising model in two-dimensional lattice
    # h=3 is critical
    """
    g = nk.graph.Hypercube(length=L, n_dim=2, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
    ham_Ising = nk.operator.IsingJax if jax_op else nk.operator.Ising
    ham = ham_Ising(hilbert=hi, graph=g, J=J, h=h)
    return ham, hi


def heisenberg1D(N, pbc=False, sign_rule=True):
    """
    The Hamiltonian of the 1D Heisenberg model on a chain
    """
    g = nk.graph.Hypercube(length=N, n_dim=1, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
    ham = nk.operator.Heisenberg(hilbert=hi, graph=g, sign_rule=sign_rule)
    return ham, hi


def heisenberg2D(L, pbc=False, sign_rule=True):
    """
    The Hamiltonian of the 2D Heisenberg model on a square lattice
    """
    g = nk.graph.Hypercube(length=L, n_dim=2, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
    ham = nk.operator.Heisenberg(hilbert=hi, graph=g, sign_rule=sign_rule)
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
    exchange = np.array([[0, 0, 0, 0], [0, 0, 2, 0], [0, 2, 0, 0], [0, 0, 0, 0]])
    if isinstance(J, Sequence):
        if len(J) != max(graph.edge_colors) + 1:
            raise ValueError("Provide one coupling per edge colour.")
        bond_ops = [j * exchange for j in J]
        colors = list(range(len(J)))
    else:
        bond_ops, colors = [J * exchange], []
    return GraphOperator(hilbert, graph, bond_ops=bond_ops, bond_ops_colors=colors, dtype=dtype, acting_on_subspace=acting_on_subspace)
