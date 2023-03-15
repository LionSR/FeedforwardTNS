from netket.operator.spin import sigmax, sigmay, sigmaz
import netket as nk
import numpy as np


def quantum_ising(N, hx=-1.05, hz=0.5, J=1.0, pbc=False):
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
    return ham, hi


def quantum_ising2D(L, h, pbc=False):
    """
    The Hamiltonian of the quantum Ising model in two-dimensional lattice
    """
    g = nk.graph.Hypercube(length=L, n_dim=2, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
    ham = nk.operator.Ising(hilbert=hi, graph=g, h=h)  # h=3 is critical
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
    N = L * L
    hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
    ham = nk.operator.Heisenberg(hilbert=hi, graph=g, sign_rule=sign_rule)
    return ham, hi


# XY model
from typing import List, Sequence, Union

from netket.graph import AbstractGraph, Graph
from netket.operator._graph_operator import GraphOperator
from netket.hilbert import AbstractHilbert


class XY(GraphOperator):
    r"""
    The XY hamiltonian on a lattice.
    """

    def __init__(
        self,
        hilbert: AbstractHilbert,
        graph: AbstractGraph,
        J: Union[float, Sequence[float]] = -1.0,
        *,
        acting_on_subspace: Union[List[int], int] = None,
    ):
        """
        Constructs an XY operator given a hilbert space and a graph providing the
        connectivity of the lattice.

        Args:
            hilbert: Hilbert space the operator acts on.
            graph: The graph upon which this hamiltonian is defined.
            J: The strength of the coupling. Default is 1.
               Can pass a sequence of coupling strengths with coloured graphs:
               edges of colour n will have coupling strength J[n]
            acting_on_subspace: Specifies the mapping between nodes of the graph and
                Hilbert space sites, so that graph node :code:`i ∈ [0, ..., graph.n_nodes - 1]`,
                corresponds to :code:`acting_on_subspace[i] ∈ [0, ..., hilbert.n_sites]`.
                Must be a list of length `graph.n_nodes`. Passing a single integer :code:`start`
                is equivalent to :code:`[start, ..., start + graph.n_nodes - 1]`.

        Examples:
         Constructs a ``XY`` operator for a 1D system.

            >>> import netket as nk
            >>> g = nk.graph.Hypercube(length=20, n_dim=1, pbc=True)
            >>> hi = nk.hilbert.Spin(s=0.5, N=g.n_nodes)
            >>> op = XY(hilbert=hi, graph=g)
            >>> print(op)
            XY(J=1.0; dim=20)
        """
        if isinstance(J, Sequence):
            # check that the number of Js matches the number of colours
            assert len(J) == max(graph.edge_colors) + 1

        self._J = J

        exchange = np.array(
            [
                [0, 0, 0, 0],
                [0, 0, 2, 0],
                [0, 2, 0, 0],
                [0, 0, 0, 0],
            ]
        )

        if isinstance(J, Sequence):
            bond_ops = [J[i] * exchange for i in range(len(J))]
            bond_ops_colors = list(range(len(J)))
        else:
            bond_ops = [J * exchange]
            bond_ops_colors = []

        super().__init__(
            hilbert,
            graph,
            bond_ops=bond_ops,
            bond_ops_colors=bond_ops_colors,
            acting_on_subspace=acting_on_subspace,
        )

    @property
    def J(self) -> float:
        """The coupling strength."""
        return self._J

    def __repr__(self):
        return f"XY(J={self._J}; dim={self.hilbert.size})"


sx = sigmax
sy = sigmay
sz = sigmaz


def Si_dot_Sj_cross_Sk(hi, i, j, k):
    return (
        sx(hi, i) * (sy(hi, j) * sz(hi, k) - sz(hi, j) * sy(hi, k))
        + sy(hi, i) * (sz(hi, j) * sx(hi, k) - sx(hi, j) * sz(hi, k))
        + sz(hi, i) * (sx(hi, j) * sy(hi, k) - sy(hi, j) * sx(hi, k))
    )


def chiral_spin_liquid(L=10, total_sz=0.0):
    """
    The Hamiltonian of the chiral spin liquid model on a square lattice
    """
    hi = nk.hilbert.Spin(s=1 / 2, N=L * L, total_sz=total_sz)
    lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=False)

    sz_sz = np.array(
        [
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1],
        ]
    )
    exchange = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 2, 0],
            [0, 2, 0, 0],
            [0, 0, 0, 0],
        ]
    )
    heis_term = sz_sz + exchange

    ham_heis = nk.operator.GraphOperator(hi, bond_ops=[heis_term], graph=lattice)

    triangle_listA = []
    triangle_listB = []
    triangle_listC = []
    triangle_listD = []
    for i in range(0, L - 1):
        for j in range(L - 1):
            triangle_i = i * 4 + j
            triangle_listA.append([triangle_i + 1, triangle_i + L, triangle_i + L + 1])
            triangle_listB.append([triangle_i, triangle_i + L, triangle_i + L + 1])
            triangle_listC.append([triangle_i, triangle_i + L + 1, triangle_i + 1])
            triangle_listD.append([triangle_i, triangle_i + L, triangle_i + 1])

    ham_tri = sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listA])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listB])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listC])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listD])

    triangle_listA = [[i * 4 + j + 1, i * 4 + j + L, i * 4 + j + L + 1] for i in range(0, L - 1) for j in range(L - 1)]
    triangle_listB = [[i * 4 + j, i * 4 + j + L, i * 4 + j + L + 1] for i in range(0, L - 1) for j in range(L - 1)]
    triangle_listC = [[i * 4 + j, i * 4 + j + L + 1, i * 4 + j + 1] for i in range(0, L - 1) for j in range(L - 1)]
    triangle_listD = [[i * 4 + j, i * 4 + j + L, i * 4 + j + 1] for i in range(0, L - 1) for j in range(L - 1)]

    ham_tri = sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for triangle in (triangle_listA + triangle_listB + triangle_listC + triangle_listD) for i, j, k in triangle])


    ham = 1 / 4 * ham_heis + 1 / 8 * ham_tri
    return ham, hi, lattice
