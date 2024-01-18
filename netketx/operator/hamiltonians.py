from netket.operator.spin import sigmax, sigmaz
import netket as nk
import numpy as np

# XY model
from typing import List, Sequence, Union
from netket.utils.types import DType

from netket.graph import AbstractGraph
from netket.operator._graph_operator import GraphOperator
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


class XY(GraphOperator):
    r"""
    The XY hamiltonian on a lattice.
    """

    def __init__(
        self,
        hilbert: DiscreteHilbert,
        graph: AbstractGraph,
        J: Union[float, Sequence[float]] = -1.0,
        dtype: DType = None,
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
            dtype: Data type of the matrix elements.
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
            ],
            dtype=self.dtype,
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
            dtype=dtype,
            acting_on_subspace=acting_on_subspace,
        )

    @property
    def J(self) -> float:
        """The coupling strength."""
        return self._J

    def __repr__(self):
        return f"XY(J={self._J}; dim={self.hilbert.size})"
