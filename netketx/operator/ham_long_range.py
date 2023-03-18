from netket.operator.spin import sigmax, sigmay, sigmaz
import netket as nk
import numpy as np


sx = np.array([[0, 1], [1, 0]])
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]])

sx_sx = np.kron(sx, sx)
sy_sy = np.kron(sy, sy)
# sz_sz = np.kron(sz, sz)

sz_sz = np.array([
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1],])
exchange = np.array([
        [0, 0, 0, 0],
        [0, 0, 2, 0],
        [0, 2, 0, 0],
        [0, 0, 0, 0],])
sm = np.array([[0, 1], [0, 0]])
sp = np.array([[0, 0], [1, 0]])

# sz_sz = np.kron(sz, sz)


def distance_1d(i, j, N, pbc):
    """
    Calculate the distance between sites i and j in a 1D chain with periodic boundary conditions (pbc=True) or open boundary conditions (pbc=False).
    """
    if pbc:
        return min(abs(i - j), N - abs(i - j))
    else:
        return abs(i - j)


def distance_2d(pos1, pos2, L, pbc):
    if pbc:
        dx = min((pos1[0] - pos2[0]) % L, (pos2[0] - pos1[0]) % L)
        dy = min((pos1[1] - pos2[1]) % L, (pos2[1] - pos1[1]) % L)
    else:
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
    return np.sqrt(dx ** 2 + dy ** 2)

def index_2d(x, y, L):
    return x * L + y

def index_to_coord(index, L):
    return index // L, index % L


def long_range_Ising1D(L, hx=1.0, hz=1.0, J=1.0, alpha=2.0, pbc=False):
    """
    The Hamiltonian of the one-dimensional long-range transverse field Ising model
    """
    graph = nk.graph.Chain(length=L, pbc=pbc)
    hi = nk.hilbert.Spin(s=0.5, N=L)

    edges = [(i, j) for i in range(L) for j in range(i + 1, L)]
    weights = [1 / distance_1d(i, j, L, pbc) ** alpha for i, j in edges]

    weighted_graph = nk.graph.Graph(edges=edges, edge_colors=weights)
    
    sigmax_matrix = hx * sx
    sigmaz_matrix = hz * sz if hz is not None else None

    site_ops = [sigmax_matrix]
    if sigmaz_matrix is not None:
        site_ops.append(sigmaz_matrix)

    ham = nk.operator.GraphOperator(
        hilbert=hi,
        graph=weighted_graph,
        site_ops=site_ops,
        bond_ops=[sz_sz],
    )

    return ham, hi


def long_range_Ising2D(L, hx=1.0, hz=1.0, J=1.0, alpha=2.0, pbc=False):
    """
    The Hamiltonian of the two-dimensional long-range Ising model
    """
    graph = nk.graph.Grid(length=[L, L], pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=L * L)

    positions = [(x, y) for x in range(L) for y in range(L)]
    edges = [(i, j) for i in range(L * L) for j in range(i + 1, L * L) if distance_2d(positions[i], positions[j], L, pbc) > 0]
    weights = [1 / distance_2d(positions[i], positions[j], L, pbc) ** alpha for i, j in edges]

    weighted_graph = nk.graph.Graph(edges=edges, edge_colors=weights)
        
    sigmax_matrix = hx * sx
    sigmaz_matrix = hz * sz if hz is not None else None

    site_ops = [sigmax_matrix]
    if sigmaz_matrix is not None:
        site_ops.append(sigmaz_matrix)
    
    ham = nk.operator.GraphOperator(
        hilbert=hi,
        graph=weighted_graph,
        site_ops=site_ops,
        bond_ops=[J*sz_sz],
    )

    return ham, hi



def long_range_XY1D(N, hx=1.0, hz=1.0, J=1.0, alpha=2.0, pbc=False):
    """
    The Hamiltonian of the one-dimensional long-range XY model
    """
    graph = nk.graph.Chain(N, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N)

    edges = [(i, j) for i in range(N) for j in range(i + 1, N) if distance_1d(i, j, N, pbc) > 0]
    weights = [1 / distance_1d(i, j, N, pbc) ** alpha for i, j in edges]

    weighted_graph = nk.graph.Graph(edges=edges, edge_colors=weights)
    
    sigmax_matrix = hx * sx
    sigmaz_matrix = hz * sz if hz is not None else None

    site_ops = [sigmax_matrix]
    if sigmaz_matrix is not None:
        site_ops.append(sigmaz_matrix)

    ham = nk.operator.GraphOperator(
        hilbert=hi,
        graph=weighted_graph,
        site_ops=site_ops,
        bond_ops=[exchange],
    )

    return ham, hi


def long_range_XY2D(L, hx=1.0, hz=None, J=1.0, alpha=2.0, pbc=False):
    """
    The Hamiltonian of the two-dimensional long-range XY model
    """
    graph = nk.graph.Grid(length=[L, L], pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=L * L)

    positions = [(x, y) for x in range(L) for y in range(L)]
    edges = [(i, j) for i in range(L * L) for j in range(i + 1, L * L) if distance_2d(positions[i], positions[j], L, pbc) > 0]
    weights = [1 / distance_2d(positions[i], positions[j], L, pbc) ** alpha for i, j in edges]

    weighted_graph = nk.graph.Graph(edges=edges, edge_colors=weights)
        
    sigmax_matrix = hx * sx
    sigmaz_matrix = hz * sz if hz is not None else None

    site_ops = [sigmax_matrix]
    if sigmaz_matrix is not None:
        site_ops.append(sigmaz_matrix)

    ham = nk.operator.GraphOperator(
        hilbert=hi,
        graph=weighted_graph,
        site_ops=site_ops,
        bond_ops=[exchange],
    )

    return ham, hi


def long_range_Rydberg1D(N, Omega=1.0, Delta=None, V=1.0, alpha=6.0, pbc=False):
    """
    The Hamiltonian of the one-dimensional long-range Rydberg atom array
    """
    graph = nk.graph.Chain(N, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N)

    edges = [(i, j) for i in range(N) for j in range(i + 1, N) if distance_1d(i, j, N, pbc) > 0]
    weights = [1 / distance_1d(i, j, N, pbc) ** alpha for i, j in edges]

    weighted_graph = nk.graph.Graph(edges=edges, edge_colors=weights)
    
    sigmax_matrix = Omega * sx
    sigmaz_matrix = None if Delta is None else np.diag(-Delta)
    interaction = V * np.kron(ni, ni)

    site_ops = [sigmax_matrix]
    if sigmaz_matrix is not None:
        site_ops.append(sigmaz_matrix)

    ham = nk.operator.GraphOperator(
        hilbert=hi,
        graph=weighted_graph,
        site_ops=site_ops,
        bond_ops=[interaction],
    )

    return ham, hi


def long_range_Rydberg2D(L, Omega=1.0, Delta=1.0, V=1.0, alpha=6, pbc=False):
    N = L * L
    graph = nk.graph.Square(L, L, pbc=pbc)

    # Define the local operators    
    site_ops = [Omega * (sm + sp) / 2]

    positions = [(x, y) for x in range(L) for y in range(L)]
    edges = [(i, j) for i in range(L * L) for j in range(i + 1, L * L) if distance_2d(positions[i], positions[j], L, pbc) > 0]
    weights = [1 / distance_2d(positions[i], positions[j], L, pbc) ** alpha for i, j in edges]

    bond_ops = [V * w * sz_sz for w in weights]
    bond_ops_colors = edges

    hi = nk.hilbert.Spin(s=1 / 2, N=L * L)
    ham = nk.operator.GraphOperator(hi, graph=graph, site_ops=site_ops, bond_ops=bond_ops, bond_ops_colors=bond_ops_colors)

    return ham, hi




def long_range_heisenberg1D(N, J=1.0, alpha=6, pbc=False):
    graph = nk.graph.Chain(N, pbc=pbc)

    # Define the local operators
    site_ops = []

    edges = [(i, j) for i in range(N) for j in range(i + 1, N) if distance_1d(i, j, N, pbc) > 0]
    weights = [1 / distance_1d(i, j, N, pbc) ** alpha for i, j in edges]

    bond_ops = [J * w * (exchange + sz_sz) for w in weights]
    bond_ops_colors = edges

    hi = nk.hilbert.Spin(s=1 / 2, N=N)
    ham = nk.operator.GraphOperator(hi, graph=graph, site_ops=site_ops, bond_ops=bond_ops, bond_ops_colors=bond_ops_colors)

    return ham, hi


def long_range_heisenberg2D(L, J=1.0, alpha=6, pbc=False):
    graph = nk.graph.Square(L, pbc=pbc)

    # Define the local operators

    positions = [(x, y) for x in range(L) for y in range(L)]
    edges = [(i, j) for i in range(L * L) for j in range(i + 1, L * L) if distance_2d(positions[i], positions[j], L, pbc) > 0]
    weights = [1 / distance_2d(positions[i], positions[j], L, pbc) ** alpha for i, j in edges]

    bond_ops = [J * w * (exchange + sz_sz) for w in weights]
    bond_ops_colors = edges

    hi = nk.hilbert.Spin(s=1 / 2, N=L * L)
    ham = nk.operator.GraphOperator(hi, graph=graph, site_ops=[], bond_ops=bond_ops, bond_ops_colors=bond_ops_colors)

    return ham, hi
