import netket as nk
import netketx as nkx
from math import isqrt


def get_ham_notebook(problem, N, params, pbc, totsz=None, sign_rule=True):
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=totsz)
    L = isqrt(N) if "2D" in problem else N
    n_dim = 2 if "2D" in problem else 1

    if "niIsing" in problem:
        J, hx, hz = params
        lattice = nk.graph.Hypercube(length=L, n_dim=n_dim, pbc=pbc)
        ham, hi = nkx.operator.quantum_ising(N, J=J, hx=hx, hz=hz, pbc=pbc)
    if "Ising" in problem:
        J, h = params
        lattice = nk.graph.Hypercube(length=L, n_dim=n_dim, pbc=pbc)
        ham = nk.operator.Ising(hilbert=hi, graph=lattice, J=J, h=h)
    elif "Heis" in problem:
        J = params
        lattice = nk.graph.Hypercube(length=L, n_dim=n_dim, pbc=pbc)
        ham = nk.operator.Heisenberg(hilbert=hi, graph=lattice, sign_rule=sign_rule, J=J)
    elif "J1J2" in problem:
        J1, J2 = params
        lattice = nk.graph.Square(L, max_neighbor_order=2)
        ham = nk.operator.Heisenberg(hilbert=hi, graph=lattice, J=[J1, J2], sign_rule=sign_rule)
    elif "XY" in problem:
        J = params
        lattice = nk.graph.Hypercube(length=L, n_dim=n_dim, pbc=pbc)
        ham = nkx.operator.XY(hilbert=hi, graph=lattice, J=J)
    elif "CSL2D" in problem:
        J, Jc = params
        ham, hi, lattice = nkx.operator.chiral_spin_liquid(L, J=J, Jc=Jc, total_sz=totsz)
    else:
        raise ValueError(f"Unknown problem type: {problem}")

    return ham, hi, lattice
