from netket.operator.spin import sigmax, sigmay, sigmaz
import netket as nk
import numpy as np


sx = sigmax
sy = sigmay
sz = sigmaz


def Si_dot_Sj_cross_Sk(hi, i, j, k):
    return (
        sx(hi, i) * (sy(hi, j) * sz(hi, k) - sz(hi, j) * sy(hi, k))
        + sy(hi, i) * (sz(hi, j) * sx(hi, k) - sx(hi, j) * sz(hi, k))
        + sz(hi, i) * (sx(hi, j) * sy(hi, k) - sy(hi, j) * sx(hi, k))
    )


def chiral_spin_liquid(L=10, J=1.0, Jc=1.0, total_sz=0.0):
    """
    The Hamiltonian of the chiral spin liquid model on a square lattice
    """
    hi = nk.hilbert.Spin(s=1 / 2, N=L * L, total_sz=total_sz, inverted_ordering=False)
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

    ham_tri = sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listA])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listB])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listC])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listD])

    ham = J / 4 * ham_heis + Jc / 8 * ham_tri
    return ham, hi, lattice


def obs_chiral(L, hi):
    """
    Observables for the chiral terms on a square lattice
    """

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

    ham_tri = sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listA])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listB])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listC])
    ham_tri += sum([Si_dot_Sj_cross_Sk(hi, i, j, k) for i, j, k in triangle_listD])

    return ham_tri
