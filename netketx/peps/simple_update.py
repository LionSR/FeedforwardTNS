r"""Simple update of an open fermionic PEPS: a cheap imaginary-time evolution, used as a start for VMC.

A gate acts on two neighbours with positive weights on the bonds around them in place of their
environment. In the convention of ``netketx.peps.fermions`` the electrons of a horizontal pair are
adjacent, so the one sign inside a pair is that of the left electrons crossing the upper bond of the
right site. Vertical pairs are horizontal in the reflected network.

It runs in NumPy: the matrices are small and their sizes change while the bonds grow.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
from scipy.linalg import expm, svd

from .fermions import PARITY, charges, hopping

P = PARITY


def _svd(matrix):
    try:
        return np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError:
        # The divide-and-conquer driver fails on rare matrices, the older one does not.
        return svd(matrix, full_matrices=False, lapack_driver="gesvd")


def _split(theta, row_charge, column_charge, D, G):
    """Truncated singular value decomposition of a matrix in blocks, ``D // G`` values each.

    The new bond index ``i`` has the charge ``i % G``.
    """
    left = np.zeros((theta.shape[0], D), theta.dtype)
    right = np.zeros((D, theta.shape[1]), theta.dtype)
    weights = np.zeros(D)
    for p in range(G):
        rows, columns = (
            np.flatnonzero(row_charge == p),
            np.flatnonzero(column_charge == p),
        )
        if not len(rows) or not len(columns):
            continue
        U, s, V = _svd(theta[np.ix_(rows, columns)])
        slots = np.arange(p, D, G)[: len(s)]
        k = len(slots)
        left[np.ix_(rows, slots)] = U[:, :k]
        right[np.ix_(slots, columns)] = V[:k]
        weights[slots] = s[:k]
    return left, weights / np.linalg.norm(weights), right


def _basis(matrix, row_charge, column_charge, G):
    """An orthonormal basis of the columns of a matrix in blocks, and the charge of every basis vector."""
    vectors, parities = [], []
    for p in range(G):
        rows, columns = row_charge == p, column_charge == p
        Q = np.linalg.qr(matrix[np.ix_(rows, columns)])[0]
        full = np.zeros((len(matrix), Q.shape[1]))
        full[rows] = Q
        vectors.append(full)
        parities.append(np.full(Q.shape[1], p))
    return np.concatenate(vectors, 1), np.concatenate(parities)


def _exchange():
    """``S.S - n n / 4`` on two sites of the states ``down + 2 up``, the same in both orders of the sites."""
    raising, sz = np.zeros((4, 4)), np.diag([0, -0.5, 0.5, 0])
    raising[2, 1] = 1
    n = np.diag([0, 1, 1, 2])
    flips = np.kron(raising, raising.T) / 2
    out = flips + flips.T + np.kron(sz, sz) - np.kron(n, n) / 4
    return out.reshape(4, 4, 4, 4)


def _inverse(weights):
    """Inverses of the weights of a bond, zero for those that vanish."""
    return np.where(weights > 1e-10, 1 / np.maximum(weights, 1e-10), 0)


def _scale(tensor, weights, legs, inverse=False):
    """Multiply the ``legs`` of a site tensor by the weights of their bonds, or divide them out."""
    for w, axis in zip(weights, legs, strict=True):
        w = _inverse(w) if inverse else w
        tensor = tensor * w.reshape([-1 if k == axis else 1 for k in range(5)])
    return tensor


def _update_pair(A, B, around, bond, gate, D, G, extra=0):
    """Apply ``gate [n1, n2, n1', n2']`` to the horizontal pair ``A``, ``B`` (n + 4 k, up, left, right, down).

    ``around`` are the weights (up, left, down) of ``A`` and (up, right, down) of ``B``.
    ``extra`` is the total charge of ``B``.
    """

    A = _scale(A, around[0], (1, 2, 4))
    B = _scale(B, around[1], (1, 3, 4))
    d, K = A.shape[-1], len(A) // 4
    c = np.arange(d) % G
    ancilla = np.arange(K)
    outer = charges(G)[ancilla, None, None, None] ^ c[:, None, None] ^ c[:, None] ^ c
    outer = outer.reshape(-1)
    charge = charges(G)[:, None]
    inner = (charge ^ c).reshape(-1)
    # Only the parts next to the bond enter: A = Qa Ra, with rows (ancilla, up, left, down).
    A = A.reshape(K, 4, d, d, d, d).transpose(0, 2, 3, 5, 1, 4).reshape(-1, 4 * d)
    Qa, alpha = _basis(A, outer, inner, G)
    Ra = Qa.T @ A
    # A gate that moves an electron multiplies B by the signs of its upper bond and of its ancilla: keep
    # both versions.
    B = B.reshape(K, 4, d, d, d, d)
    crossed = B * (1 - 2 * P[c])[:, None, None, None]
    crossed = crossed * (1 - 2 * P[ancilla])[:, None, None, None, None, None]
    pair = [T.transpose(0, 2, 4, 5, 1, 3).reshape(-1, 4 * d) for T in (B, crossed)]
    Qb, gamma = _basis(np.concatenate(pair, 1), outer, np.tile(inner, 2) ^ extra, G)
    Rb = np.stack([Qb.T @ T for T in pair]).reshape(2, -1, 4, d)
    Ra = Ra.reshape(-1, 4, d) * bond
    theta = np.einsum("amr,xbnr->xmnab", Ra, Rb, optimize=True)
    moved = (P[:, None] + P) % 2
    theta = theta[moved, np.arange(4)]  # (new n1, n1, n2, a, b)
    theta = np.einsum("ijmn,imnab->iajb", gate, theta, optimize=True)
    rows = (charge ^ alpha).reshape(-1)
    columns = (charge ^ gamma ^ extra).reshape(-1)
    U, bond, V = _split(theta.reshape(len(rows), len(columns)), rows, columns, D, G)
    A = np.einsum("xa,nar->nxr", Qa, U.reshape(4, -1, D)).reshape(4, K, d, d, d, D)
    B = np.einsum("rnb,xb->nrx", V.reshape(D, 4, -1), Qb).reshape(4, D, K, d, d, d)
    A = A.transpose(1, 0, 2, 3, 5, 4).reshape(4 * K, d, d, D, d)
    B = B.transpose(2, 0, 3, 1, 4, 5).reshape(4 * K, d, D, d, d)
    A = _scale(A, around[0], (1, 2, 4), inverse=True)
    B = _scale(B, around[1], (1, 3, 4), inverse=True)
    return A, B, bond


def _triangle(matrix, row_charge, column_charge, G):
    """The triangular factor of a matrix in blocks, and the charge of every row."""
    rows, parities = [], []
    for p in range(G):
        columns = np.flatnonzero(column_charge == p)
        R = np.linalg.qr(matrix[np.ix_(row_charge == p, columns)], mode="r")
        full = np.zeros((len(R), matrix.shape[1]))
        full[:, columns] = R
        rows.append(full)
        parities.append(np.full(len(R), p))
    return np.concatenate(rows), np.concatenate(parities)


def _bond_projectors(left, left_charge, right, right_charge, D, G):
    """Truncate the bond of ``left.T @ right``, both given as (rows, bond).

    Returns the maps from the old bond to the new one for the two sides, and the new weights.
    """
    theta = left @ right.T
    theta /= np.linalg.norm(theta)
    U, weights, V = _split(theta, left_charge, right_charge, D, G)
    s = np.einsum("ia,ij,aj->a", U, theta, V, optimize=True)
    inverse = _inverse(s)
    return right.T @ V.T * inverse, left.T @ U * inverse, weights


def _root(gram, charge, G):
    """A matrix ``R`` in blocks with ``R.T @ R = gram``, and the charge of every row."""
    root = np.zeros_like(gram)
    for p in range(G):
        block = np.flatnonzero(charge == p)
        values, vectors = np.linalg.eigh(gram[np.ix_(block, block)])
        root[np.ix_(block, block)] = np.sqrt(np.maximum(values, 0))[:, None] * vectors.T
    return root, charge


def _factors(gate, G, tol=1e-6):
    """``gate = sum_m X[m] (x) Y[m]`` for a gate on two sites, and the charge that every term moves."""
    n = charges(G)
    moved = (n[:, None] ^ n).reshape(-1)
    matrix = gate.transpose(0, 2, 1, 3).reshape(16, 16)
    X, Y, charge = [], [], []
    for p in range(G):
        rows = np.flatnonzero(moved == p)
        U, s, V = _svd(matrix[np.ix_(rows, rows)])
        for u, w, v in zip(U.T, s, V, strict=True):
            if w > tol * np.linalg.norm(matrix):
                x, y = np.zeros(16), np.zeros(16)
                x[rows], y[rows] = u * w**0.5, v * w**0.5
                X.append(x.reshape(4, 4))
                Y.append(y.reshape(4, 4))
                charge.append(p)
    return np.stack(X), np.stack(Y), np.array(charge)


def _update_corner(sites, around, bonds, factors, D, G, mirrored, extra=0):
    r"""Apply a gate to two diagonal neighbours ``A`` and ``C`` of a plaquette, through the corner ``B``.

    ``B`` is on the right of ``A`` and above ``C``, or on the left of ``A`` if ``mirrored``. Each term
    ``X (x) Y`` of the gate, in the order (A, C), sends its charge along the two bonds. With an empty mode at
    the corner, ``c_A^+ c_C = (c_A^+ b)(b^+ c_C)`` splits a hop into two between neighbours. Their signs
    combine to one factor for each site when the charge is odd, with the parities ``p`` before the hop:

    - ``C``: that of its ancilla and of its upper bond,
    - ``B``: that of its left bond, or of its right and its lower bond if ``mirrored``,
    - ``A``: none, or that of its electrons, its ancilla and its upper bond if ``mirrored``.

    Both bonds are truncated with the exact environment within the three sites.
    """
    X, Y, moved = factors
    d, M = sites[0].shape[-1], len(moved)
    c, charge = np.arange(d) % G, charges(G)
    odd = P[moved]
    # Axes (outer, outer, outer, bond) of A and C, (outer, outer, horizontal, down) of B.
    axes = ((1, 3, 4, 2), (1, 2, 3, 4)) if mirrored else ((1, 2, 4, 3), (1, 3, 2, 4))
    axes = (*axes, (2, 3, 4, 1))

    # The last legs of ``axes`` are the bonds of the gate, which ``around`` leaves out.
    A, B, C = (
        _scale(T, w, a[: len(w)]) for T, w, a in zip(sites, around, axes, strict=True)
    )
    K = len(A) // 4
    ancilla = np.arange(K)
    bond = (c[:, None] ^ moved).reshape(-1)

    def end(T, legs, terms, sign, bond_weights, total):
        """Basis (outer, x) of an end, and its part (x, n, r, m) after the gate."""
        outer = charge[ancilla, None, None, None] ^ c[:, None, None] ^ c[:, None] ^ c
        inner = (charge[:, None] ^ c).reshape(-1) ^ total
        T = T.reshape(K, 4, d, d, d, d)
        versions = []
        for v in (T, T * sign):
            v = v.transpose(0, *(k + 1 for k in legs[:3]), 1, legs[3] + 1)
            versions.append(v.reshape(-1, 4 * d))
        Q, x = _basis(
            np.concatenate(versions, 1), outer.reshape(-1), np.tile(inner, 2), G
        )
        R = np.stack([Q.T @ v for v in versions]).reshape(2, -1, 4, d)
        R = np.einsum("mij,mxjr->xirm", terms, R[odd], optimize=True)
        rows = (x[:, None] ^ charge ^ total).reshape(-1)
        weighted = (R * bond_weights[:, None]).reshape(len(rows), -1)
        return Q, R, *_triangle(weighted, rows, bond, G)

    electrons = 1 - 2 * P[:, None, None, None, None]
    ghosts = 1 - 2 * P[ancilla][:, None, None, None, None, None]
    upper = 1 - 2 * P[c][:, None, None, None]
    sign = electrons * ghosts * upper if mirrored else 1
    QA, RA, left, left_charge = end(A, axes[0], X, sign, bonds[0], 0)
    QC, RC, right, right_charge = end(C, axes[2], Y, ghosts * upper, bonds[1], extra)

    core = B.transpose(0, *axes[1]).reshape(-1, d * d)
    outer = (charges(G, 4 * K)[:, None, None] ^ c[:, None] ^ c).reshape(-1)
    QB, y = _basis(core, outer, (c[:, None] ^ c).reshape(-1), G)
    crossed = (P[c][:, None] + P[c]) if mirrored else np.repeat(P[c][:, None], d, 1)
    core = (QB.T @ core).reshape(-1, d, d)
    core = core[..., None] * (1 - 2 * (crossed[..., None] * odd % 2))  # (y, h, v, m)

    beyond = np.einsum("yhvm,cvm->ychm", core, right.reshape(-1, d, M), optimize=True)
    rows = (y[:, None] ^ right_charge).reshape(-1)
    beyond, beyond_charge = _triangle(beyond.reshape(len(rows), -1), rows, bond, G)
    toA, toB, horizontal = _bond_projectors(
        left, left_charge, beyond, beyond_charge, D, G
    )
    core = np.einsum("yhvm,hma->yavm", core, toB.reshape(d, M, D), optimize=True)
    new = np.arange(D) % G
    rows = (y[:, None] ^ new).reshape(-1)
    before = (core * horizontal[:, None, None]).reshape(len(rows), -1)
    before, before_charge = _triangle(before, rows, bond, G)
    # ``right`` holds the weights of the lower bond already.
    fromB, toC, vertical = _bond_projectors(
        before, before_charge, right, right_charge, D, G
    )
    core = np.einsum("yavm,vmb->yab", core, fromB.reshape(d, M, D), optimize=True)

    def finish(Q, R, weights, projector, legs):
        T = np.einsum(
            "xirm,r,rma->xia", R, weights, projector.reshape(d, M, D), optimize=True
        )
        T = np.einsum("ox,xia->oia", Q, T, optimize=True).reshape(K, d, d, d, 4, D)
        T = np.moveaxis(T, 4, 1).reshape(4 * K, d, d, d, D)
        return T.transpose(0, *(1 + np.argsort(legs)))

    A = finish(QA, RA, bonds[0], toA, axes[0])
    C = finish(QC, RC, bonds[1], toC, axes[2])
    B = np.einsum("oy,yab->oab", QB, core, optimize=True).reshape(4 * K, d, d, D, D)
    B = B.transpose(0, *(1 + np.argsort(axes[1])))
    out = zip((A, B, C), around, axes, strict=True)
    out = [_scale(T, w, a[: len(w)], inverse=True) for T, w, a in out]
    return out, horizontal, vertical


def _line_factors(gate, G, tol=1e-6):
    """``gate = sum_pq X[p] (x) W[p, q] (x) Y[q]`` for a gate on three sites, and the charges of ``p`` and ``q``."""
    n = charges(G)
    moved = (n[:, None] ^ n).reshape(-1)
    norm = np.linalg.norm(gate)

    def split(matrix, row_charge):
        left, right, charge = [], [], []
        for p in range(G):
            rows = np.flatnonzero(row_charge == p)
            U, s, V = _svd(matrix[rows])
            for u, w, v in zip(U.T, s, V, strict=True):
                if w > tol * norm:
                    full = np.zeros(len(matrix))
                    full[rows] = u * w**0.5
                    left.append(full)
                    right.append(v * w**0.5)
                    charge.append(p)
        return np.stack(left), np.stack(right), np.array(charge)

    matrix = gate.transpose(0, 3, 1, 4, 2, 5).reshape(16, 256)
    X, rest, first = split(matrix, moved)
    rest = rest.reshape(-1, 16)
    W, Y, second = split(rest, (first[:, None] ^ moved).reshape(-1))
    W = W.reshape(len(second), len(first), 4, 4).transpose(1, 0, 2, 3)
    return X.reshape(-1, 4, 4), W, Y.reshape(-1, 4, 4), first, second


def _update_line(sites, around, bonds, factors, D, G, extra=0):
    """Apply a gate to three neighbours ``A``, ``B`` and ``C`` of a row.

    A charge that crosses a bond passes the upper bond and the ancilla of the site on its right, as in
    ``_update_pair``. Both bonds are truncated with the exact environment within the three sites.

    ``around`` are the weights (up, left, down), (up, down) and (up, right, down) of the three sites, and
    ``extra`` is the total charge of ``C``.
    """
    X, W, Y, first, second = factors
    d = sites[0].shape[-1]
    c, charge = np.arange(d) % G, charges(G)
    axes = (1, 2, 4), (1, 4), (1, 3, 4)

    A, B, C = (_scale(T, w, a) for T, w, a in zip(sites, around, axes, strict=True))
    K = len(A) // 4
    ancilla = np.arange(K)
    # Axes (ancilla, electrons, up, left, right, down).
    crossing = 1 - 2 * P[ancilla][:, None, None, None, None, None]
    crossing = crossing * (1 - 2 * P[c][:, None, None, None])

    def end(T, inside, terms, moved, crossed, weights, total):
        """Basis (outer, x) of an end, and its part (x, n, r, m) after the gate."""
        outer = charge[ancilla, None, None, None] ^ c[:, None, None] ^ c[:, None] ^ c
        inner = (charge[:, None] ^ c).reshape(-1) ^ total
        T = T.reshape(K, 4, d, d, d, d)
        both = [
            np.moveaxis(v, (1, inside), (4, 5)).reshape(-1, 4 * d)
            for v in (T, T * crossing)
        ]
        Q, x = _basis(np.concatenate(both, 1), outer.reshape(-1), np.tile(inner, 2), G)
        R = np.stack([Q.T @ v for v in both]).reshape(2, -1, 4, d)
        R = R[P[moved] * crossed]
        R = np.einsum("mij,mxjr->xirm", terms, R, optimize=True)
        rows = (x[:, None] ^ charge ^ total).reshape(-1)
        bond = (c[:, None] ^ moved).reshape(-1)
        weighted = (R * weights[:, None]).reshape(len(rows), -1)
        return Q, R, bond, *_triangle(weighted, rows, bond, G)

    QA, RA, bond_a, left, left_charge = end(A, 4, X, first, 0, bonds[0], 0)
    QC, RC, bond_c, right, right_charge = end(C, 3, Y, second, 1, bonds[1], extra)

    # Rows (ancilla, up, down), columns (electrons, left, right). The outer legs enter the truncations through
    # the overlaps of the columns only, without and with the crossing signs. This avoids an array with all
    # legs of the site and both indices of the gate.
    middle = B.reshape(K, 4, d, d, d, d).transpose(0, 2, 5, 1, 3, 4)
    middle = middle.reshape(K * d * d, 4 * d * d)
    outer = (charge[ancilla, None, None] ^ c[:, None] ^ c).reshape(-1)
    inner = (charge[:, None, None] ^ c[:, None] ^ c).reshape(-1)
    odd = np.repeat(((P[ancilla][:, None] + P[c]) % 2).reshape(-1), d)
    blocks = [
        (np.flatnonzero(outer == p), np.flatnonzero(inner == p)) for p in range(G)
    ]
    overlaps = np.zeros((2, len(inner), len(inner)))
    for rows, columns in blocks:
        even, crossed = (
            v.T @ v
            for v in (middle[np.ix_(rows[odd[rows] == k], columns)] for k in (0, 1))
        )
        overlaps[0][np.ix_(columns, columns)] = even + crossed
        overlaps[1][np.ix_(columns, columns)] = even - crossed
    overlaps = overlaps.reshape(2, 4, d, d, 4, d, d)
    crosses = P[first]
    differ = crosses[:, None] ^ crosses

    # Overlaps of the first bond from those of the second, with the terms p, P and q, Q of the gate.
    shape = d, len(second), d, len(second)
    pairs = np.einsum(
        "pqij,rqRQ->pijrRQ", W, (right.T @ right).reshape(shape), optimize=True
    )
    pairs = np.einsum("pijrRQ,PQiJ->pPjJrR", pairs, W, optimize=True)
    gram = np.einsum("pPjJrR,sjlrJLR->slpLP", pairs, overlaps, optimize=True)
    gram = np.where(differ[:, None], gram[1], gram[0]).reshape(2 * (len(bond_a),))
    beyond, beyond_charge = _root(gram, bond_a, G)
    toA, toB, before_weights = _bond_projectors(
        left, left_charge, beyond, beyond_charge, D, G
    )
    # And those of the second bond from the truncated first one.
    shape = d, len(first), d, len(first)
    known = ((toB * before_weights**2) @ toB.T).reshape(shape)
    known = np.stack([known * (differ[:, None] == k) for k in (0, 1)])
    pairs = np.einsum("pqij,slpLP->sqijlLP", W, known, optimize=True)
    pairs = np.einsum("sqijlLP,PQiJ->sqQjJlL", pairs, W, optimize=True)
    gram = np.einsum("sqQjJlL,sjlrJLR->rqRQ", pairs, overlaps, optimize=True)
    before, before_charge = _root(gram.reshape(2 * (len(bond_c),)), bond_c, G)
    # ``right`` holds the weights of its bond already.
    fromB, toC, after_weights = _bond_projectors(
        before, before_charge, right, right_charge, D, G
    )

    new = (
        charge[:, None, None] ^ (np.arange(D) % G)[:, None] ^ (np.arange(D) % G)
    ).reshape(-1)
    B = np.zeros((len(outer), 4 * D * D))
    for k in (0, 1):
        terms = crosses == k
        if not terms.any():
            continue
        part = toB.reshape(d, -1, D)[:, terms]
        change = np.einsum("pqij,lpa->qijla", W[terms], part, optimize=True)
        change = np.einsum(
            "qijla,rqb->jlriab", change, fromB.reshape(d, -1, D), optimize=True
        ).reshape(len(inner), -1)
        for p, (rows, columns) in enumerate(blocks):
            kept = np.flatnonzero(new == p)
            moved = middle[np.ix_(rows, columns)] @ change[np.ix_(columns, kept)]
            B[np.ix_(rows, kept)] += moved * (1 - 2 * k * odd[rows])[:, None]

    def finish(Q, R, weights, projector):
        projector = projector.reshape(d, -1, D)
        T = np.einsum("xirm,r,rma->xia", R, weights, projector, optimize=True)
        return np.einsum("ox,xia->oia", Q, T, optimize=True).reshape(K, d, d, d, 4, D)

    # (ancilla, up, left, down, electrons, right), (.., up, right, down, .., left), (.., up, down, .., left, right)
    A = finish(QA, RA, bonds[0], toA).transpose(0, 4, 1, 2, 5, 3)
    C = finish(QC, RC, bonds[1], toC).transpose(0, 4, 1, 5, 2, 3)
    B = B.reshape(K, d, d, 4, D, D).transpose(0, 3, 1, 4, 5, 2)
    out = zip((A, B, C), around, axes, strict=True)
    out = [_scale(T.reshape(4 * K, d, d, d, d), w, a, inverse=True) for T, w, a in out]
    return out, before_weights, after_weights


def _turn(tensors, G):
    """Exchange the network of the rows and that of the columns."""
    p = P[np.arange(tensors.shape[-1]) % G]
    n = np.arange(tensors.shape[2])
    site = P[charges(G, len(n))[n]][:, None, None] * (p[:, None] + p)
    sign = 1 - 2 * ((site + (P[n % 4] * P[n // 4])[:, None, None]) % 2)
    turned = tensors * sign[:, :, :, None, None]
    return turned.transpose(1, 0, 2, 4, 3, 6, 5)


def product_state(states, D, G=4):
    """One configuration (L, L) of the states ``down + 2 up`` as a ``start`` of ``simple_update``.

    The gates conserve the number of electrons of each spin, so the evolution of a configuration keeps
    both exactly, although the blocks know only their parities. A random start is a superposition of
    electron numbers, and its loops carry all charges with the same weight.
    """
    L = len(states)
    charge = charges(G)[states]
    T = np.zeros((L, L, 4, D, D, D, D))
    horizontal, vertical = np.zeros((L, L, D)), np.zeros((L, L, D))
    # The charges flow to the right within a row, and down along the last column.
    down = 0
    for y in range(L):
        left = 0
        for x in range(L):
            last = x == L - 1
            up, right = (down, 0) if last else (0, left ^ charge[y, x])
            below = up ^ left ^ charge[y, x] if last and y < L - 1 else 0
            T[y, x, states[y, x], up, left, right, below] = 1
            horizontal[y, x, right] = vertical[x, y, below] = 1
            left = right
        down = below
    return T, horizontal, vertical, 0.0


def infinite_temperature(L, D):
    """The purification of the identity, ``sum_n |n>|k = n>`` on every site, as a ``start`` of ``simple_update``."""
    T = np.zeros((L, L, 16, D, D, D, D))
    T[:, :, 5 * np.arange(4), 0, 0, 0, 0] = 1
    trivial = np.broadcast_to(np.eye(1, D), (L, L, D)).copy()
    return T, trivial, trivial.copy(), 0.0


def simple_update(
    L,
    D,
    *,
    U,
    filling=None,
    mu=None,
    t=1.0,
    diagonal=(0.0, 0.0),
    exchange=0.0,
    triples=None,
    steps=((0.1, 100), (0.03, 100), (0.01, 100)),
    seed=0,
    field=0.0,
    G=4,
    total=0,
    pinning=0.0,
    start=None,
    tol=0.0,
    workers=1,
):
    """Site tensors (L, L, 4, D, D, D, D) of the Hubbard model on an open L x L lattice.

    From ``infinite_temperature`` and with a fixed ``mu`` it gives the purification (L, L, 16, D, D, D, D)
    of the thermal state at the inverse temperature ``beta``, twice the sum of all time steps.

    The state is a superposition of electron numbers; the sampler selects one. The chemical potential
    is adjusted until the density of the simple environments is ``filling`` electrons per site.

    Args:
        filling, mu: the density to reach, or the chemical potential, which then stays fixed. Every
            second sweep then runs backwards, for an error of second order in the time step.
        t: hopping, a number or a pair for the bonds along the rows and along the columns.
        diagonal: hopping along the directions (1, 1) and (1, -1), with the sign of ``t`` in ``-t``.
        exchange: ``J`` of an additional ``J (S.S - n n / 4)`` between neighbours, a number or a pair as ``t``.
        triples: Hamiltonians (2, 64, 64) on the sites (y - 1, y, y + 1) of a column, for even and for odd ``y``,
            in the order of the sites and symmetric under the reflection about the middle one.
        steps: pairs of a time step and the largest number of sweeps.
        field: staggered magnetic field, a number or (L, L), during the first time step, which selects an antiferromagnet. A change of
            sign across a stripe selects one with opposite domains.
        total: charge of all electrons, see ``fermions.total_charge``. The last site carries it.
        G: 4 conserves the parity of each spin, 2 that of all electrons.
        pinning: potential (L, L) of the electrons, for instance to select a stripe.
        start: the ``state`` of an earlier call, to continue at the same or another bond dimension,
            or a ``product_state``.
        tol: a stage ends early once the largest relative change of the weights of a bond, per sweep and
            unit of imaginary time, is below ``tol``.
        workers: threads for the pairs that do not overlap.

    Returns:
        The tensors, and a dictionary with the density, the last change and the ``state``.
    """
    pinning, field = np.broadcast_to(pinning, (L, L)), np.broadcast_to(field, (L, L))
    rng = np.random.default_rng(seed)
    c = np.arange(D) % G
    n, a, b, e, f = np.ix_(charges(G), c, c, c, c)
    site = n ^ a ^ b ^ e ^ f
    T = np.zeros((L, L, 4, D, D, D, D))
    # A product state, half filled up to the noise: one electron needs an odd bond, so mix all states.
    T[:, :, 0, 0, 0, 0, 0] = T[:, :, 3, 0, 0, 0, 0] = 1.0
    small = min(D, G)
    noise = rng.normal(size=(L, L, 4, small, small, small, small))
    T[:, :, :, :small, :small, :small, :small] += 0.5 * noise
    allowed = np.broadcast_to(site == 0, T.shape).copy()
    allowed[-1, -1] = site == total
    T *= allowed
    T[0, :, :, 1:] = T[-1, :, :, :, :, :, 1:] = 0
    T[:, 0, :, :, 1:] = T[:, -1, :, :, :, 1:] = 0
    # Weights of the bond to the right of a site, in the rows and in the columns. The last one is trivial.
    horizontal, vertical = np.zeros((L, L, D)), np.zeros((L, L, D))
    for w in (horizontal, vertical):
        w[:, :-1, :small] = 1 / small**0.5
        w[:, -1, 0] = 1
    trivial = np.eye(1, D)[0]
    hop, spins = hopping(), _exchange()
    t, exchange = np.broadcast_to(t, 2), np.broadcast_to(exchange, 2)
    electrons, double = np.array([0, 1, 1, 2]), np.array([0, 0, 0, 1])
    spin = np.array([0, -1, 1, 0])
    fixed = mu is not None
    if not fixed:
        mu = U / 2 if filling == 1 else 0.2 * U
    if start is not None:
        # Every charge has its largest weights first, so this truncates or pads each of them.
        old, *weights, before = start
        mu = mu if fixed else before
        k = min(D, old.shape[-1])
        T = np.zeros((L, L, old.shape[2], D, D, D, D))
        T[..., :k, :k, :k, :k] = old[..., :k, :k, :k, :k]
        horizontal, vertical = np.zeros((L, L, D)), np.zeros((L, L, D))
        for new, w in zip((horizontal, vertical), weights, strict=True):
            new[..., :k] = w[..., :k]
            new /= np.linalg.norm(new, axis=-1, keepdims=True)

    def sweep(T, along, across, gate, potential, h, order):
        """Gates on all horizontal pairs. ``across[x, y]`` is the weight below site (y, x)."""

        def weight(y, x):
            up = across[x, y - 1] if y else trivial
            return up, across[x, y]

        def update(site):
            y, x = site
            (u, d), (v, e) = weight(y, x), weight(y, x + 1)
            left = along[y, x - 1] if x else trivial
            around = (u, left, d), (v, along[y, x + 1], e)
            key = (x + y) % 2, x == 0, x + 1 == L - 1, y == 0, y == L - 1
            corner = y == L - 1 and x + 1 == L - 1
            A, B, bond = _update_pair(
                T[y, x],
                T[y, x + 1],
                around,
                along[y, x],
                gate(*key, *potential[y, x : x + 2], *h[y, x : x + 2]),
                D,
                G,
                total if corner else 0,
            )
            T[y, x], T[y, x + 1] = A / np.linalg.norm(A), B / np.linalg.norm(B)
            along[y, x] = bond

        for parity in order:
            pairs = [(y, x) for y in range(L) for x in range(parity, L - 1, 2)]
            list(pool.map(update, pairs))

    def corners(T, along, across, tau, reverse):
        """Gates on all diagonal pairs, through the upper corners of the plaquettes."""
        pair = hop.transpose(1, 0, 3, 2) if reverse else hop

        def left(y, x):
            return along[y, x - 1] if x else trivial

        def update(plaquette):
            y, x, mirrored, factors = plaquette
            a, b = (y, x + mirrored), (y, x + 1 - mirrored)
            c = y + 1, x + 1 - mirrored

            def up(site):
                return across[site[1], site[0] - 1] if y else trivial

            outside = left(*b) if mirrored else along[b]
            around = (
                (up(a), along[a] if mirrored else left(*a), across[a[1], a[0]]),
                (up(b), outside),
                (left(*c), along[c], across[c[1], c[0]]),
            )
            tensors, along[y, x], across[b[1], y] = _update_corner(
                [T[s] for s in (a, b, c)],
                around,
                (along[y, x], across[b[1], y]),
                factors,
                D,
                G,
                mirrored,
                total if c == (L - 1, L - 1) else 0,
            )
            for s, new in zip((a, b, c), tensors, strict=True):
                T[s] = new / np.linalg.norm(new)

        for mirrored in (1, 0) if reverse else (0, 1):
            if diagonal[mirrored]:
                gate = expm(tau * diagonal[mirrored] * pair.reshape(16, 16))
                factors = _factors(gate.reshape(4, 4, 4, 4), G)
                for k in (3, 2, 1, 0) if reverse else (0, 1, 2, 3):
                    rows, columns = range(k // 2, L - 1, 2), range(k % 2, L - 1, 2)
                    plaquettes = [
                        (y, x, mirrored, factors) for y in rows for x in columns
                    ]
                    list(pool.map(update, plaquettes))

    def lines(T, along, across, tau, reverse):
        """Gates on three neighbours in the network of the columns."""
        factors = [
            # The electrons of a column are in the reversed order there.
            _line_factors(
                expm(-tau * h).reshape((4,) * 6).transpose(2, 1, 0, 5, 4, 3),
                G,
            )
            for h in triples
        ]

        def update(site):
            y, x = site
            up, down = (
                [across[x + k, y - 1] if y else trivial for k in range(3)],
                [across[x + k, y] for k in range(3)],
            )
            around = (
                (up[0], along[y, x - 1] if x else trivial, down[0]),
                (up[1], down[1]),
                (up[2], along[y, x + 2], down[2]),
            )
            tensors, along[y, x], along[y, x + 1] = _update_line(
                [T[y, x + k] for k in range(3)],
                around,
                (along[y, x], along[y, x + 1]),
                factors[(x + 1) % 2],
                D,
                G,
                total if y == L - 1 and x + 2 == L - 1 else 0,
            )
            for k, new in enumerate(tensors):
                T[y, x + k] = new / np.linalg.norm(new)

        for k in (2, 1, 0) if reverse else (0, 1, 2):
            places = [(y, x) for y in range(L) for x in range(k, L - 2, 3)]
            list(pool.map(update, places))

    def gates(tau, mu, reverse):
        pair = hop.transpose(1, 0, 3, 2) if reverse else hop

        @cache
        def gate(s, first, last, top, bottom, v, w, h, k):
            # A site shares its terms among its bonds.
            a = 4 - first - top - bottom
            b = 4 - last - top - bottom
            sign = 1 - 2 * s
            one = U * double - mu * electrons
            one, two = one + v * electrons, one + w * electrons
            sites = np.add.outer(
                (one - h * sign * spin) / a, (two + k * sign * spin) / b
            )
            H = np.diag(sites.reshape(-1)) - t[int(reverse)] * pair.reshape(16, 16)
            H += exchange[int(reverse)] * spins.reshape(16, 16)
            return expm(-tau * H).reshape(4, 4, 4, 4)

        return gate

    def density(T):
        n = 0.0
        for y in range(L):
            for x in range(L):
                up = vertical[x, y - 1] if y else trivial
                left = horizontal[y, x - 1] if x else trivial
                A = T[y, x] * up[:, None, None, None] * left[:, None, None]
                A = A * horizontal[y, x][:, None] * vertical[x, y]
                w = np.sum(A**2, axis=(1, 2, 3, 4))
                n += w @ np.tile(electrons, len(w) // 4) / w.sum()
        return n / L**2

    change = np.inf
    with ThreadPoolExecutor(workers) as pool:
        for stage, (tau, number) in enumerate(steps):
            h = field * (stage == 0)
            # Every second sweep of a thermal state runs backwards.
            rows = horizontal, vertical, gates(tau, mu, False), pinning, h
            columns = vertical, horizontal, gates(tau, mu, True), pinning.T, h.T
            for k in range(number):
                before = horizontal.copy(), vertical.copy()
                backward = fixed and k % 2 == 1
                order = (1, 0) if backward else (0, 1)
                if not backward:
                    sweep(T, *rows, order)
                T = _turn(T, G)
                if backward:
                    corners(T, vertical, horizontal, tau, True)
                    if triples is not None:
                        lines(T, vertical, horizontal, tau, True)
                sweep(T, *columns, order)
                if triples is not None and not backward:
                    lines(T, vertical, horizontal, tau, False)
                T = _turn(T, G)
                if not backward:
                    corners(T, horizontal, vertical, tau, False)
                if backward:
                    sweep(T, *rows, order)
                if not fixed:
                    mu += 2.0 * tau * U * (filling - density(T)) / 4
                    rows = *rows[:2], gates(tau, mu, False), *rows[3:]
                    columns = *columns[:2], gates(tau, mu, True), *columns[3:]
                change = max(
                    np.linalg.norm(new - old, axis=-1).max() / tau
                    for new, old in zip((horizontal, vertical), before, strict=True)
                )
                if change < tol:
                    break
    filled = density(T)
    state = T.copy(), horizontal, vertical, mu
    # Share the weights between the sites.
    for y in range(L):
        for x in range(L):
            up = vertical[x, y - 1] if y else trivial
            left = horizontal[y, x - 1] if x else trivial
            T[y, x] *= np.sqrt(up)[:, None, None, None] * np.sqrt(left)[:, None, None]
            T[y, x] *= np.sqrt(horizontal[y, x])[:, None] * np.sqrt(vertical[x, y])
            T[y, x] /= np.abs(T[y, x]).max()
    return T, dict(mu=mu, density=filled, change=change, state=state)
