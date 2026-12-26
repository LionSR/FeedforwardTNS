"""Hamiltonians against explicit matrices and counts."""

from collections import Counter

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

from netketx.operator import (
    chiral_exchange_weights,
    chiral_spin_liquid,
    obs_chiral,
    rydberg,
)
from netketx.operator.ham_chiral_spin_liquid import plaquette_triangles


@pytest.mark.parametrize("periodic", [False, True])
def test_rydberg_endpoints(periodic):
    # Only the endpoints are occupied. Their separation is 3 (open) or 1 (ring).
    chain = nk.graph.Chain(4, pbc=periodic)
    h, _ = rydberg(chain, Omega=0.5, Delta=0.2, alpha=2)
    x = jnp.array([[1, -1, -1, 1]], dtype=jnp.int8)
    y, matrix = h.get_conn_padded(x)
    same = jnp.all(y == x[:, None], axis=-1)
    np.testing.assert_allclose(
        jnp.sum(matrix * same), -0.4 + (1 if periodic else 1 / 9)
    )
    np.testing.assert_allclose(jnp.sum(matrix * ~same), 4 * 0.5)


@pytest.mark.parametrize("L", [2, 3, 4, 6, 10])
def test_plaquettes(L):
    seen = set()
    for t in plaquette_triangles(L):
        assert min(t) >= 0
        assert max(t) < L**2
        assert frozenset(t) not in seen
        seen.add(frozenset(t))
        (x, y), (a, b), (c, d) = [divmod(i, L) for i in t]
        assert max(x, a, c) - min(x, a, c) == max(y, b, d) - min(y, b, d) == 1
        assert (a - x) * (d - y) - (b - y) * (c - x) == 1
    assert len(seen) == 4 * (L - 1) ** 2


def test_chiral_spin_liquid():
    """J Σ Sᵢ·Sⱼ + Jc Σ Sᵢ·(Sⱼ × Sₖ) on one plaquette, with explicit spin matrices."""
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    S = [
        [np.kron(np.kron(np.eye(2**i), p / 2), np.eye(2 ** (3 - i))) for p in pauli]
        for i in range(4)
    ]

    def chirality(i, j, k):
        return sum(
            S[i][a] @ (S[j][b] @ S[k][c] - S[j][c] @ S[k][b])
            for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        )

    bonds = [(0, 1), (2, 3), (0, 2), (1, 3)]
    heisenberg = sum(S[i][a] @ S[j][a] for i, j in bonds for a in range(3))
    # Site x * 2 + y: the corners in counterclockwise order are 0, 2, 3, 1.
    triangles = [(0, 2, 3), (0, 2, 1), (0, 3, 1), (2, 3, 1)]
    chiral = sum(chirality(*t) for t in triangles)

    H, hi, _ = chiral_spin_liquid(2, J=0.7, Jc=0.4, total_sz=None)
    np.testing.assert_allclose(H.to_dense(), 0.7 * heisenberg + 0.4 * chiral)
    np.testing.assert_allclose(obs_chiral(2, hi).to_dense(), 8 * chiral)


def test_csl_exchange_weights():
    """Compare slot counts against JAX connections, not summed matrix elements."""
    H, hi, graph = chiral_spin_liquid(4)
    weights = chiral_exchange_weights(4, graph)
    assert Counter(weights.values()) == {3: 12, 5: 12, 2: 18}
    s = hi.random_state(jax.random.key(42), size=10)
    sp, mel = H.get_conn_padded(s)
    for x, rows, coeff in zip(
        np.asarray(s), np.asarray(sp), np.asarray(mel), strict=True
    ):
        counts = Counter(
            tuple(np.flatnonzero(x != y)) for y in rows[coeff != 0] if np.any(x != y)
        )
        assert counts == {(i, j): w for (i, j), w in weights.items() if x[i] != x[j]}
