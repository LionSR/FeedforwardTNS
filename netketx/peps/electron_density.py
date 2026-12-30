r"""The density matrix of electrons from a purified PEPS, contracted in two layers.

The purification has the states ``s + 4 k`` on a site, with an ancilla ``k`` in front of the electrons
``s``. The density matrix is the fermionic partial trace

.. math::

    \rho(s, t) = \sum_k (-1)^{\sum_i p(k_i) \sum_{j < i} p(s_j + t_j)} \, \psi(s, k) \, \psi^*(t, k)

over the sites in row-major order, with the parity :math:`p`. The bonds ``u, l, r, d`` of the first layer
are those of the purification. The row bonds of the second layer are renumbered by the charge ``Q`` of
``s + t`` to the left in the row, and the charge of the ancilla by ``s``. Both layers then conserve the
charge, and a site depends on the others only through ``Q``, the charge ``R`` of ``s + t`` in its row and
that in the rows before. Charge conservation turns all signs that involve ancillas into those of single
sites. With the bonds ``v, p, q, e`` of the second layer (parities),

- the first layer has the sign ``u l + d (r + R) + k before``, with ``before`` for all earlier sites;
- the second layer has the sign ``v Q``;
- between the layers, ``v`` crosses ``l`` and ``d`` crosses ``q``.
"""

import jax
import jax.numpy as jnp
import numpy as np

from . import z2
from .boundary import complex_log, normalize, overlap
from .density import _basis
from .electrons import HOP, _turn
from .fermions import PARITY, left_parities
from .z2 import contract, permute

G = 4
D_STATES = 4


def left_charge(charge):
    """Charge of the sites to the left in the row."""
    down, up = left_parities(charge)
    return down + 2 * up


def string_charges(s, t):
    """The charges ``Q``, ``R`` and that of the rows before, for every site."""
    Q = left_charge(s ^ t)
    row = Q[:, -1] ^ s[:, -1] ^ t[:, -1]
    y = jnp.zeros_like(s)
    return Q, y + row[:, None], y + left_charge(row)[:, None]


_UP, _LEFT, _RIGHT, _DOWN = np.indices((G,) * 4)
_ANCILLA = _UP ^ _LEFT ^ _RIGHT ^ _DOWN


def site_layers(site, s, t, Q, row, above):
    """Both layers (4, 4, 4, 4, h, h, h, h, 1) of one site, with legs up, left, right, down and ancilla."""
    p = jnp.asarray(PARITY)
    states = D_STATES * (_ANCILLA ^ s)
    first = site[s + states, _UP, _LEFT, _RIGHT]
    second = site[t + states, _UP, _LEFT ^ Q, _RIGHT ^ Q ^ s ^ t].conj()
    sign = p[_UP] * p[_LEFT] + p[_DOWN] * (p[_RIGHT] + p[row])
    signs = sign + p[_ANCILLA ^ s] * p[above ^ Q], p[_UP] * p[Q]
    return tuple(
        (layer * (1 - 2 * (sign % 2)).astype(site.dtype)[..., None, None, None, None])[
            ..., None
        ]
        for layer, sign in zip((first, second), signs, strict=True)
    )


def layers(tensors, s, t):
    """Both layers (L, L, ...) of the element between the states ``s`` and ``t`` (L, L), see ``site_layers``.

    ``tensors`` are the stored ones (L, L, 16, 4, 4, 4, h, h, h, h), of total charge 0.
    """
    return jax.vmap(jax.vmap(site_layers))(tensors, s, t, *string_charges(s, t))


def crossed(tensor, legs, a, b):
    """A packed tensor with the sign of two crossing legs. It can have batch axes in front."""
    n = len(legs) - 1
    charges = np.indices((G,) * n)
    charge = dict(zip(legs, (*charges, np.bitwise_xor.reduce(charges)), strict=True))
    sign = 1 - 2 * (PARITY[charge[a]] * PARITY[charge[b]])
    shape = sign.shape + (1,) * len(legs)
    return tensor * jnp.asarray(sign.reshape(shape), tensor.dtype)


def closed(chi, h, like):
    """The environment beyond an end of a row, with legs (top, first layer, second layer, bottom)."""
    out = jnp.zeros_like(like, shape=(G, G, G, chi // G, h, h, chi // G))
    return out.at[..., 0, 0, 0, 0].set(1)


def trivial_boundary(L, chi, h, like):
    """The boundary beyond the first row, with legs (left, right, first layer, second layer)."""
    out = jnp.zeros_like(like, shape=(L, G, G, G, chi // G, chi // G, h, h))
    # No charge, and nothing on the bonds of the lattice.
    return out.at[:, 0, 0, 0, 0, 0, 0, 0].set(1)


def _enter(left, top, A):
    """A row environment after the upper boundary and the first layer."""
    out = crossed(contract("alpc,abuv->lpcbuv", left, top), "lpcbuv", "v", "l")
    return contract("lpcbuv,ulrdk->pcbvrdk", out, A)


def _pass_layers(left, top, A, B):
    """A row environment after the upper boundary and both layers, with the lower bonds open."""
    out = contract("pcbvrdk,vpqek->cbrqde", _enter(left, top, A), B)
    return crossed(out, "cbrqde", "d", "q")


def move_right(left, top, A, B, bottom):
    return contract("cbrqde,cfde->brqf", _pass_layers(left, top, A, B), bottom)


def move_left(right, top, A, B, bottom):
    out = contract("brqf,cfde->brqcde", right, bottom)
    out = contract("brqcde,vpqek->brcdvpk", crossed(out, "brqcde", "d", "q"), B)
    out = crossed(contract("brcdvpk,ulrdk->bcvpul", out, A), "bcvpul", "v", "l")
    return contract("bcvpul,abuv->alpc", out, top)


def _normalize(a):
    """``boundary.normalize`` that leaves a zero as it is, because elements of a density matrix can vanish."""
    zero = jnp.all(a == 0)
    new, lognorm = normalize(jnp.where(zero, jnp.ones_like(a), a))
    return jnp.where(zero, a, new), jnp.where(zero, 0, lognorm)


def _bases(blocks):
    """``z2.orthonormal`` with the derivative of ``density._basis``."""

    def one(Y):
        norm = jax.lax.stop_gradient(jnp.max(jnp.abs(Y)))
        empty = norm == 0
        identity = jnp.eye(*Y.shape, dtype=Y.dtype)
        return _basis(jnp.where(empty, identity, Y / jnp.where(empty, 1, norm)))

    return jax.vmap(one)(blocks)


def _project_row(boundary, A, B, behind):
    """Contract a row into a boundary, and project every site on the range of ``block @ behind``."""
    chi, h = boundary.shape[4], A.shape[-2]
    sizes = dict(c=chi, d=h, e=h, s=chi)

    def visit(carry, site):
        m, A, B, behind = site
        block, lognorm = _normalize(_pass_layers(carry, m, A, B))
        sample = z2._to_matrix(
            contract("cbrqde,brqs->cdes", block, behind), "cdes", "cde", "s"
        )
        Q = z2._to_tensor(_bases(sample), "cdes", "cde", "s", sizes, G)
        return contract("cdes,cbrqde->brqs", Q.conj(), block), (Q, lognorm)

    # Environments of the row so far have the legs (top, first layer, second layer, bottom).
    start = closed(G * chi, h, A)
    rest, (Q, lognorms) = jax.lax.scan(visit, start, (boundary, A, B, behind))
    last = contract("cdes,brqs->cdebrq", Q[-1], rest)
    last = contract("cdebrq,brqf->cdef", last, start)
    return permute(Q.at[-1].set(last), "cdes->csde"), jnp.sum(lognorms)


def absorb_row(boundary, A, B):
    """Contract a row of two layers into a boundary from above and truncate it.

    The sketch is the product with a random matrix product state below the row.
    """
    key = jax.random.key(0)
    below = jax.random.normal(key, boundary.shape, jnp.float32).astype(boundary.dtype)

    def step(right, site):
        return _normalize(move_left(right, *site))[0], right

    start = closed(G * boundary.shape[4], A.shape[-2], A)
    _, behind = jax.lax.scan(step, start, (boundary, A, B, below), reverse=True)
    return _project_row(boundary, A, B, behind)


def upside_down(A, B):
    """Layers of rows seen from below.

    The layers change places. The lower bonds then cross the row bonds on the other side of a site, which
    gives a sign to the ancilla, and one to the open bonds of the boundary, see ``from_below``.
    """
    return tuple(
        permute(crossed(layer, "ulrdk", leg, "k"), "ulrdk->dlruk")
        for layer, leg in ((B, "u"), (A, "d"))
    )


def from_below(boundaries):
    return permute(crossed(boundaries, "cfed", "e", "d"), "cfed->cfde")


def _boundaries(A, B, chi):
    """Boundaries above and below every row, and the logarithms of their norms."""
    flipped = upside_down(A[::-1], B[::-1])
    pairs = [jnp.stack(both, 1)[:-1] for both in zip((A, B), flipped, strict=True)]

    @jax.checkpoint
    def absorb(boundaries, rows):
        new, lognorm = jax.vmap(absorb_row)(boundaries, *rows)
        return new, (boundaries, lognorm)

    start = jnp.stack([trivial_boundary(len(A), chi, A.shape[-2], A)] * 2)
    last, (before, lognorms) = jax.lax.scan(absorb, start, pairs)
    both = jnp.concatenate([before, last[None]])
    logs = jnp.concatenate([jnp.zeros_like(lognorms[:1]), jnp.cumsum(lognorms, 0)])
    return both[:, 0], from_below(both[::-1, 1]), logs[:, 0] + logs[::-1, 1]


def _environments(top, A, B, bottom):
    """Normalized environments left and right of every column, and the logarithms of their norms."""
    end = closed(G * top.shape[4], A.shape[-2], A)

    @jax.checkpoint
    def to_right(left, column):
        new, lognorm = _normalize(move_right(left, *column))
        return new, (left, lognorm)

    @jax.checkpoint
    def to_left(right, column):
        new, lognorm = _normalize(move_left(right, *column))
        return new, (right, lognorm)

    columns = top, A, B, bottom
    last, (lefts, forward) = jax.lax.scan(to_right, end, columns)
    _, (rights, backward) = jax.lax.scan(to_left, end, columns, reverse=True)
    return lefts, rights, overlap(last, end), forward, backward


def _boundary(A, B, chi):
    """The boundary behind the rows of two layers (rows, L, ...), and the logarithm of its norm."""

    @jax.checkpoint
    def absorb(boundary, rows):
        return absorb_row(boundary, *rows)

    start = trivial_boundary(A.shape[1], chi, A.shape[-2], A)
    boundary, lognorms = jax.lax.scan(absorb, start, (A, B))
    return boundary, jnp.sum(lognorms)


def log_density(tensors, s, t, chi):
    """Complex logarithm of the density matrix element between the states ``s`` and ``t`` (L, L)."""
    A, B = layers(tensors, s, t)
    y = len(s) // 2
    top, above = _boundary(A[:y], B[:y], chi)
    bottom, below = _boundary(*upside_down(A[:y:-1], B[:y:-1]), chi)
    *_, value, forward, _ = _environments(top, A[y], B[y], from_below(bottom))
    return complex_log(value, jnp.sum(forward) + above + below)


def _row_hopping(tensors, n, top, A, B, bottom, reverse):
    """``<n|c1^+ c2 + h.c.|n'> rho(n', n) / rho(n, n)`` of the horizontal pairs, (2, L - 1).

    An electron of one spin can hop in one direction at most, so a pair has two connected states.
    """
    lefts, rights, _, forward, backward = _environments(top, A, B, bottom)
    hop = jnp.asarray(HOP)

    @jax.checkpoint
    def pair(left, right, value, scale, sites, n, top, bottom):
        def one(flip):
            new = n ^ flip
            order = slice(None, None, -1 if reverse else 1)
            element = hop[*n[order], *new[order]]
            first = site_layers(sites[0], new[0], n[0], 0, 0, 0)
            # The flip of the first site is the charge to the left of the second.
            second = site_layers(sites[1], new[1], n[1], flip, 0, 0)
            moved = move_right(left, top[0], *first, bottom[0])
            return element * overlap(
                moved, move_left(right, top[1], *second, bottom[1])
            )

        return jax.vmap(one)(jnp.array([1, 2])) * scale / value

    def both(a):
        return jnp.stack([a[:-1], a[1:]], 1)

    values = jax.vmap(overlap)(lefts[1:], rights[:-1])
    # ``lefts[x + 1]`` and ``rights[x]`` were divided by their norms.
    scale = jnp.exp(-forward[:-1] - backward[1:]).astype(values.dtype)
    pairs = map(both, (tensors, n, top, bottom))
    return jax.vmap(pair)(lefts[:-1], rights[1:], values, scale, *pairs).T


def local_energy(tensors, n, terms, chi):
    """Local estimator ``sum_t <n|O|t> rho(t, n) / rho(n, n)`` of the operator with these ``ElectronTerms``."""

    def hops(tensors, n, amplitudes, reverse):
        A, B = layers(tensors, n, n)
        tops, bottoms, _ = _boundaries(A, B, chi)
        rows = tensors, n, tops, A, B, bottoms
        found = jax.lax.map(lambda row: _row_hopping(*row, reverse), rows)
        return jnp.sum(amplitudes * found)

    horizontal = hops(tensors, n, terms.rows, False)
    vertical = hops(_turn(tensors, 0), n.T, terms.columns, True)
    return horizontal + vertical + terms.diagonal(n)
