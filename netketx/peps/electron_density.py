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
from .boundary import (
    absorb_rows,
    complex_log,
    cut_row,
    map_rows,
    normalize,
    overlap,
    scan_columns,
)
from .electrons import HOP, _turn
from .fermions import PARITY, left_parities
from .kernels.two_layers import orthonormal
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
    charges = dict(zip(legs, (*charges, np.bitwise_xor.reduce(charges)), strict=True))
    sign = z2.crossing(charges, [(a, b)])
    shape = sign.shape + (1,) * len(legs)
    return tensor * jnp.asarray(sign.reshape(shape), tensor.dtype)


def cut(A, B, top, bottom):
    """The layers (L, ...) of a row between two boundaries as a list of sites, without the missing bonds.

    An open edge leaves the first index of a bond, with the charge that the bond carries.
    """
    # ``cut_row`` takes the four bonds last, so the ancilla axis of length 1 is set aside.
    row = cut_row((A[..., 0], B[..., 0]), top[0].shape[-1], bottom[0].shape[-1])
    return [(a[..., None], b[..., None]) for a, b in row]


def closed(like):
    """The environment beyond an end of a row, with legs (top, first layer, second layer, bottom)."""
    return jnp.ones_like(like, shape=(G, G, G, 1, 1, 1, 1))


def trivial_boundary(L, like):
    """The boundary beyond the first row, a tensor with legs (left, right, first layer, second layer) per site."""
    # No charge, and nothing on the bonds of the lattice.
    return (jnp.zeros_like(like, shape=(G, G, G, 1, 1, 1, 1)).at[0, 0, 0].set(1),) * L


#: The second layer lies over the first one where these bonds cross.
CROSSINGS = "vl", "dq"


def move_right(left, top, A, B, bottom):
    expression = "alpc,abuv,ulrdk,vpqek,cfde->brqf"
    return contract(expression, left, top, A, B, bottom, crossings=CROSSINGS)


def move_left(right, top, A, B, bottom):
    expression = "brqf,cfde,vpqek,ulrdk,abuv->alpc"
    return contract(expression, right, bottom, B, A, top, crossings=CROSSINGS)


def _bonds(L, chi, h):
    """Indices per charge of the bonds of a boundary: ``chi / G``, or fewer where these are exact."""
    from_left = [1] + [G * h**2 * (G * h) ** (2 * x) for x in range(L)]
    from_right = [(G * h) ** (2 * x) for x in range(L + 1)][::-1]
    return [min(chi // G, *both) for both in zip(from_left, from_right, strict=True)]


def absorb_row(boundary, A, B, chi):
    """Contract a row of two layers into a boundary from above and truncate it.

    Every site is projected on the range of a sketch, the product with a random matrix product state below
    the row.

    Args:
        boundary: None for the first row.

    Returns:
        The new boundary and the logarithm of the norm that was divided out.
    """
    L, h = len(A), A.shape[-2]
    if boundary is None:
        boundary = trivial_boundary(L, A)
    bonds = _bonds(L, chi, h)
    keys = jax.random.split(jax.random.key(0), L)
    below = [
        jax.random.normal(
            keys[x], (G, G, G, *bonds[x : x + 2], h, h), jnp.float32
        ).astype(A.dtype)
        for x in range(L)
    ]
    sites = cut(A, B, boundary, below)

    # The backward pass repeats every step instead of storing its large intermediate tensors.
    @jax.checkpoint
    def project(left, column):
        top, (A, B), behind = column
        sizes = dict(zip("brqs", behind.shape[3:], strict=True))
        sizes |= dict(c=left.shape[-1], d=h, e=h)
        # The rows of these matrices are the legs that the new bond ``s`` replaces.
        expression = "alpc,abuv,ulrdk,vpqek->cde|rqb"
        block = z2.product_of(expression, left, top, A, B, crossings=CROSSINGS)
        block, lognorm = normalize(block)
        sample = z2.matmul(block, z2._to_matrix(behind, "brqs", "rqb", "s"))
        # This kernel has the derivative that a sketch of nearly lower rank needs.
        Q = z2.orthonormal(sample, orthonormal)
        rest = z2.matmul(Q.conj().mT, block)
        rest = z2._to_tensor(rest, "brqs", "s", "rqb", sizes, G)
        # The environment has the legs (top, first layer, second layer, bottom).
        return rest, (z2._to_tensor(Q, "csde", "cde", "s", sizes, G), lognorm)

    end = closed(A)
    columns = list(zip(boundary, sites, below, strict=True))
    first, out = scan_columns(jax.checkpoint(to_left), end, columns[1:], reverse=True)
    behind = first, *(right for right, _ in out[:-1])
    columns = list(zip(boundary[:-1], sites[:-1], behind, strict=True))
    rest, out = scan_columns(project, end, columns)
    # Nothing lies behind the last site, which needs no projection.
    expression = "alpc,abuv,ulrdk,vpqek,brqf->cfde"
    last = contract(
        expression, rest, boundary[-1], *sites[-1], end, crossings=CROSSINGS
    )
    last, lognorm = normalize(last)
    new, lognorms = zip(*out, strict=True)
    return (*new, last), sum(lognorms) + lognorm


def upside_down(A, B):
    """Layers of rows seen from below.

    The layers change places. The lower bonds then cross the row bonds on the other side of a site, which
    gives a sign to the ancilla, and one to the open bonds of the boundary, see ``from_below``.
    """
    return tuple(
        permute(crossed(layer, "ulrdk", leg, "k"), "ulrdk->dlruk")
        for layer, leg in ((B, "u"), (A, "d"))
    )


def from_below(boundary):
    """A boundary of rows upside down as the one below the rows."""
    return tuple(permute(crossed(m, "cfed", "e", "d"), "cfed->cfde") for m in boundary)


def to_left(right, column):
    """A step of ``scan_columns`` from right to left. Returns also the environment that it started from."""
    top, site, bottom = column
    new, lognorm = normalize(move_left(right, top, *site, bottom))
    return new, (right, lognorm)


def to_right(left, column):
    top, site, bottom = column
    new, lognorm = normalize(move_right(left, top, *site, bottom))
    return new, (left, lognorm)


def _boundary(A, B, chi):
    """The boundary behind the rows of two layers (rows, L, ...), and the logarithm of its norm."""
    if not len(A):
        return trivial_boundary(A.shape[1], A), 0.0

    def absorb(boundary, rows):
        return absorb_row(boundary, *rows, chi)

    boundary, first = absorb(None, (A[0], B[0]))
    boundary, lognorms = jax.lax.scan(absorb, boundary, (A[1:], B[1:]))
    return boundary, first + jnp.sum(lognorms)


def log_density(tensors, s, t, chi):
    """Complex logarithm of the density matrix element between the states ``s`` and ``t`` (L, L)."""
    A, B = layers(tensors, s, t)
    y = len(s) // 2
    top, above = _boundary(A[:y], B[:y], chi)
    bottom, below = _boundary(*upside_down(A[:y:-1], B[:y:-1]), chi)
    bottom = from_below(bottom)
    end = closed(A)
    columns = list(zip(top, cut(A[y], B[y], top, bottom), bottom, strict=True))
    last, out = scan_columns(jax.checkpoint(to_right), end, columns)
    lognorms = sum(lognorm for _, lognorm in out)
    return complex_log(overlap(last, end), lognorms + above + below)


def _row_hopping(tensors, n, top, A, B, bottom, reverse):
    """``<n|c1^+ c2 + h.c.|n'> rho(n', n) / rho(n, n)`` of the horizontal pairs, (2, L - 1).

    An electron of one spin can hop in one direction at most, so a pair has two connected states.
    """
    columns = list(zip(top, cut(A, B, top, bottom), bottom, strict=True))
    end = closed(A)
    last, out = scan_columns(jax.checkpoint(to_right), end, columns[:-1])
    lefts, forward = zip(*out, strict=True)
    lefts = *lefts, last
    first, out = scan_columns(jax.checkpoint(to_left), end, columns[1:], reverse=True)
    rights, backward = zip(*out, strict=True)
    rights = first, *rights
    sites = cut_row(tensors, top[0].shape[-1], bottom[0].shape[-1])
    hop = jnp.asarray(HOP)

    @jax.checkpoint
    def pair(left, right, sites, n, top, bottom):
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

        return jax.vmap(one)(jnp.array([1, 2]))

    def ratios(x):
        both = slice(x, x + 2)
        found = pair(
            lefts[x], rights[x + 1], sites[both], n[both], top[both], bottom[both]
        )
        # ``lefts[x + 1]`` and ``rights[x]`` were divided by their norms.
        value = overlap(lefts[x + 1], rights[x])
        return found * jnp.exp(-forward[x] - backward[x]).astype(value.dtype) / value

    return jnp.stack([ratios(x) for x in range(len(n) - 1)], axis=1)


def local_energy(tensors, n, terms, chi):
    """Local estimator ``sum_t <n|O|t> rho(t, n) / rho(n, n)`` of the operator with these ``ElectronTerms``."""

    def hops(tensors, n, amplitudes, reverse):
        A, B = layers(tensors, n, n)
        both_ways = (A, B), upside_down(A[::-1], B[::-1])
        rows = jax.tree.map(lambda *a: jnp.stack(a, 1)[:-1], *both_ways)
        absorb = jax.vmap(lambda boundary, rows: absorb_row(boundary, *rows, chi))
        boundaries, *_ = absorb_rows(absorb, rows)

        def visit(y, top, bottom):
            bottom = from_below(bottom)
            return _row_hopping(tensors[y], n[y], top, A[y], B[y], bottom, reverse)

        found = map_rows(visit, boundaries, trivial_boundary(len(n), A))
        return jnp.sum(amplitudes * found)

    horizontal = hops(tensors, n, terms.rows, False)
    vertical = hops(_turn(tensors, 0), n.T, terms.columns, True)
    return horizontal + vertical + terms.diagonal(n)
