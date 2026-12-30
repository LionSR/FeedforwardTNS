r"""Contractions of tensors that conserve parities, in blocks.

An index carries a charge in ``range(G)``. With ``G = 2`` it is the parity of the electrons, with
``G = 4`` the parities of the down and of the up electrons as two bits; charges add by ``xor``. Every
leg has as many indices of each charge. A tensor whose charges add up to zero is stored packed: axes of
length ``G`` for the charges of all legs but the last, whose charge follows, and then the legs at
``1 / G`` of their dimension. A product of two such tensors is ``G`` matrix products at ``1 / G`` of the
size, ``1 / G**2`` of the work of the dense one.
"""

from functools import cache, reduce
from itertools import product
from operator import xor

import jax
import jax.numpy as jnp
import numpy as np

from .boundary import normalize
from .kernels import einsum
from .kernels.einsum import wide


def _total(charges):
    return reduce(xor, charges, 0)


def _configurations(n, total, G):
    """All charges of ``n`` legs that add up to ``total``."""
    return [c for c in product(range(G), repeat=n) if _total(c) == total]


def _count(legs, G):
    return G ** max(0, len(legs) - 1)


@cache
def _matrix_plan(legs, rows, columns, G):
    """Where the blocks (charge, row charges, column charges) of a matrix are in a packed tensor."""
    blocks = range(G) if rows and columns else (0,)
    index = []
    for p in blocks:
        for r in _configurations(len(rows), p, G):
            for c in _configurations(len(columns), p, G):
                charge = dict(zip(rows + columns, r + c, strict=True))
                index.append([charge[leg] for leg in legs[:-1]])
    shape = len(blocks), _count(rows, G), _count(columns, G), len(legs) - 1
    return tuple(np.moveaxis(np.array(index).reshape(shape), -1, 0))


@cache
def _tensor_plan(legs, rows, columns, G):
    """The inverse: block, row and column position of every charge configuration of ``legs``."""
    n = len(legs) - 1
    out = np.zeros((3, *(G,) * n), int)
    for free in product(range(G), repeat=n):
        charge = dict(zip(legs, (*free, _total(free)), strict=True))
        r, c = (tuple(charge[leg] for leg in side) for side in (rows, columns))
        p = _total(r)
        position = (
            _configurations(len(side), p, G).index(side) if side else 0
            for side in (r, c)
        )
        out[(slice(None), *free)] = p, *position
    return tuple(out)


def _to_matrix(tensor, legs, rows, columns):
    blocks = tensor[_matrix_plan(legs, rows, columns, len(tensor))]
    n = 2 + len(rows)
    order = [3 + legs.index(leg) for leg in rows + columns]
    blocks = blocks.transpose(0, 1, *order[: len(rows)], 2, *order[len(rows) :])
    count = int(np.prod(blocks.shape[1:n]))
    return blocks.reshape(blocks.shape[0], count, -1)


def _to_tensor(matrix, legs, rows, columns, sizes, G):
    halves = [[sizes[leg] for leg in side] for side in (rows, columns)]
    shape = _count(rows, G), *halves[0], _count(columns, G), *halves[1]
    blocks = jnp.moveaxis(matrix.reshape(len(matrix), *shape), 2 + len(rows), 2)
    tensor = blocks[_tensor_plan(legs, rows, columns, G)]
    n = len(legs) - 1
    order = [n + (rows + columns).index(leg) for leg in legs]
    return tensor.transpose(*range(n), *order)


def contract(expression, a, b):
    """``einsum`` for two packed tensors that share at least one leg; every shared leg is summed."""
    inputs, out = expression.split("->")
    x, y = inputs.split(",")
    shared = "".join(leg for leg in x if leg in y)
    rows = "".join(leg for leg in x if leg not in shared)
    columns = "".join(leg for leg in y if leg not in shared)
    sizes = dict(zip(x, a.shape[len(x) - 1 :], strict=True))
    sizes |= dict(zip(y, b.shape[len(y) - 1 :], strict=True))
    left = _to_matrix(a, x, rows, shared)
    right = _to_matrix(b, y, shared, columns)
    # The default precision of some GPUs keeps ten bits, an error of 1e-3 in the energy per site.
    matrix = jnp.matmul(left, right, precision="highest")
    return _to_tensor(matrix, out, rows, columns, sizes, len(a))


def permute(tensor, expression):
    """Reorder the legs of a packed tensor, as in ``"abc->bac"``. It can have batch axes in front."""
    legs, out = expression.split("->")
    n = len(legs) - 1
    batch = tensor.ndim - 2 * n - 1
    G = tensor.shape[batch]
    index = np.zeros((n, *(G,) * n), int)
    for free in product(range(G), repeat=n):
        charge = dict(zip(out, (*free, _total(free)), strict=True))
        index[(slice(None), *free)] = [charge[leg] for leg in legs[:-1]]
    moved = tensor[(slice(None),) * batch + tuple(index)]
    axes = [batch + n + legs.index(leg) for leg in out]
    return moved.transpose(*range(batch + n), *axes)


def orthonormal(blocks):
    """Orthonormal bases of the columns of all blocks. An empty block gets an arbitrary basis."""

    def one(Y):
        norm = jnp.max(jnp.abs(Y))
        empty = norm == 0
        scaled = Y / jnp.where(empty, 1, norm)
        basis = jnp.eye(*Y.shape, dtype=Y.dtype)
        return einsum.orthonormal(jnp.where(empty, basis, scaled))

    return jax.vmap(one)(blocks)


# Environments have legs (upper boundary, row, lower boundary), boundaries (left, right, bulk), and
# sites (up, left, right, down).


def end(chi, D, G, like):
    """The environment beyond either end of a row.

    The last bonds carry the charge of the electrons in the row and in the rows behind a boundary. Each
    has one nonzero entry, at the first index of its charge, and the ones here select it.
    """
    # ``zeros_like`` keeps the device axes of ``like``, which a scan needs.
    out = jnp.zeros_like(like, shape=(G, G, chi // G, D // G, chi // G))
    return out.at[:, :, 0, 0, 0].set(1)


def _end_of(boundary):
    G, chi, D = boundary.shape[1], boundary.shape[3], boundary.shape[5]
    return end(G * chi, G * D, G, boundary)


def trivial_boundary(L, chi, D, G, like):
    out = jnp.zeros_like(like, shape=(L, G, G, chi // G, chi // G, D // G))
    return out.at[:, 0, 0, 0, 0, 0].set(1)


def move_right(left, top, site, bottom):
    out = contract("aib,axc->ibxc", left, top)
    return contract("bxpd,byd->xpy", contract("ibxc,cipd->bxpd", out, site), bottom)


def move_left(right, top, site, bottom):
    out = contract("xpy,axc->pyac", right, top)
    return contract("yaid,byd->aib", contract("pyac,cipd->yaid", out, site), bottom)


def hole(left, top, right, bottom):
    left = contract("aib,axc->ibxc", left, top)
    return contract("ibxc,xpbd->cipd", left, contract("xpy,byd->xpbd", right, bottom))


def _sketch(m, behind, site, vectors):
    """The part of the product behind a cut times test vectors.

    The test vectors of all sites form a matrix product state of bond dimension ``G`` for every column
    of the sketch, which keeps the charge: ``vectors`` (G, D / G, chi / G).
    """
    out = contract("aurs,ulrd->alds", contract("abu,brs->aurs", m, behind), site)
    return jnp.einsum("xypaldk,pdk->xyalk", out, vectors, precision="highest")


def _project(boundary, row, behind, complete=False):
    """Contract a row into a boundary, and project every site on the range of a sketch ``behind``."""
    _, G, _, chi, _, D = boundary.shape
    sizes = dict(k=chi, d=D, q=chi)
    noise = jax.random.normal(jax.random.key(1), (G, G * chi * D, chi), jnp.float32)

    def visit(carry, site):
        m, A, behind = site
        block = contract("klbu,ulrd->kbrd", contract("kal,abu->klbu", carry, m), A)
        sample = _to_matrix(contract("kbrd,brs->kds", block, behind), "kds", "kd", "s")
        Q = orthonormal(sample)
        if complete:
            # A sketch of low rank leaves columns of rounding error: replace only those.
            norms = jnp.linalg.norm(wide(Q), axis=1, keepdims=True)
            empty = norms < 3 * jnp.finfo(norms.dtype).eps ** 0.5
            filled = jnp.where(empty, noise / Q.shape[1] ** 0.5, wide(Q))
            Q = orthonormal(filled.astype(Q.dtype))
        Q = _to_tensor(Q, "kdq", "kd", "q", sizes, G)
        carry, lognorm = normalize(contract("kdq,kbrd->qbr", Q.conj(), block))
        return carry, (Q, lognorm)

    closed = _end_of(boundary)
    start = permute(closed, "als->sal")
    rest, (Q, lognorms) = jax.lax.scan(visit, start, (boundary, row, behind))
    last = contract("kdq,qs->kds", Q[-1], contract("qbr,brs->qs", rest, closed))
    return permute(Q.at[-1].set(last), "kdq->kqd"), jnp.sum(lognorms)


def mirror(boundary):
    return permute(boundary[::-1], "abu->bau")


def mirror_row(row):
    return permute(row[::-1], "ulrd->urld")


def absorb_row(boundary, row):
    """Contract a row into a boundary and truncate: a random sketch and one step of subspace iteration."""
    L, G, _, chi, _, D = boundary.shape
    vectors = jax.random.normal(jax.random.key(0), (L, G, D, chi), jnp.float32)
    vectors = vectors.astype(boundary.dtype)
    turned, turned_row = mirror(boundary), mirror_row(row)

    def sketch(behind, site):
        return normalize(_sketch(site[0], behind, *site[1:]))[0], behind

    # Every column of the sketch starts from the one entry at the end.
    closed = _end_of(boundary)
    columns = turned, turned_row, vectors
    last = closed.at[:, :, 0, 0].set(1)
    _, behind = jax.lax.scan(sketch, last, columns, reverse=True)
    left, _ = _project(turned, turned_row, behind)

    # The product times the first result is the sketch for the way back.
    def overlap(front, site):
        m, A, Q = site
        block = contract("klbu,ulrd->kbrd", contract("kal,abu->klbu", front, m), A)
        new = contract("kdq,kbrd->qbr", permute(Q.conj(), "kqd->kdq"), block)
        return normalize(new)[0], front

    # ``fronts`` holds everything right of a site in the original order.
    start = permute(closed, "als->sal")
    _, fronts = jax.lax.scan(overlap, start, (turned, turned_row, left))
    return _project(boundary, row, permute(fronts[::-1], "kbr->brk"))


def absorb_above(boundary, row, lefts):
    """``absorb_row`` with the environments ``lefts`` of a sweep over the row as the sketch."""
    turned, lognorm = _project(
        mirror(boundary), mirror_row(row), lefts[::-1], complete=True
    )
    return mirror(turned), lognorm
