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
from math import prod
from operator import xor

import jax
import jax.numpy as jnp
import numpy as np

from .boundary import normalize
from .fermions import PARITY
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
def _positions(legs, rows, columns, G):
    """Block, row and column position of every charge configuration of ``legs`` in a matrix."""
    counts = [
        {c: i for p in range(G) for i, c in enumerate(_configurations(len(side), p, G))}
        for side in (rows, columns)
    ]
    out = []
    for charges in _configurations(len(legs), 0, G):
        charge = dict(zip(legs, charges, strict=True))
        r, c = (tuple(charge[leg] for leg in side) for side in (rows, columns))
        out.append((_total(r), counts[0][r], counts[1][c]))
    return np.array(out)


@cache
def _plan(source, target, G):
    """For every block (charge, row charges, column charges) of ``target`` its place in ``source``."""
    legs = "".join(source)
    old, new = (_positions(legs, *sides, G) for sides in (source, target))
    index = np.zeros((3, *_blocks(target, G)), int)
    index[(slice(None), *new.T)] = old.T
    return tuple(index)


def _blocks(sides, G):
    return G if all(sides) else 1, *(_count(side, G) for side in sides)


def _regroup(matrix, source, target, sizes, G):
    """A matrix with the legs ``source``, a pair (rows, columns), as one with the legs ``target``.

    This only reorders the entries, so the transpose is the way back. The one that JAX finds would add the
    blocks up in a scatter, which takes longer on a GPU than the matrix products. A linear solve can be given
    its transpose, and keeps ``jvp`` and ``vmap``.
    """
    if source == target:
        return matrix

    def mover(source, target):
        rows, columns = source
        blocks, r, c = _blocks(source, G)
        halves = [[sizes[leg] for leg in side] for side in source]
        axes = [3 + (rows + columns).index(leg) for leg in "".join(target)]
        n = len(target[0])
        # On several devices the types of a solve tell apart what depends on the samples. With the zero the
        # indices do as well.
        zero = jnp.zeros_like(matrix, jnp.int32, shape=())
        index = tuple(
            jnp.asarray(i, jnp.int32) + zero for i in _plan(source, target, G)
        )

        def move(x):
            x = x.reshape(blocks, r, *halves[0], c, *halves[1])
            x = jnp.moveaxis(x, 2 + len(rows), 2).at[index]
            x = x.get(mode="promise_in_bounds", wrap_negative_indices=False)
            return x.transpose(0, 1, *axes[:n], 2, *axes[n:]).ravel()

        return move

    there, back = mover(source, target), mover(target, source)
    out = jax.lax.custom_linear_solve(
        back,
        matrix.ravel(),
        solve=lambda _, x: there(x),
        transpose_solve=lambda _, x: back(x),
    )
    blocks, r, c = _blocks(target, G)
    return out.reshape(blocks, r * _size(target[0], sizes), c * _size(target[1], sizes))


def matmul(a, b):
    # The default precision of some GPUs keeps ten bits, an error of 1e-3 in the energy per site.
    return jnp.matmul(a, b, precision="highest")


def _size(legs, sizes):
    return prod(sizes[leg] for leg in legs)


def _sizes(tensor, legs):
    return dict(zip(legs, tensor.shape[len(legs) - 1 :], strict=True))


def _to_matrix(tensor, legs, rows, columns):
    # A packed tensor is the matrix whose rows have all legs.
    G, sizes = len(tensor), _sizes(tensor, legs)
    packed = tensor.reshape(1, -1, 1)
    return _regroup(packed, (legs, ""), (rows, columns), sizes, G)


def _to_tensor(matrix, legs, rows, columns, sizes, G):
    packed = _regroup(matrix, (rows, columns), (legs, ""), sizes, G)
    return packed.reshape(*(G,) * (len(legs) - 1), *(sizes[leg] for leg in legs))


def crossing(charges, pairs):
    """The sign of pairs of crossing legs, from the charges of all legs."""
    odd = sum(PARITY[charges[a]] * PARITY[charges[b]] for a, b in pairs)
    return 1 - 2 * (odd % 2)


def _cross(matrix, sides, pairs, sizes, G):
    """A matrix with the legs ``sides`` times the sign of pairs of crossing legs."""
    legs = "".join(sides)
    charges = dict(zip(legs, np.array(_configurations(len(legs), 0, G)).T, strict=True))
    sign = np.zeros(_blocks(sides, G))
    sign[tuple(_positions(legs, *sides, G).T)] = crossing(charges, pairs)
    blocks, r, c = sign.shape
    split = matrix.reshape(blocks, r, _size(sides[0], sizes), c, _size(sides[1], sizes))
    sign = jnp.asarray(sign[:, :, None, :, None], matrix.dtype)
    return (split * sign).reshape(matrix.shape)


def product_of(expression, *tensors, crossings=()):
    """Contract packed tensors from left to right into a matrix with the legs ``"rows|columns"``.

    Every tensor must share a leg with the product of those before it. An intermediate product changes its
    order once, straight to that of the next matrix product.

    Args:
        crossings: pairs of legs that cross, which gives a sign. A product gets it as soon as it has both.
    """
    inputs, out = expression.split("->")
    first, *others = inputs.split(",")
    G, crossings = len(tensors[0]), set(crossings)
    # A packed tensor is the matrix whose rows have all legs.
    sides, sizes = (first, ""), _sizes(tensors[0], first)
    matrix = tensors[0].reshape(1, -1, 1)
    for legs, tensor in zip(others, tensors[1:], strict=True):
        before = "".join(sides)
        shared = "".join(leg for leg in before if leg in legs)
        rows = "".join(leg for leg in legs if leg not in shared)
        # The longest legs come last: the entries along them then stay next to each other in memory.
        columns = "".join(
            sorted((leg for leg in before if leg not in shared), key=sizes.get)
        )
        left = _to_matrix(tensor, legs, rows, shared)
        right = _regroup(matrix, sides, (shared, columns), sizes, G)
        matrix = matmul(left, right)
        sides, sizes = (rows, columns), sizes | _sizes(tensor, legs)
        found = {pair for pair in crossings if set(pair) <= set(rows + columns)}
        if found:
            matrix = _cross(matrix, sides, found, sizes, G)
            crossings -= found
    if crossings:
        raise ValueError(f"The legs {crossings} are never open together.")
    return _regroup(matrix, sides, tuple(out.split("|")), sizes, G)


def contract(expression, *tensors, crossings=()):
    """The packed tensor of ``product_of``, for legs as in ``einsum``: every shared leg is summed."""
    inputs, out = expression.split("->")
    packed = product_of(f"{inputs}->{out}|", *tensors, crossings=crossings)
    sizes = {}
    for legs, tensor in zip(inputs.split(","), tensors, strict=True):
        sizes |= _sizes(tensor, legs)
    return packed.reshape(
        *(len(tensors[0]),) * (len(out) - 1), *(sizes[leg] for leg in out)
    )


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


def orthonormal(blocks, kernel=einsum.orthonormal):
    """Orthonormal bases of the columns of all blocks. An empty block gets an arbitrary basis."""

    def one(Y):
        basis = jnp.eye(*Y.shape, dtype=Y.dtype)
        return kernel(jnp.where(jnp.any(Y != 0), Y, basis))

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
    return contract("aib,axc,cipd,byd->xpy", left, top, site, bottom)


def move_left(right, top, site, bottom):
    return contract("xpy,axc,cipd,byd->aib", right, top, site, bottom)


def hole(left, top, right, bottom):
    left = contract("aib,axc->ibxc", left, top)
    return contract("ibxc,xpbd->cipd", left, contract("xpy,byd->xpbd", right, bottom))


def _sketch(m, behind, site, vectors):
    """The part of the product behind a cut times test vectors.

    The test vectors of all sites form a matrix product state of bond dimension ``G`` for every column
    of the sketch, which keeps the charge: ``vectors`` (G, D / G, chi / G).
    """
    out = contract("abu,brs,ulrd->alds", m, behind, site)
    return jnp.einsum("xypaldk,pdk->xyalk", out, vectors, precision="highest")


def _project(boundary, row, behind, complete=False):
    """Contract a row into a boundary, and project every site on the range of a sketch ``behind``."""
    _, G, _, chi, _, D = boundary.shape
    sizes = dict(k=chi, d=D, q=chi)
    noise = jax.random.normal(jax.random.key(1), (G, G * chi * D, chi), jnp.float32)

    def visit(carry, site):
        m, A, behind = site
        block = contract("kal,abu,ulrd->kbrd", carry, m, A)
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
        block = contract("kal,abu,ulrd->kbrd", front, m, A)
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
