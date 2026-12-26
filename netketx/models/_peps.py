"""Boundary contraction of an open square tensor network for one configuration.

The network is described by its site tensors with the physical index first
and by a function that fixes that index. The same code then serves PEPS
(single layer) and PEPDO (double layer, bond dimension D^2). After the
physical index the legs are ordered as in the models' parameters:

    corners  [right or left, down or up]
    borders  up/down:    [left, right, down or up]
             left/right: [up or down, right or left, down or up]
    grid     [up or down, left, right, down or up]

Rows are absorbed into the top and the bottom boundary at the same time: the
two sweeps are the same computation on mirrored data, so they run as one
vmapped sweep. The two boundaries are then contracted column by column. The
tensors of a row are selected when the row is absorbed, so only one row of
(possibly double-layer) tensors per boundary is alive at a time.
"""

from functools import partial
from operator import itemgetter
from typing import NamedTuple

import jax
import jax.numpy as jnp

from netketx.nn import STORE_FACTORS, svd, svd_eigh, tensor_svd

SVD = {"eigh": svd_eigh, "builtin": svd}


class Sites(NamedTuple):
    """Site tensors of an L x L lattice, physical index first on every site."""

    left_up: jax.Array
    right_up: jax.Array
    left_dn: jax.Array
    right_dn: jax.Array
    up: jax.Array  # [L-2, d, ...] from left to right
    dn: jax.Array
    left: jax.Array  # [L-2, d, ...] from top to bottom
    right: jax.Array
    grid: jax.Array  # [L-2, L-2, d, ...] rows from top to bottom


def _absorb(pick, boundary, row):
    """Contract one lattice row into a boundary; the bonds multiply."""
    left, right, middle = boundary
    left_site, right_site, sites, qn = row
    left_site = pick(left_site, *(q[0] for q in qn))
    right_site = pick(right_site, *(q[-1] for q in qn))
    sites = jax.vmap(pick)(sites, *(q[1:-1] for q in qn))
    D = sites.shape[-1]
    left = jnp.einsum("ml,lio->mio", left, left_site).reshape(-1, D)
    right = jnp.einsum("ml,lio->mio", right, right_site).reshape(-1, D)
    middle = jnp.einsum("xlijk,xmnl->xminjk", sites, middle)
    count, m, i, n, j, _ = middle.shape
    return left, right, middle.reshape(count, m * i, n * j, D)


def _truncate(boundary, max_bond, svd_type):
    """Compress the bonds of a boundary to ``max_bond``, sweeping left to right."""
    if svd_type not in SVD:
        raise ValueError(f"Invalid svd_type: {svd_type}")
    decompose = partial(tensor_svd, decompose=SVD[svd_type])
    left, right, middle = boundary

    def pad(a, *sizes):
        return jnp.pad(a, [(0, size - n) for n, size in zip(a.shape, sizes)])

    def support(S, Vh):
        # A bond below ``max_bond`` is padded with zeros, which leaves singular
        # values that vanish. Their right vectors are arbitrary and would enter
        # the next truncation as if they carried weight, so they are dropped.
        keep = S[0] * len(S) * jnp.finfo(S.dtype).eps < S
        return jnp.where(keep.reshape(-1, *(1,) * (Vh.ndim - 1)), Vh, 0)

    two = jnp.einsum("mo,mnk->onk", left, middle[0])
    U, S, Vh = decompose(two, [0], [1, 2])
    D, bond = U.shape[0], Vh.shape[1]
    left = pad((U * S).T, max_bond, D)
    carry = pad(support(S, Vh), max_bond, bond, D)

    @partial(jax.checkpoint, policy=STORE_FACTORS)
    def step(carry, site):
        two = jnp.einsum("mio,ijk->mojk", carry, site)
        U, S, Vh = decompose(two, [0, 1], [2, 3], max_bond)
        return support(S, Vh), jnp.einsum("moi,i->mio", U, S)

    carry, compressed = jax.lax.scan(step, carry, middle[1:])

    two = jnp.einsum("mo,nmk->onk", right, carry)
    U, S, Vh = decompose(two, [0], [1, 2])
    Vh = support(S, Vh)
    right = pad((U * S).T, max_bond, D)
    last = pad(Vh.swapaxes(0, 1), max_bond, max_bond, D)
    return left, right, jnp.concatenate((compressed, last[None]))


def _sweep(pick, boundary, rows, max_bond, svd_type):
    """Absorb ``rows`` (leading axis) into one boundary."""
    count = rows[0].shape[0]
    if max_bond is None:
        # The bonds grow with every row, so the rows cannot share a scan body.
        for k in range(count):
            boundary = _absorb(pick, boundary, jax.tree.map(itemgetter(k), rows))
        return boundary

    def step(boundary, row):
        boundary = _absorb(pick, boundary, row)
        return _truncate(boundary, max_bond, svd_type), None

    # The first row takes the bonds from D to ``max_bond``; from then on every
    # row has the same shapes and the rest is a single scan.
    if count > 0:
        boundary, _ = step(boundary, jax.tree.map(itemgetter(0), rows))
    if count > 1:
        rest = jax.tree.map(lambda a: a[1:], rows)
        boundary, _ = jax.lax.scan(step, boundary, rest)
    return boundary


# An A100 or newer GPU multiplies single-precision matrices with about four digits
# by default. The truncations can amplify that error to the size of an amplitude.
@jax.default_matmul_precision("highest")
def contract(pick, sites, qn, max_bond=None, svd_type="eigh"):
    """Value of the network; exact when ``max_bond`` is None.

    ``pick(tensor, *labels)`` fixes the physical index of one site tensor
    given one label per layer, and ``qn`` holds the labels of each layer as
    an [L, L] array. The top and the bottom boundary each absorb L // 2 - 1
    rows; the top one also absorbs the middle row of an odd L, whose tensors
    are oriented like those above it.
    """
    rows = sites.grid.shape[0] // 2
    inner = slice(1, -1)

    def corners(up, dn, col):
        up = pick(up, *(q[0, col] for q in qn))
        return jnp.stack((up, pick(dn, *(q[-1, col] for q in qn))))

    def both(a):
        """The rows of the top half and, mirrored, those of the bottom half."""
        return jnp.stack((a[:rows], a[::-1][:rows]))

    boundary = (
        corners(sites.left_up, sites.left_dn, 0),
        corners(sites.right_up, sites.right_dn, -1),
        jax.vmap(jax.vmap(pick))(
            jnp.stack((sites.up, sites.dn)),
            *(jnp.stack((q[0, inner], q[-1, inner])) for q in qn),
        ),
    )
    mirrored = (
        both(sites.left),
        both(sites.right),
        both(sites.grid),
        tuple(both(q[inner]) for q in qn),
    )
    halves = jax.vmap(
        lambda boundary, rows: _sweep(pick, boundary, rows, max_bond, svd_type)
    )(boundary, mirrored)
    top, bottom = (jax.tree.map(itemgetter(k), halves) for k in (0, 1))
    if sites.grid.shape[0] % 2:
        centre = slice(rows, rows + 1)
        row = (
            sites.left[centre],
            sites.right[centre],
            sites.grid[centre],
            tuple(q[inner][centre] for q in qn),
        )
        top = _sweep(pick, top, row, max_bond, svd_type)

    @jax.checkpoint
    def step(edge, pair):
        up, dn = pair
        triangle = jnp.einsum("mi,ijl->mjl", edge, up)
        return jnp.einsum("mjl,mnl->nj", triangle, dn), None

    (left_up, right_up, up), (left_dn, right_dn, dn) = top, bottom
    edge = jnp.einsum("ml,il->mi", left_dn, left_up)
    edge, _ = jax.lax.scan(step, edge, (up, dn))
    return jnp.sum(edge * jnp.einsum("ml,il->mi", right_dn, right_up))
