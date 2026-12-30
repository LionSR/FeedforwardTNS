r"""Boundary-MPS environments of an open PEPS, for amplitudes and gradients.

With the boundary :math:`\mathrm{top}` of the rows above a row and :math:`\mathrm{bottom}` of the rows
below,

.. math::

    \psi = \langle \mathrm{top} | \, \mathrm{row} \, | \mathrm{bottom} \rangle .

The boundaries of all rows cost two sweeps of the lattice. An amplitude is linear in every site tensor,
so its derivative is the network without that tensor. Differentiating the truncations is not needed.

``absorb_row`` truncates with a fixed random sketch, the successive randomized compression of Camaño,
Epperly and Tropp (Quantum 10, 2022 (2026)). It needs matrix products and small Cholesky factorizations,
which run fast in batches on a GPU, and works in single precision.

A site tensor has legs (up, left, right, down). The array of all site tensors is zero-padded to a uniform
shape, with index 0 of a padded leg standing for the missing bond of an open boundary, and ``cut_row``
removes the padding. A boundary is a tuple with one tensor per column, with legs (left, right, towards the
bulk) and unit norm up to a logarithm that is kept apart. Its outer bonds have dimension 1 and all others
``chi``. Only the sites away from the edges then need contractions of full size.

Results through different rows differ by the truncation error, which their spread measures.

``chi`` is the bond dimension of a boundary, and ``kernel`` a module of ``kernels``.
"""

from functools import partial

import jax
import jax.numpy as jnp

from .kernels import einsum
from .kernels.einsum import contract, unit_scale, wide


def scan_columns(visit, start, columns, reverse=False):
    """``jax.lax.scan`` written out over the columns of a row, whose tensors differ in shape.

    Without a loop XLA need not copy the input of every step out of one array and its result into another,
    which takes nearly as long as the contractions.

    Args:
        columns: a list with the input of every column.

    Returns:
        The last carry, and the list of the outputs.
    """
    out = [None] * len(columns)
    order = reversed(range(len(columns))) if reverse else range(len(columns))
    for x in order:
        start, out[x] = visit(start, columns[x])
    return start, out


def select(site_tensors, qn):
    """Site tensors (L, L, D, D, D, D) of the configuration ``qn`` (L, L)."""
    L = qn.shape[0]
    rows, cols = jnp.arange(L)[:, None], jnp.arange(L)[None, :]
    return site_tensors[rows, cols, qn]


def cut_row(row, up, down):
    """The tensors (..., up, left, right, down) of a row (L, ..., D, D, D, D) without the missing bonds.

    ``up`` and ``down`` are the dimensions of these bonds, 1 at the edge of the lattice.
    """
    end = len(row) - 1
    return tuple(
        row[x][
            ...,
            :up,
            slice(1 if x == 0 else None),
            slice(1 if x == end else None),
            :down,
        ]
        for x in range(end + 1)
    )


def trivial_boundary(L, dtype):
    """The boundary MPS before any row is absorbed: the scalar 1 on every site."""
    return (jnp.ones((1, 1, 1), dtype),) * L


def closed(dtype):
    """The environment beyond the end of a row."""
    return jnp.ones((1, 1, 1), dtype)


def normalize(a):
    """``a`` over its norm, and the logarithm of the norm. A zero tensor stays zero, with logarithm 0."""
    scaled, scale = unit_scale(wide(a))
    square = jnp.sum(scaled.real**2 + scaled.imag**2)
    norm = jnp.sqrt(jnp.where(square > 0, square, 1))
    return (scaled / norm).astype(a.dtype), jnp.log(norm) + jnp.log(scale)


def _pad(a, size, axis):
    widths = [(0, 0)] * a.ndim
    widths[axis] = 0, size - a.shape[axis]
    return jnp.pad(a, widths)


def absorb_row(boundary, row, chi, kernel, complete=False):
    """Contract a row (L, D, D, D, D) into a boundary MPS and truncate it to the bond dimension ``chi``.

    ``absorb_variants`` from the other side leaves the product behind every site times an orthonormal
    basis close to the best one. A sweep back projects on the range of that: one step of subspace
    iteration, without the square of the singular values. Half precision skips it: rounding hides the
    gain. The first row skips it because its bonds are not truncated.

    Args:
        boundary: None for the first row, which no boundary precedes.
        complete: fill the bonds behind the first row up to ``chi`` with random directions. ``project_back``
            then gets ``chi`` different test vectors from this boundary.

    Returns:
        The new boundary, and the logarithm of the norm that was divided out. The part of the boundary
        left of every bond is orthonormal, as ``project_back`` needs for its test vectors.
    """
    states = jnp.zeros(len(row), int)
    if boundary is None and row.shape[-1] <= chi:
        return _first_row(row, chi, kernel, complete)[:2]
    if boundary is None:
        boundary = trivial_boundary(len(row), row.dtype)
    if jnp.finfo(row.dtype).bits == 16:
        return absorb_variants(boundary, row[:, None], states, chi, kernel)[:2]
    mirrored = row[::-1].swapaxes(-3, -2)
    *_, maps = absorb_variants(mirror(boundary), mirrored[:, None], states, chi, kernel)
    # Nothing lies behind the last column.
    behind = [*(m.transpose(1, 2, 0) for m in maps[::-1]), None]
    return project_row(boundary, row, behind, chi, kernel)[:2]


def _first_row(row, chi, kernel, complete=False):
    """``absorb_variants`` for the first row, whose bonds are at most ``chi``."""
    # The unit vectors are test vectors for the whole space. As many random ones are nearly dependent.
    L, D = len(row), row.shape[-1]
    behind = [jnp.eye(D, dtype=row.dtype)[None]] * L
    trivial = trivial_boundary(L, row.dtype)
    return project_row(trivial, row, behind, chi, kernel, complete)


def absorb_variants(boundary, tensors, states, chi, kernel):
    """``absorb_row`` for a row that is also needed with one site in another state.

    The random vectors mix the states of the site next to each cut. The basis then holds the row with
    that site replaced, and not only the row itself.

    Args:
        boundary: None for the first row.
        tensors: (L, d, D, D, D, D).
        states: (L,) current states.

    Returns:
        The boundary, the logarithm of its norm, and for every column but the last a map
        (new bond, old bond, row bond). A map takes the exact left part of the product up to its column
        to the basis of the boundary.
    """
    L, d, D = *tensors.shape[:2], tensors.shape[-1]
    row = tensors[jnp.arange(L), states]
    if boundary is None and chi >= D:
        return _first_row(row, chi, kernel)
    if boundary is None:
        boundary = trivial_boundary(L, row.dtype)
    real = jnp.finfo(tensors.dtype).dtype
    key = jax.random.key(0)
    vectors = jax.random.normal(key, (L, D, chi), real)
    if d > 1:
        mixtures = jax.random.normal(jax.random.fold_in(key, 1), (L, d, chi), real)
    else:
        mixtures = jnp.ones((L, 1, chi), real)

    def sketch(behind, site):
        m, variants, state, w, mixture = site
        out = kernel.sketch(m, behind[0], variants, w.astype(m.dtype))
        mixed = contract("pals,ps->als", out, mixture)
        return (normalize(out[state])[0], normalize(mixed)[0]), behind[1]

    end = jnp.ones((1, 1, chi), row.dtype)
    variants = cut_row(tensors, boundary[0].shape[-1], D)
    columns = list(zip(boundary, variants, states, vectors, mixtures, strict=True))
    # The first column needs no test vectors if its basis is complete.
    first = int(chi >= D)
    last, behind = scan_columns(sketch, (end, end), columns[first + 1 :], reverse=True)
    behind = [None] * first + [last[1], *behind]
    return project_row(boundary, row, behind, chi, kernel)


def fill_empty(Q, kernel):
    """Replace the empty columns of an orthonormal basis by random directions.

    A sketch of low rank leaves columns of rounding error. Only those are replaced: noise in the other
    columns is lost signal, and a row can make the signal smaller by many orders of magnitude.
    """
    noise = jax.random.normal(
        jax.random.key(1), Q.shape, jnp.finfo(wide(Q).dtype).dtype
    )
    norms = jnp.linalg.norm(wide(Q), axis=0)
    empty = norms < 3 * jnp.finfo(norms.dtype).eps ** 0.5
    filled = jnp.where(empty, noise / len(Q) ** 0.5, wide(Q)).astype(Q.dtype)
    return kernel.orthonormal(filled)


def project_row(boundary, row, behind, chi, kernel, complete=False):
    """Contract a row into a boundary MPS and project every site on the range of a sketch.

    Args:
        boundary: tuple of tensors (old chi, old chi, D).
        row: (L, D, D, D, D).
        behind: for every column the product (old chi, D, vectors) of both behind it times at most ``chi``
            test vectors. The last one is not used, nor the first one if ``D <= chi``.
        complete: add random directions if the sketch has a rank below ``chi``.

    Returns:
        See ``absorb_variants``.
    """
    D, end = row.shape[-1], len(row) - 1
    row = cut_row(row, boundary[0].shape[-1], D)

    def project(carry, x):
        m, A = boundary[x], row[x]
        k = len(carry)
        if x == end:
            new, lognorm = normalize(einsum.block(carry, m, A)[:, :, 0])
            return None, (new.swapaxes(1, 2), lognorm, None)
        if k * D <= chi:
            # The basis is complete, so nothing is projected.
            Q = jnp.eye(k * D, dtype=A.dtype).reshape(k, D, k * D)
            # On several devices the types of a scan tell apart what depends on the samples. This does now.
            Q = jnp.where(A.ravel()[0] == 0, Q, Q)
            new = einsum.block(carry, m, A)
            new = new.reshape(k * D, *new.shape[2:])
        else:
            sample = kernel.close(carry, m, A, behind[x]).reshape(k * D, -1)
            sample = _pad(sample, chi, 1) if complete else sample
            Q = kernel.orthonormal(sample)
            Q = (fill_empty(Q, kernel) if complete else Q).reshape(k, D, -1)
            new = kernel.project(carry, m, A, Q)
        carry, lognorm = normalize(_pad(new, chi, 0))
        return carry, (_pad(Q, chi, 2).swapaxes(1, 2), lognorm, carry)

    _, out = scan_columns(project, closed(row[0].dtype), list(range(end + 1)))
    new, lognorms, maps = zip(*out, strict=True)
    return new, sum(lognorms), maps[:-1]


def project_back(boundary, row, front, chi, kernel):
    """``project_row`` from the right; ``front`` (chi, D, vectors) is in front of every site.

    The sampler sketches with the rows below, which it changes later: a row near the end gives fewer
    than ``chi`` directions, and the new states need others.
    """
    mirrored = row[::-1].swapaxes(-3, -2)
    new, lognorm, _ = project_row(
        mirror(boundary), mirrored, front[::-1], chi, kernel, complete=True
    )
    return mirror(new), lognorm


def absorb_rows(absorb, rows):
    """Absorb rows one after the other.

    Args:
        absorb: a function of a boundary, None for the first row, and of a row. It returns the new boundary
            and anything else.
        rows: (n, L, ...), or a tuple of such arrays.

    Returns:
        The boundaries after every row, stacked, and what else ``absorb`` returned: for the first row, whose
        shapes can differ, and stacked for the others.
    """
    start, out = absorb(None, jax.tree.map(lambda a: a[0], rows))

    def step(boundary, row):
        new, out = absorb(boundary, row)
        return new, (new, out)

    _, (boundaries, others) = jax.lax.scan(
        step, start, jax.tree.map(lambda a: a[1:], rows)
    )
    boundaries = jax.tree.map(
        lambda a, b: jnp.concatenate([a[None], b]), start, boundaries
    )
    return boundaries, out, others


def map_rows(visit, boundaries, dtype):
    """Visit every row between the boundaries above and below it.

    Args:
        visit: a function of the index of a row and of the two boundaries. Its results have the same shapes
            for all rows.
        boundaries: from ``absorb_rows`` for the rows from the top and, in the second entry of the axis
            behind the first one, from the bottom. The last row of either is not needed.
    """
    L = len(boundaries)
    trivial = trivial_boundary(L, dtype)

    def take(k, way):
        return jax.tree.map(lambda a: a[k, way], boundaries)

    def between(y):
        return visit(y, take(y - 1, 0), take(L - 2 - y, 1))

    first = visit(0, trivial, take(L - 2, 1))
    last = visit(L - 1, take(L - 2, 0), trivial)
    parts = [jax.tree.map(lambda a: a[None], part) for part in (first, last)]
    if L > 2:
        # One row at a time takes a third of the memory of all rows at once, in the same time.
        parts.insert(1, jax.lax.map(between, jnp.arange(1, L - 1)))
    return jax.tree.map(lambda *a: jnp.concatenate(a), *parts)


def both_ways(sites, extra=0):
    """Rows from the top and rows from the bottom, the latter upside down: (L, 2, L, D, D, D, D).

    ``extra`` counts axes behind the four bonds.
    """
    upside_down = jnp.swapaxes(sites, -4 - extra, -1 - extra)[::-1]
    return jnp.stack([sites, upside_down], axis=1)


def row_environments(top, row, bottom, kernel):
    """Everything left and right of each column of a row, normalized, and the closed row.

    Args:
        row: (L, D, D, D, D).

    Returns:
        lefts, rights: for the columns before and after each column, (top chi, D, bottom chi).
        value, lognorm: the row is ``value * exp(lognorm)``.
    """
    row = cut_row(row, top[0].shape[-1], bottom[0].shape[-1])
    columns = [(t, site[None], b) for t, site, b in zip(top, row, bottom, strict=True)]

    def to_right(left, column):
        new, lognorm = normalize(kernel.move_right(left, *column)[0])
        return new, (left, lognorm)

    def to_left(right, column):
        return normalize(kernel.move_left(right, *column)[0])[0], right

    start = closed(row[0].dtype)
    last, out = scan_columns(to_right, start, columns)
    _, rights = scan_columns(to_left, start, columns, reverse=True)
    lefts, lognorms = zip(*out, strict=True)
    return lefts, rights, last[0, 0, 0], sum(lognorms)


def row_holes(top, row, bottom, lefts, rights, kernel):
    """The row (L, D, D, D, D) without each of its sites, divided by the row."""
    D = row.shape[-1]
    row = cut_row(row, top[0].shape[-1], bottom[0].shape[-1])

    def visit(site, left, *others):
        hole = wide(kernel.hole(left, *others))
        hole = hole / overlap(hole, site)
        return jnp.pad(hole, [(0, D - n) for n in hole.shape])

    return jnp.stack(list(map(visit, row, lefts, top, rights, bottom, strict=True)))


def overlap(a, b, expression=None):
    """Overlaps of environments. They can be small, so the result is never in half precision."""
    dtype = jnp.result_type(a.dtype, b.dtype, jnp.float32)
    if expression is None:
        return jnp.vdot(a.conj(), b, precision="highest", preferred_element_type=dtype)
    return contract(expression, a, b, preferred_element_type=dtype)


def complex_log(value, lognorm):
    return jnp.log(value + 0j) + lognorm


def _absorb_pair(chi, kernel):
    """``absorb_row`` for the top and the bottom boundary in one batch."""
    return jax.vmap(lambda boundary, row: absorb_row(boundary, row, chi, kernel))


@partial(jax.custom_jvp, nondiff_argnums=(1, 2))
def log_amplitude(sites, chi, kernel):
    r"""Complex :math:`\ln\psi` of the network ``sites`` (L, L, D, D, D, D).

    The derivative with respect to a site tensor is its environment divided by :math:`\psi`. It
    converges to the exact one with ``chi``, faster than the derivative of the truncated value, and
    holds no factorization in memory. ``grad``, ``jvp`` and ``vmap`` all apply.
    """
    L = len(sites)
    middle = L // 2
    top = bottom = None
    total = 0.0
    if L - 1 - middle:
        rows = both_ways(sites)[: L - 1 - middle]
        absorb = _absorb_pair(chi, kernel)
        pair, first = absorb(None, rows[0])
        pair, others = jax.lax.scan(absorb, pair, rows[1:])
        top, bottom = (tuple(m[way] for m in pair) for way in (0, 1))
        total = jnp.sum(first) + jnp.sum(others)
    # An even lattice has one more row above the middle than below it.
    for row in sites[L - 1 - middle : middle]:
        top, lognorm = absorb_row(top, row, chi, kernel)
        total = total + lognorm
    top, bottom = (
        trivial_boundary(L, sites.dtype) if b is None else b for b in (top, bottom)
    )
    *_, value, lognorm = row_environments(top, sites[middle], bottom, kernel)
    return complex_log(value, lognorm + total)


def log_derivative(sites, chi, kernel):
    r"""Complex :math:`\ln\psi`, and its derivatives (L, L, D, D, D, D) with respect to all site tensors."""
    L = len(sites)
    boundaries, first, others = absorb_rows(
        _absorb_pair(chi, kernel), both_ways(sites)[:-1]
    )
    lognorms = jnp.concatenate([first[None], others])

    def visit(y, top, bottom):
        lefts, rights, value, lognorm = row_environments(top, sites[y], bottom, kernel)
        return value, lognorm, row_holes(top, sites[y], bottom, lefts, rights, kernel)

    value, lognorm, derivative = map_rows(visit, boundaries, sites.dtype)
    middle = L // 2
    total = jnp.sum(lognorms[:middle, 0]) + jnp.sum(lognorms[: L - 1 - middle, 1])
    return complex_log(value[middle], lognorm[middle] + total), derivative


@log_amplitude.defjvp
def _log_amplitude_jvp(chi, kernel, primals, tangents):
    (sites,), (dsites,) = primals, tangents
    out, derivative = log_derivative(sites, chi, kernel)
    return out, jnp.sum(derivative * dsites).astype(out.dtype)


def mirror(boundary):
    return tuple(m.swapaxes(0, 1) for m in boundary[::-1])


def reflect(site_tensors):
    """Site tensors (L, L, d, up, left, right, down, ...) of the lattice reflected about its diagonal."""
    behind = range(7, site_tensors.ndim)
    return site_tensors.transpose(1, 0, 2, 4, 3, 6, 5, *behind)


def rotate(site_tensors):
    """Site tensors (L, L, d, up, left, right, down, ...) of the lattice rotated by 90 degrees."""
    behind = range(7, site_tensors.ndim)
    return jnp.rot90(site_tensors).transpose(0, 1, 2, 5, 3, 6, 4, *behind)
