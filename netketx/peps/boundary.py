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

Every tensor is zero-padded to a uniform shape, with index 0 of a padded leg standing for the missing
bond of an open boundary. A site tensor has legs (up, left, right, down); a boundary tensor has legs
(left, right, towards the bulk) and unit norm up to a logarithm that is kept apart.

Results through different rows differ by the truncation error, which their spread measures.

``chi`` is the bond dimension of a boundary, and ``kernel`` a module of ``kernels``.
"""

from functools import partial

import jax
import jax.numpy as jnp

from .kernels.einsum import contract, wide


def scan_columns(visit, start, columns, reverse=False):
    """``jax.lax.scan`` over the columns of a row, unrolled on a GPU.

    A loop copies its input of every step out of one array and its result into another. For the
    environments these copies take nearly as long as the contractions.
    """
    unroll = jax.default_backend() == "gpu"
    return jax.lax.scan(visit, start, columns, reverse=reverse, unroll=unroll)


def select(site_tensors, qn):
    """Site tensors (L, L, D, D, D, D) of the configuration ``qn`` (L, L)."""
    L = qn.shape[0]
    rows, cols = jnp.arange(L)[:, None], jnp.arange(L)[None, :]
    return site_tensors[rows, cols, qn]


def trivial_boundary(sites, chi):
    """The boundary MPS before any row is absorbed: the scalar 1 on every site."""
    L, D = sites.shape[0], sites.shape[-1]
    return jnp.zeros_like(sites, shape=(L, chi, chi, D)).at[:, 0, 0, 0].set(1)


def normalize(a):
    norm = jnp.linalg.norm(wide(a))
    return (a / norm).astype(a.dtype), jnp.log(norm)


def absorb_row(boundary, row, kernel):
    """Contract a row (L, D, D, D, D) into a boundary MPS and truncate it to the same bond dimension.

    ``absorb_variants`` from the other side leaves the product behind every site times an orthonormal
    basis close to the best one. A sweep back projects on the range of that: one step of subspace
    iteration, without the square of the singular values. Half precision skips it: rounding hides the
    gain.

    Returns:
        The new boundary, and the logarithm of the norm that was divided out. The part of the boundary
        left of every bond is orthonormal, as ``project_back`` needs for its test vectors.
    """
    states = jnp.zeros(len(row), int)
    if jnp.finfo(row.dtype).bits == 16:
        return absorb_variants(boundary, row[:, None], states, kernel)[:2]
    mirrored = row[::-1].swapaxes(-3, -2)
    *_, maps = absorb_variants(mirror(boundary), mirrored[:, None], states, kernel)
    start = jnp.zeros_like(maps[:1]).at[0, 0, 0, 0].set(1)
    behind = jnp.concatenate([start, maps[:-1]]).transpose(0, 2, 3, 1)[::-1]
    return project_row(boundary, row, behind, kernel)[:2]


def absorb_variants(boundary, tensors, states, kernel):
    """``absorb_row`` for a row that is also needed with one site in another state.

    The random vectors mix the states of the site next to each cut. The basis then holds the row with
    that site replaced, and not only the row itself.

    Args:
        tensors: (L, d, D, D, D, D).
        states: (L,) current states.

    Returns:
        The boundary, the logarithm of its norm, and the maps (L, new bond, old bond, row bond). A map
        takes the exact left part of the product up to its column to the basis of the boundary.
    """
    L, d, D = *tensors.shape[:2], tensors.shape[-1]
    chi = boundary.shape[1]
    real = jnp.finfo(tensors.dtype).dtype
    row = tensors[jnp.arange(L), states]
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

    # Only index 0 of the outer bonds of an open boundary carries the state.
    end = jnp.zeros_like(row, shape=(chi, D, chi)).at[0, 0].set(1)
    columns = boundary, tensors, states, vectors, mixtures
    _, behind = scan_columns(sketch, (end, end), columns, reverse=True)
    return project_row(boundary, row, behind, kernel)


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


def project_row(boundary, row, behind, kernel, complete=False):
    """Contract a row into a boundary MPS and project every site on the range of a sketch.

    Args:
        boundary: (L, chi, chi, D).
        row: (L, D, D, D, D).
        behind: (L, chi, D, chi), the product of both behind every site times the test vectors.
        complete: add random directions if the sketch has a rank below ``chi``.

    Returns:
        See ``absorb_variants``.
    """
    D, chi = behind.shape[2:]

    def project(carry, site):
        m, A, behind = site
        sample = kernel.close(carry, m, A, behind)
        Q = kernel.orthonormal(sample.reshape(chi * D, chi))
        Q = (fill_empty(Q, kernel) if complete else Q).reshape(chi, D, chi)
        new = kernel.project(carry, m, A, Q)
        carry, lognorm = normalize(new)
        return carry, (Q, lognorm, carry)

    start = jnp.zeros_like(row, shape=(chi, chi, D)).at[0, 0, 0].set(1)
    rest, (Q, lognorms, maps) = scan_columns(project, start, (boundary, row, behind))
    last = (
        jnp.zeros_like(Q[-1])
        .at[:, :, 0]
        .set(contract("apk,k->ap", Q[-1], rest[:, 0, 0]))
    )
    return Q.at[-1].set(last).swapaxes(-1, -2), jnp.sum(lognorms), maps


def project_back(boundary, row, front, kernel):
    """``project_row`` from the right; ``front`` (L, chi, D, chi) is in front of every site.

    The sampler sketches with the rows below, which it changes later: a row near the end gives fewer
    than ``chi`` directions, and the new states need others.
    """
    mirrored = row[::-1].swapaxes(-3, -2)
    new, lognorm, _ = project_row(
        mirror(boundary), mirrored, front[::-1], kernel, complete=True
    )
    return mirror(new), lognorm


def _absorb_pair(boundaries, rows, kernel):
    """``absorb_row`` for the top and the bottom boundary in one batch."""
    return jax.vmap(lambda *pair: absorb_row(*pair, kernel))(boundaries, rows)


def both_ways(sites, extra=0):
    """Rows from the top and rows from the bottom, the latter upside down: (L, 2, L, D, D, D, D).

    ``extra`` counts axes behind the four bonds.
    """
    upside_down = jnp.swapaxes(sites, -4 - extra, -1 - extra)[::-1]
    return jnp.stack([sites, upside_down], axis=1)


def row_environments(top, row, bottom, kernel):
    """Everything left and right of each column of a row, normalized, and the closed row.

    Returns:
        lefts, rights: (L, chi, D, chi), for the columns before and after each column.
        value, lognorm: the row is ``value * exp(lognorm)``.
    """
    chi, D = top.shape[-2:]
    closed = jnp.zeros_like(top, shape=(chi, D, chi)).at[0, 0, 0].set(1)
    columns = top, row[:, None], bottom

    def to_right(left, column):
        new, lognorm = normalize(kernel.move_right(left, *column)[0])
        return new, (left, lognorm)

    def to_left(right, column):
        return normalize(kernel.move_left(right, *column)[0])[0], right

    last, (lefts, lognorms) = scan_columns(to_right, closed, columns)
    _, rights = scan_columns(to_left, closed, columns, reverse=True)
    return lefts, rights, last[0, 0, 0], jnp.sum(lognorms)


def row_holes(top, row, bottom, lefts, rights, kernel):
    """The row without each of its sites, divided by the row."""
    hole = jax.vmap(kernel.hole)(lefts, top, rights, bottom)
    values = overlap(hole, row, "xuipd,xuipd->x")
    return wide(hole) / values[:, None, None, None, None]


def overlap(a, b, expression=None):
    """Overlaps of environments. They can be small, so the result is never in half precision."""
    dtype = jnp.result_type(a.dtype, b.dtype, jnp.float32)
    if expression is None:
        return jnp.vdot(a.conj(), b, precision="highest", preferred_element_type=dtype)
    return contract(expression, a, b, preferred_element_type=dtype)


def complex_log(value, lognorm):
    return jnp.log(value + 0j) + lognorm


@partial(jax.custom_jvp, nondiff_argnums=(1, 2))
def log_amplitude(sites, chi, kernel):
    r"""Complex :math:`\ln\psi` of the network ``sites`` (L, L, D, D, D, D).

    The derivative with respect to a site tensor is its environment divided by :math:`\psi`. It
    converges to the exact one with ``chi``, faster than the derivative of the truncated value, and
    holds no factorization in memory. ``grad``, ``jvp`` and ``vmap`` all apply.
    """
    middle = sites.shape[0] // 2
    rows = both_ways(sites)
    start = jnp.stack([trivial_boundary(sites, chi)] * 2)
    (top, bottom), lognorms = jax.lax.scan(
        lambda pair, new: _absorb_pair(pair, new, kernel),
        start,
        rows[: sites.shape[0] - 1 - middle],
    )
    # An even lattice has one more row above the middle than below it.
    for row in sites[sites.shape[0] - 1 - middle : middle]:
        top, lognorm = absorb_row(top, row, kernel)
        lognorms = jnp.append(lognorms, lognorm)
    *_, value, lognorm = row_environments(top, sites[middle], bottom, kernel)
    return complex_log(value, lognorm + jnp.sum(lognorms))


def log_derivative(sites, chi, kernel):
    r"""Complex :math:`\ln\psi`, and its derivatives (L, L, D, D, D, D) with respect to all site tensors."""

    def absorb(boundaries, rows):
        new, lognorm = _absorb_pair(boundaries, rows, kernel)
        return new, (boundaries, lognorm)

    start = jnp.stack([trivial_boundary(sites, chi)] * 2)
    last, (before, lognorms) = jax.lax.scan(absorb, start, both_ways(sites)[:-1])
    boundaries = jnp.concatenate([before, last[None]])
    logs = jnp.concatenate([jnp.zeros_like(lognorms[:1]), jnp.cumsum(lognorms, axis=0)])

    def visit(row):
        top, row, bottom = row
        lefts, rights, value, lognorm = row_environments(top, row, bottom, kernel)
        return value, lognorm, row_holes(top, row, bottom, lefts, rights, kernel)

    # One row at a time takes a third of the memory of all rows at once, in the same time.
    value, lognorm, derivative = jax.lax.map(
        visit, (boundaries[:, 0], sites, boundaries[::-1, 1])
    )
    middle = sites.shape[0] // 2
    logs = lognorm[middle] + logs[middle, 0] + logs[::-1][middle, 1]
    return complex_log(value[middle], logs), derivative


@log_amplitude.defjvp
def _log_amplitude_jvp(chi, kernel, primals, tangents):
    (sites,), (dsites,) = primals, tangents
    out, derivative = log_derivative(sites, chi, kernel)
    return out, jnp.sum(derivative * dsites).astype(out.dtype)


def mirror(boundary):
    return boundary[::-1].swapaxes(1, 2)


def reflect(site_tensors):
    """Site tensors (L, L, d, up, left, right, down, ...) of the lattice reflected about its diagonal."""
    behind = range(7, site_tensors.ndim)
    return site_tensors.transpose(1, 0, 2, 4, 3, 6, 5, *behind)


def rotate(site_tensors):
    """Site tensors (L, L, d, up, left, right, down, ...) of the lattice rotated by 90 degrees."""
    behind = range(7, site_tensors.ndim)
    return jnp.rot90(site_tensors).transpose(0, 1, 2, 5, 3, 6, 4, *behind)
