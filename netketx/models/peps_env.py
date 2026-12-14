r"""Boundary-MPS environments of an open PEPS, reused across local changes.

A configuration that differs from :math:`\sigma` only in a strip of rows has the
amplitude

.. math::

    \psi = \langle \mathrm{top} | \, \mathrm{strip} \, | \mathrm{bottom} \rangle ,

where :math:`\mathrm{top}` absorbs the rows above the strip and
:math:`\mathrm{bottom}` the rows below. Both depend only on the unchanged rows, so
they are computed once per :math:`\sigma`: the only truncations are the
:math:`2(L-1)` row absorptions, and the strip itself is contracted without truncation.
Within the strip the columns left and right of the changed sites are reused as well.

``patch_amplitudes`` returns the amplitudes for every configuration of a small patch
at every position. A local operator then needs no list of connected configurations:
``local_energy`` contracts its matrices with those amplitudes.

Every tensor is zero-padded to a uniform shape, with index 0 of a padded leg standing
for the missing bond of an open boundary. One compiled program then serves all rows
and columns. A site tensor has legs (up, left, right, down); a boundary tensor has
legs (left, right, towards the bulk).

The amplitudes are those of the PEPS itself only when the boundary bond dimension
``chi`` is large enough that the truncation error is negligible. Amplitudes taken
through different rows then agree; their spread measures the truncation error.
These functions are not meant to be differentiated.
"""

import jax
import jax.numpy as jnp
import numpy as np


def select(site_tensors, qn):
    """Site tensors (L, L, D, D, D, D) of the configuration ``qn`` (L, L)."""
    L = qn.shape[0]
    rows, cols = jnp.arange(L)[:, None], jnp.arange(L)[None, :]
    return site_tensors[rows, cols, qn]


def trivial_boundary(L, chi, D, dtype):
    """The boundary MPS before any row is absorbed: the scalar 1 on every site."""
    boundary = jnp.zeros((L, chi, chi, D), dtype)
    return boundary.at[:, 0, 0, 0].set(1)


def absorb_row(boundary, row, chi):
    """Contract a row (L, D, D, D, D) into a boundary MPS and truncate it to ``chi``.

    The bonds are truncated from left to right. Each two-site block is projected on
    the ``chi`` dominant left singular vectors, found from the Gram matrix, so no
    singular value is inverted.
    """
    L, D = row.shape[0], row.shape[-1]
    fused = jnp.einsum("cabu,culrd->calbrd", boundary, row)
    fused = fused.reshape(L, chi * D, chi * D, D)

    def truncate(carry, site):
        block = jnp.einsum("lxd,xye->ldye", carry, site).reshape(chi * D, -1)
        _, vectors = jnp.linalg.eigh(block @ block.conj().T)
        kept = vectors[:, -chi:]
        left = kept.reshape(chi, D, chi).transpose(0, 2, 1)
        return (kept.conj().T @ block).reshape(chi, chi * D, D), left

    # Only index 0 of the outer bonds of an open boundary carries the state.
    first = jnp.zeros((chi, chi * D, D), fused.dtype).at[0].set(fused[0, 0])
    last, left_sites = jax.lax.scan(truncate, first, fused[1:])
    last = jnp.zeros((chi, chi, D), fused.dtype).at[:, 0].set(last[:, 0])
    return jnp.concatenate([left_sites, last[None]])


def environments(sites, chi):
    """Boundaries above and below every row of ``sites`` (L, L, D, D, D, D).

    ``top[r]`` holds the rows above ``r`` and ``bottom[r]`` the rows below it; each
    has shape (L, L, chi, chi, D).
    """
    L, D = sites.shape[0], sites.shape[-1]
    start = trivial_boundary(L, chi, D, sites.dtype)

    def absorb(boundary, row):
        boundary = absorb_row(boundary, row, chi)
        return boundary, boundary

    _, top = jax.lax.scan(absorb, start, sites[:-1])
    upside_down = jnp.swapaxes(sites, -4, -1)
    _, bottom = jax.lax.scan(absorb, start, upside_down[:0:-1])
    top = jnp.concatenate([start[None], top])
    bottom = jnp.concatenate([start[None], bottom])[::-1]
    return top, bottom


def _column(rows, physical=False, to_left=False):
    """Einsum expression that moves a strip environment across one column.

    An environment has legs (top bond, one bond per row, bottom bond). With
    ``physical`` the site tensors keep their physical leg, and the new legs follow
    the leading axes of the environment.
    """
    old = "a" + "ijkl"[:rows] + "b"
    new = "x" + "pqrs"[:rows] + "y"
    vertical = "cdefg"[: rows + 1]
    states = "PQRS"[:rows] if physical else ""
    sites = [
        states[row : row + 1]
        + vertical[row]
        + old[1 + row]
        + new[1 + row]
        + vertical[row + 1]
        for row in range(rows)
    ]
    column = ["ax" + vertical[0], *sites, "by" + vertical[-1]]
    if to_left:
        return ",".join([new, *column]) + "->" + old
    return ",".join(["..." + old, *column]) + "->..." + states + new


def _strip_amplitudes(top, sites, site_tensors, bottom, width):
    """Amplitudes with ``width`` adjacent columns of a strip of rows replaced.

    Args:
        top, bottom: boundaries (L, chi, chi, D) above and below the strip.
        sites: (rows, L, D, D, D, D), the strip in the current configuration.
        site_tensors: (rows, L, d, D, D, D, D), the strip for every local state.
        width: number of replaced columns.

    Returns:
        (L - width + 1, d, ..., d) with ``width * rows`` state axes, columns first.
    """
    rows, L = sites.shape[:2]
    chi, D = top.shape[-2], top.shape[-1]
    closed = jnp.zeros((chi,) + (D,) * rows + (chi,), top.dtype)
    closed = closed.at[(0,) * (rows + 2)].set(1)
    columns = (top, *sites, bottom)

    def to_right(left, column):
        return jnp.einsum(_column(rows), left, *column), left

    def to_left(right, column):
        return jnp.einsum(_column(rows, to_left=True), right, *column), right

    # lefts[c] holds the columns before c and rights[c] those after it.
    _, lefts = jax.lax.scan(to_right, closed, columns)
    _, rights = jax.lax.scan(to_left, closed, columns, reverse=True)

    def patch(left, right, *block):
        for top_site, *replaced, bottom_site in block:
            left = jnp.einsum(
                _column(rows, physical=True), left, top_site, *replaced, bottom_site
            )
        return jnp.tensordot(left, right, rows + 2)

    positions = L - width + 1
    block = tuple(
        (
            top[c : c + positions],
            *site_tensors[:, c : c + positions],
            bottom[c : c + positions],
        )
        for c in range(width)
    )
    return jax.vmap(patch)(lefts[:positions], rights[width - 1 :], *block)


def patch_amplitudes(site_tensors, qn, top, bottom, patch=(1, 1)):
    r"""Amplitudes of ``qn`` with one small patch set to each of its configurations.

    For a patch of ``h`` rows and ``w`` columns whose upper left site is ``(r, c)``,
    entry ``[r, c, s_1, ..., s_{hw}]`` is :math:`\psi` of the configuration that
    equals ``qn`` outside the patch and has the local states ``s`` inside it, in
    row-major order. The entry at the states of ``qn`` is :math:`\psi(\mathrm{qn})`
    as seen through rows ``r`` to ``r + h - 1``.

    All patch shapes share the environments, so compute those once.

    Args:
        site_tensors: (L, L, d, D, D, D, D), as from ``AbstractPEPSOpen.site_tensors``.
        qn: (L, L) local-state indices of one configuration.
        top, bottom: ``environments(select(site_tensors, qn), chi)``.
        patch: ``(h, w)``.

    Returns:
        An (L - h + 1, L - w + 1, d, ..., d) array with ``h * w`` state axes.
    """
    height, width = patch
    sites = select(site_tensors, qn)
    strips = site_tensors.shape[0] - height + 1
    # One strip at a time: holding the strips of all rows at once dominates the memory.
    amplitudes = jax.lax.map(
        lambda strip: _strip_amplitudes(*strip, width),
        (
            top[:strips],
            jnp.stack([sites[row : row + strips] for row in range(height)], axis=1),
            jnp.stack(
                [site_tensors[row : row + strips] for row in range(height)], axis=1
            ),
            bottom[height - 1 :],
        ),
    )
    # State axes come out column by column; reorder them row by row.
    order = [
        2 + column * height + row for row in range(height) for column in range(width)
    ]
    return amplitudes.transpose(0, 1, *order)


def patch_terms(operator, L):
    """Split a sum of local terms into dense matrices per patch position.

    A term on one site, or on two horizontally or vertically adjacent sites of the
    row-major L x L lattice, is added to the matrix of the patch it acts on.

    Args:
        operator: a NetKet operator with ``operators`` and ``acting_on``, or one
            that converts with ``to_local_operator``. Its constant is not included.
        L: linear size of the lattice.

    Returns:
        A dict from patch shape ``(h, w)`` to an array
        (L - h + 1, L - w + 1, d**(h*w), d**(h*w)) of matrix elements
        ``<current|O|replaced>``, the sites of a patch in row-major order.

    Raises:
        NotImplementedError: for a term on sites that are not adjacent.
    """
    if not hasattr(operator, "operators"):
        operator = operator.to_local_operator()
    d = operator.hilbert.local_size
    terms = {}
    for matrix, sites in zip(operator.operators, operator.acting_on):
        matrix = np.asarray(matrix.todense() if hasattr(matrix, "todense") else matrix)
        order = np.argsort(sites)
        cells = [divmod(int(sites[k]), L) for k in order]
        (row, column), (last_row, last_column) = cells[0], cells[-1]
        patch = (last_row - row + 1, last_column - column + 1)
        if len(sites) > 2 or (len(sites) == 2 and patch not in ((1, 2), (2, 1))):
            raise NotImplementedError(
                f"A term on sites {tuple(sites)} is not a nearest-neighbour patch."
            )
        # Put the sites of the term in row-major order.
        n = len(sites)
        axes = [*order, *(n + order)]
        matrix = matrix.reshape((d,) * (2 * n)).transpose(axes).reshape(d**n, d**n)
        shape = (L - patch[0] + 1, L - patch[1] + 1, d**n, d**n)
        terms.setdefault(patch, np.zeros(shape, operator.dtype))[row, column] += matrix
    return {patch: jnp.asarray(matrices) for patch, matrices in terms.items()}


def local_energy(site_tensors, qn, chi, terms):
    r"""Local estimator :math:`\sum_{\sigma'} \langle\sigma|O|\sigma'\rangle \psi(\sigma')/\psi(\sigma)`.

    Each term is contracted with the amplitudes of its patch, and both amplitudes
    of a ratio come from the same environments.

    Args:
        site_tensors: (L, L, d, D, D, D, D), as from ``AbstractPEPSOpen.site_tensors``.
        qn: (L, L) local-state indices of one configuration.
        chi: bond dimension of the boundary MPS.
        terms: matrices per patch position, as from ``patch_terms``.

    Returns:
        The local estimator of the configuration.
    """
    L, d = qn.shape[0], site_tensors.shape[2]
    top, bottom = environments(select(site_tensors, qn), chi)
    total = 0.0
    for (height, width), matrices in terms.items():
        rows, columns = L - height + 1, L - width + 1
        amplitudes = patch_amplitudes(site_tensors, qn, top, bottom, (height, width))
        amplitudes = amplitudes.reshape(rows, columns, -1)
        current = jnp.zeros((rows, columns), qn.dtype)
        for row in range(height):
            for column in range(width):
                current = current * d + qn[row : row + rows, column : column + columns]
        elements = jnp.take_along_axis(matrices, current[..., None, None], axis=-2)[
            ..., 0, :
        ]
        psi = jnp.take_along_axis(amplitudes, current[..., None], axis=-1)[..., 0]
        total = total + jnp.sum(jnp.sum(elements * amplitudes, axis=-1) / psi)
    return total
