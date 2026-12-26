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


def trivial_boundary(sites, chi):
    """The boundary MPS before any row of ``sites`` is absorbed: 1 on every site."""
    # zeros_like keeps the varying axes of sites, which scans under shard_map require.
    shape = (sites.shape[1], chi, chi, sites.shape[-1])
    return jnp.zeros_like(sites, shape=shape).at[:, 0, 0, 0].set(1)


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


def boundaries(sites, chi):
    """Boundary MPS that hold the first k rows of ``sites``, for k = 0, ..., L - 1.

    ``sites`` is (L, L, D, D, D, D); the result is (L, L, chi, chi, D).
    """
    start = trivial_boundary(sites, chi)

    def absorb(boundary, row):
        boundary = absorb_row(boundary, row, chi)
        return boundary, boundary

    _, absorbed = jax.lax.scan(absorb, start, sites[:-1])
    return jnp.concatenate([start[None], absorbed])


def _upside_down(sites):
    """The lattice with its rows reversed and the vertical legs exchanged."""
    return jnp.swapaxes(sites, -4, -1)[::-1]


def environments(sites, chi):
    """Boundaries above and below every row of ``sites`` (L, L, D, D, D, D).

    ``top[r]`` holds the rows above ``r`` and ``bottom[r]`` the rows below it; each
    has shape (L, L, chi, chi, D).
    """
    return boundaries(sites, chi), boundaries(_upside_down(sites), chi)[::-1]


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


def _closed(top, rows):
    """The strip environment beyond the first or the last column: the scalar 1."""
    chi, D = top.shape[-2], top.shape[-1]
    closed = jnp.zeros_like(top, shape=(chi,) + (D,) * rows + (chi,))
    return closed.at[(0,) * (rows + 2)].set(1)


def _rights(columns):
    """Strip environments of the columns after each column of (top, *sites, bottom)."""
    rows = len(columns) - 2

    def to_left(right, column):
        return jnp.einsum(_column(rows, to_left=True), right, *column), right

    return jax.lax.scan(to_left, _closed(columns[0], rows), columns, reverse=True)[1]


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
    closed = _closed(top, rows)
    columns = (top, *sites, bottom)

    def to_right(left, column):
        return jnp.einsum(_column(rows), left, *column), left

    # lefts[c] holds the columns before c and rights[c] those after it.
    _, lefts = jax.lax.scan(to_right, closed, columns)
    rights = _rights(columns)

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

    A term is added to the matrix of the smallest patch that holds its sites, on
    the row-major L x L lattice: one site, two neighbours, or any sites of one
    2 x 2 plaquette. It acts as the identity on the other sites of the patch.

    Args:
        operator: a NetKet operator with ``operators`` and ``acting_on``, or one
            that converts with ``to_local_operator``.
        L: linear size of the lattice.

    Returns:
        A dict from patch shape ``(h, w)`` to an array
        (L - h + 1, L - w + 1, d**(h*w), d**(h*w)) of matrix elements
        ``<current|O|replaced>``, the sites of a patch in row-major order. A
        constant of the operator is added to the first matrix.

    Raises:
        NotImplementedError: for a term on sites that no 2 x 2 plaquette holds.
    """
    if not hasattr(operator, "acting_on"):
        operator = operator.to_local_operator()
    d = operator.hilbert.local_size
    terms = {}
    for matrix, sites in zip(operator.operators, operator.acting_on):
        matrix = np.asarray(matrix.todense() if hasattr(matrix, "todense") else matrix)
        cells = np.array([divmod(int(site), L) for site in sites])
        row, column = cells.min(axis=0)
        height, width = cells.max(axis=0) - (row, column) + 1
        if max(height, width) > 2:
            raise NotImplementedError(
                f"No 2 x 2 plaquette holds the sites {tuple(map(int, sites))}."
            )
        # The sites of the term come first; put all sites of the patch in order.
        size = height * width
        slots = [int((r - row) * width + (c - column)) for r, c in cells]
        order = np.argsort(slots + [k for k in range(size) if k not in slots])
        matrix = np.kron(matrix, np.eye(d ** (size - len(slots))))
        matrix = matrix.reshape((d,) * (2 * size)).transpose(*order, *(size + order))
        shape = (L - height + 1, L - width + 1, d**size, d**size)
        patch = terms.setdefault(
            (int(height), int(width)), np.zeros(shape, operator.dtype)
        )
        patch[row, column] += matrix.reshape(d**size, d**size)
    if constant := getattr(operator, "constant", 0):
        # An operator without terms gets the matrices of single sites.
        shape = next(iter(terms), (1, 1))
        patch = terms.setdefault(shape, np.zeros((L, L, d, d), operator.dtype))
        patch[0, 0] = patch[0, 0] + constant * np.eye(patch.shape[-1])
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


def _strip_sweep(key, top, site_tensors, states, bottom, width, conserve):
    r"""Resample ``width`` adjacent columns of a strip of rows, from left to right.

    At each position the patch is drawn from :math:`|\psi|^2` over its
    configurations, the rest of the lattice fixed; with ``conserve`` only over those
    that keep the sum of its local states. Consecutive patches overlap.

    Args:
        key: a PRNG key.
        top, bottom: boundaries (L, chi, chi, D) above and below the strip.
        site_tensors: (rows, L, d, D, D, D, D), the strip for every local state.
        states: (rows, L) local-state indices of the strip.
        width: number of columns of a patch.
        conserve: keep the sum of the local states of every patch.

    Returns:
        The local-state indices (rows, L) after the pass.
    """
    rows, L = states.shape
    d = site_tensors.shape[2]
    sites = site_tensors[jnp.arange(rows)[:, None], jnp.arange(L)[None, :], states]
    rights = _rights((top, *sites, bottom))
    # Local states of every configuration of a patch, columns first.
    digits = np.indices((d,) * (rows * width)).reshape(rows * width, -1)
    totals = digits.sum(axis=0)

    def resample(carry, position):
        left, states = carry
        key, column, right, block = position
        amplitudes = left
        for k, (top_site, *replaced, bottom_site) in enumerate(block):
            amplitudes = jnp.einsum(
                _column(rows, physical=True),
                amplitudes,
                top_site,
                *replaced,
                bottom_site,
            )
            if k == 0:
                first = amplitudes
        amplitudes = jnp.tensordot(amplitudes, right, rows + 2).reshape(-1)
        columns = column + jnp.arange(width)
        current = states[:, columns]
        logits = 2 * jnp.log(jnp.abs(amplitudes))
        if conserve:
            logits = jnp.where(totals == jnp.sum(current), logits, -jnp.inf)
        choice = jax.random.categorical(key, logits)
        new = jnp.asarray(digits, states.dtype)[:, choice].reshape(width, rows).T
        # A patch without any weight keeps its configuration.
        new = jnp.where(jnp.isfinite(logits[choice]), new, current)
        # The first column of the patch joins the left environment in its new state.
        return (first[tuple(new[:, 0])], states.at[:, columns].set(new)), None

    positions = L - width + 1
    block = tuple(
        (
            top[c : c + positions],
            *site_tensors[:, c : c + positions],
            bottom[c : c + positions],
        )
        for c in range(width)
    )
    keys = jax.random.split(key, positions)
    (_, states), _ = jax.lax.scan(
        resample,
        (_closed(top, rows), states),
        (keys, jnp.arange(positions), rights[width - 1 :], block),
    )
    return states


def sweep(key, site_tensors, qn, chi, patches, conserve=False):
    r"""Resample every patch of a configuration in turn, reusing the environments.

    The rows are visited from top to bottom. At a row, the strip of ``h`` rows that
    starts there is passed once for every shape ``(h, w)`` in ``patches``, and each
    of its patches is drawn from :math:`|\psi|^2` given the rest of the lattice. A
    pass therefore leaves :math:`|\psi|^2` invariant; ``patches`` and ``conserve``
    decide which configurations it can reach.

    The boundaries below a strip belong to rows not visited yet, so they are those
    of ``qn``; the boundary above absorbs each row once it is final. One sweep
    costs 2(L - 1) truncated row absorptions.

    Args:
        key: a PRNG key.
        site_tensors: (L, L, d, D, D, D, D), as from ``AbstractPEPSOpen.site_tensors``.
        qn: (L, L) local-state indices of one configuration.
        chi: bond dimension of the boundary MPS.
        patches: shapes ``(h, w)`` with ``h`` at most 2.
        conserve: keep the sum of the local states of every patch.

    Returns:
        The (L, L) local-state indices after the sweep.
    """
    L = qn.shape[0]
    below = boundaries(_upside_down(select(site_tensors, qn)), chi)[::-1]

    def strips(key, qn, top, row, patches):
        keys = jax.random.split(key, len(patches))
        for strip_key, (height, width) in zip(keys, patches):
            rows = row + jnp.arange(height)
            new = _strip_sweep(
                strip_key,
                top,
                site_tensors[rows],
                qn[rows],
                below[row + height - 1],
                width,
                conserve,
            )
            qn = qn.at[rows].set(new)
        return qn

    def advance(carry, step):
        qn, top = carry
        key, row = step
        qn = strips(key, qn, top, row, patches)
        final = site_tensors[row, jnp.arange(L), qn[row]]
        return (qn, absorb_row(top, final, chi)), None

    keys = jax.random.split(key, L)
    # Nothing lies above the first row, as nothing lies below the last.
    (qn, top), _ = jax.lax.scan(
        advance, (qn, below[-1]), (keys[:-1], jnp.arange(L - 1))
    )
    single = [patch for patch in patches if patch[0] == 1]
    return strips(keys[-1], qn, top, L - 1, single)
