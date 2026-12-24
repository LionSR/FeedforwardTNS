"""Local estimators of an open PEPS from its boundary environments.

Both amplitudes of a ratio come from the same environments, so norms cancel and no logarithm is taken.
There is no list of connected configurations.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .boundary import (
    absorb_variants,
    mirror,
    normalize,
    overlap,
    row_holes,
    select,
    trivial_boundary,
)

# Nearest neighbours, and the two diagonals of a square: down to the right and down to the left.
PAIRS = ((1, 2), (2, 1), (2, 2), (2, -2))


def patch_terms(operator, L):
    """Split a sum of local terms into dense matrices per patch position.

    A term on one site, or on two nearest or diagonal neighbours of the row-major
    L x L lattice, is added to the matrix of the patch it acts on. The patches
    ``(2, 2)`` and ``(2, -2)`` hold only the two sites of a diagonal.

    Args:
        operator: a NetKet operator with ``operators`` and ``acting_on``, or one
            that converts with ``to_local_operator``. Its constant is not included.
        L: linear size of the lattice.

    Returns:
        A dict from patch shape ``(h, w)`` to an array
        (L - h + 1, L - |w| + 1, d**n, d**n) of matrix elements
        ``<current|O|replaced>`` for the n sites of a patch in row-major order.

    Raises:
        NotImplementedError: for a term on sites further apart.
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
        down, across = last_row - row, last_column - column
        patch = (down + 1, across + 1)
        if across < 0:
            patch, column = (down + 1, across - 1), last_column
        if len(sites) > 2 or (len(sites) == 2 and patch not in PAIRS):
            raise NotImplementedError(
                f"A term on sites {tuple(sites)} is not on a nearest or a diagonal pair."
            )
        # Put the sites of the term in row-major order.
        n = len(sites)
        axes = [*order, *(n + order)]
        matrix = matrix.reshape((d,) * (2 * n)).transpose(axes).reshape(d**n, d**n)
        shape = (L - patch[0] + 1, L - abs(patch[1]) + 1, d**n, d**n)
        terms.setdefault(patch, np.zeros(shape, operator.dtype))[row, column] += matrix
    return {patch: jnp.asarray(matrices) for patch, matrices in terms.items()}


def _matrix_elements(matrices, amplitudes, current):
    """Sum of ``<current|O|replaced> psi(replaced) / psi(current)`` over the positions of a patch."""
    old = jnp.take_along_axis(amplitudes, current[..., None], axis=-1)
    elements = jnp.take_along_axis(matrices, current[..., None, None], axis=-2)
    return jnp.sum(elements[..., 0, :] * amplitudes / old)


def _open_row(top, tensors, states, bottom, kernel, to_left=False):
    """Pass over one row between two boundaries.

    Returns:
        The normalized environments before every column, and (L, d, chi, D, chi) after it with its site
        in every state.
    """

    move = kernel.move_left if to_left else kernel.move_right

    def visit(environment, column):
        top, variants, state, bottom = column
        opened = move(environment, top, variants, bottom)
        moved, lognorm = normalize(opened[state])
        scale = jnp.exp(-lognorm).astype(opened.dtype)
        return moved, (environment, opened * scale)

    shape = top.shape[1], top.shape[-1], bottom.shape[1]
    closed = jnp.zeros_like(top, shape=shape).at[0, 0, 0].set(1)
    columns = top, tensors, states, bottom
    return jax.lax.scan(visit, closed, columns, reverse=to_left)[1]


def _row_energy(top, tensors, states, bottom, terms, kernel):
    """Terms on single sites and horizontal pairs of one row.

    Returns:
        The energy, the normalized environments left and right of every column, and both with the last
        site in every state.
    """
    lefts, opened = _open_row(top, tensors, states, bottom, kernel)
    rights, partners = _open_row(top, tensors, states, bottom, kernel, to_left=True)
    total = 0.0
    if (1, 1) in terms:
        amplitudes = overlap(opened, rights, "xs...,x...->xs")
        total = _matrix_elements(terms[1, 1], amplitudes, states)
    if (1, 2) in terms:
        left, right = opened[:-1], partners[1:]
        left, right = (a.reshape(*a.shape[:2], -1, a.shape[-1]) for a in (left, right))
        total = total + _pair_energy(terms[1, 2], left, right, states[:-1], states[1:])
    return total, lefts, rights, opened, partners


def _pair_energy(matrices, lefts, rights, left_states, right_states):
    """Terms on pairs of neighbouring columns."""
    amplitudes = overlap(lefts, rights, "...sab,...tab->...st")
    d = amplitudes.shape[-1]
    amplitudes = amplitudes.reshape(*amplitudes.shape[:-2], d * d)
    return _matrix_elements(matrices, amplitudes, left_states * d + right_states)


def _energy(network, qn, terms, derivative=False):
    """The terms within a row, and those on a site and its lower right neighbour.

    With ``derivative`` also the derivatives (L, L, D, D, D, D) of ``ln(psi)``, otherwise ``None``.

    A diagonal pair is cut between its columns. The upper boundary is compressed from the right and the
    lower one from the left, so the maps of both take the exact halves of two rows to the compressed
    ones: the left half with the upper site replaced needs the lower row only in compressed form, and
    the right half with the lower site replaced the upper row. Both follow from the environments of one
    row, and no tensor of two rows appears.
    """
    site_tensors, kernel = network.tensors, network.kernel
    diagonal = terms.get((2, 2))
    single = {patch: m for patch, m in terms.items() if patch[0] == 1}
    sites = select(site_tensors, qn)

    # The mixtures are only useful for the diagonals.
    variants = site_tensors if diagonal is not None else sites[:, :, None]
    current = qn if diagonal is not None else jnp.zeros_like(qn)

    def absorb(boundaries, rows):
        new, _, maps = jax.vmap(lambda *row: absorb_variants(*row, kernel))(
            boundaries, *rows
        )
        return new, (boundaries, maps)

    start = jnp.stack([trivial_boundary(sites, network.chi)] * 2)
    mirrored = variants[:, ::-1].swapaxes(-3, -2)
    upside_down = variants.swapaxes(-4, -1)[::-1]
    rows = (
        jnp.stack([mirrored, upside_down], 1),
        jnp.stack([current[:, ::-1], current[::-1]], 1),
    )
    # XLA fails to compile the fusion of a reversed array with the slices of a scan.
    rows = jax.lax.optimization_barrier(rows)
    # Nothing lies behind the last row.
    rows = jax.tree.map(lambda a: a[:-1], rows)
    last, (boundaries, maps) = jax.lax.scan(absorb, start, rows)
    boundaries = jnp.concatenate([boundaries, last[None]])
    tops, bottoms = jax.vmap(mirror)(boundaries[:, 0]), boundaries[::-1, 1]
    top_maps, bottom_maps = maps[:, 0, ::-1], maps[::-1, 1]
    tops, bottoms = jax.lax.optimization_barrier((tops, bottoms))

    def visit(row):
        top, tensors, states, bottom, sites, matrices = row
        energy, lefts, rights, opened, partners = _row_energy(
            top, tensors, states, bottom, matrices, kernel
        )
        holes = None
        if derivative:
            holes = row_holes(top, sites, bottom, lefts, rights, kernel)
        return energy, (opened, partners) if diagonal is not None else None, holes

    energies, halves, holes = jax.lax.map(
        visit, (tops, site_tensors, qn, bottoms, sites, single)
    )
    total = jnp.sum(energies)
    if diagonal is not None:
        # Rows y and y + 1 meet between the columns x and x + 1.
        opened, partners = halves
        left = jnp.einsum("yxsapk,yxjap->yxsjk", opened[:-1, :-1], top_maps[:, 1:])
        right = jnp.einsum("yxtjqb,yxkbq->yxtjk", partners[1:, 1:], bottom_maps[:, :-1])
        total = total + _pair_energy(diagonal, left, right, qn[:-1, :-1], qn[1:, 1:])
    return total, holes


def _orientations(terms):
    """Split terms into those of the lattice and those of the lattice rotated by 90 degrees.

    The rotation turns vertical pairs into horizontal ones and one diagonal into the other. This saves
    more than the second pair of boundaries costs.
    """
    turned = {(2, 1): (1, 2), (2, -2): (2, 2)}
    upright = {patch: m for patch, m in terms.items() if patch not in turned}
    rotated = {turned[k]: jnp.rot90(terms[k]) for k in turned if k in terms}
    return upright, rotated


def local_energy(network, qn, terms):
    r"""Local estimator :math:`\sum_{\sigma'} \langle\sigma|O|\sigma'\rangle \psi(\sigma')/\psi(\sigma)`.

    Args:
        network: a ``Ket``.
        qn: (L, L) local-state indices of one configuration.
        terms: matrices per patch position, as from ``patch_terms``.

    Returns:
        The local estimator of the configuration.
    """
    upright, rotated = _orientations(terms)
    total = 0.0
    if upright:
        total = _energy(network, qn, upright)[0]
    if rotated:
        total = total + _energy(network.rotated(), jnp.rot90(qn), rotated)[0]
    return total


def local_energy_and_derivative(network, qn, terms):
    """``local_energy`` and the logarithmic derivatives (L, L, D, D, D, D) of the amplitude.

    The derivatives reuse the environments of the horizontal terms.
    """
    upright, rotated = _orientations(terms)
    total, derivative = _energy(network, qn, upright, derivative=True)
    if rotated:
        total = total + _energy(network.rotated(), jnp.rot90(qn), rotated)[0]
    return total, derivative
