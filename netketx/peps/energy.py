r"""Local estimators of an open PEPS or PEPDO from its boundary environments.

Both amplitudes of a ratio come from the same environments, so norms cancel and no logarithm is taken.
There is no list of connected configurations.

For a density matrix the ratios are those of :math:`\rho(t, s) / \rho(s, s)`. Their derivative goes backward
through the whole pass, with the projections that truncate the boundaries. They must not be held fixed: a
fixed projection keeps the boundary, but not the directions in which it changes. On 8x8 sites with ``D = 4``,
``chi = 16`` and single precision, the mean derivative of a thermal state had a systematic error of about 2 %.
The energy and the entropy nearly cancel in the force of the Renyi-2 free energy, whose error was 12 % of its
length in the metric of the reconfiguration.
"""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from netketx._terms import local_terms

from .boundary import (
    absorb_rows,
    absorb_variants,
    closed,
    cut_row,
    map_rows,
    mirror,
    normalize,
    overlap,
    rotate,
    row_holes,
    scan_columns,
    select,
    trivial_boundary,
)
from .kernels.einsum import contract, wide


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PatchTerms:
    """The local terms of an operator, as from ``patch_terms``.

    Args:
        matrices: a dict from patch shape ``(h, w)`` to an array
            (L - h + 1, L - |w| + 1, d**n, d**n) of matrix elements ``<current|O|replaced>`` for the n sites of
            a patch in row-major order. The keys ``(h, w, y, x)`` have the terms that depend on the site at the
            offset ``(y, x)`` from the upper left cell of the patch, whose state is an axis before the matrices.
        coupled: (d, r), for every state of a site itself and then the states that a term can replace it with,
            or None if these are all ``d``. For an operator on the spins of a purification, whose site also
            has an ancilla, ``r`` is 2 for spins 1/2.
        constant: added to every local estimator.
    """

    matrices: dict
    coupled: jax.Array | None
    constant: jax.Array


def _coupled_states(matrices, d):
    """``PatchTerms.coupled`` of the ``matrices``, NumPy arrays."""
    coupled = np.eye(d, dtype=bool)
    for key, elements in matrices.items():
        n = 1 if key == (1, 1) else 2
        nonzero = np.any(elements, axis=tuple(range(elements.ndim - 2)))
        nonzero = nonzero.reshape((d,) * (2 * n))
        for site in range(n):
            others = tuple(a for a in range(2 * n) if a % n != site)
            coupled |= nonzero.any(axis=others)
    r = coupled.sum(axis=1).max()
    if r == d:
        return None
    # The state itself comes first. Shorter lists are filled up with states that are not coupled.
    order = np.argsort(-(coupled + np.eye(d)), axis=1, kind="stable")
    return jnp.asarray(order[:, :r])


def _find_patch(cells):
    """Shape of the patch of one or two cells in row-major order, and its upper left cell."""
    (row, column), (last_row, last_column) = cells[0], cells[-1]
    down, across = last_row - row, last_column - column
    if across < 0:
        return (down + 1, across - 1), (row, last_column)
    return (down + 1, across + 1), (row, column)


def _split_triple(matrix, d):
    """Write a term on three sites as terms on pairs that depend on the state of the third site.

    Returns:
        For every pair ``(i, j)`` and third site ``k`` the matrices (d, d**2, d**2), first the state
        of ``k``.
    """
    matrix = matrix.reshape((d,) * 6).copy()
    parts = []
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        part = matrix.transpose(k, 3 + k, i, j, 3 + i, 3 + j)  # a view
        same = np.arange(d)
        parts.append(((i, j, k), part[same, same].reshape(d, d * d, d * d)))
        # An element that changes less than two sites is in several pairs. The first one takes it.
        part[same, same] = 0
    if np.any(matrix):
        raise NotImplementedError("A term changes three sites at once.")
    return parts


def patch_terms(operator, L):
    r"""Split a sum of local terms into dense matrices per patch position.

    A term on one site, or on two nearest or diagonal neighbours of the row-major
    L x L lattice, is added to the matrix of the patch it acts on. The patches
    ``(2, 2)`` and ``(2, -2)`` hold only the two sites of a diagonal.

    A term on three sites of a plaquette must change at most two of them at once. It becomes terms on
    pairs whose matrices depend on the state of the third site, so it needs no other amplitudes. For
    spin 1/2 the chirality :math:`S_i \cdot (S_j \times S_k)` is such a term.

    Args:
        operator: a NetKet operator that is a sum of local terms, see ``local_terms``.
        L: linear size of the lattice.

    Returns:
        ``PatchTerms``.

    Raises:
        NotImplementedError: for another operator, a term on sites further apart, or one that changes
            more than two.
    """
    if (known := local_terms(operator)) is None:
        raise NotImplementedError(f"{type(operator)} has no known local terms.")
    local, constant = known
    d = operator.hilbert.local_size
    terms = {}

    def add(matrix, cells, third=None):
        patch, (row, column) = _find_patch(cells)
        key = patch
        if third is not None:
            key = (*patch, third[0] - row, third[1] - column)
        shape = (L - patch[0] + 1, L - abs(patch[1]) + 1, *matrix.shape)
        terms.setdefault(key, np.zeros(shape, operator.dtype))[row, column] += matrix

    for sites, matrix in local:
        order = np.argsort(sites)
        cells = [divmod(int(sites[k]), L) for k in order]
        n = len(sites)
        extent = [max(c) - min(c) for c in zip(*cells)]
        if n > 3 or max(extent) > 1:
            raise NotImplementedError(
                f"A term on sites {sites} is not on a nearest or a diagonal pair, or on "
                "three sites of a plaquette."
            )
        # Put the sites of the term in row-major order.
        axes = [*order, *(n + order)]
        matrix = matrix.reshape((d,) * (2 * n)).transpose(axes).reshape(d**n, d**n)
        if n < 3:
            add(matrix, cells)
            continue
        for (i, j, k), part in _split_triple(matrix, d):
            add(part, (cells[i], cells[j]), cells[k])
    return PatchTerms(
        jax.tree.map(jnp.asarray, terms),
        _coupled_states(terms, d),
        jnp.asarray(constant),
    )


def _select_rows(terms, qn):
    """The elements ``<current|O|replaced>`` of one configuration, (rows, columns, r**n) per patch.

    ``r`` is the number of coupled states, or all ``d``.
    """
    selected = {}
    for key, matrices in terms.matrices.items():
        (h, w), third = key[:2], key[2:]
        y, x = np.indices(matrices.shape[:2])
        # The last axis has the d**n states of the patch.
        first, last = (0, 0), (h - 1, w - 1)
        if w < 0:
            first, last = (0, 1), (1, 0)
        current = qn[y + first[0], x + first[1]]
        replaced = None if terms.coupled is None else terms.coupled[current]
        if (h, w) != (1, 1):
            d = round(matrices.shape[-1] ** 0.5)
            partner = qn[y + last[0], x + last[1]]
            current = current * d + partner
            if replaced is not None:
                pairs = replaced[..., None] * d + terms.coupled[partner][..., None, :]
                replaced = pairs.reshape(*partner.shape, -1)
        if third:
            # A position without this third site has only zeros.
            inside = (np.clip(a + b, 0, len(qn) - 1) for a, b in zip((y, x), third))
            matrices = matrices[y, x, qn[tuple(inside)]]
        elements = matrices[y, x, current]
        if replaced is not None:
            elements = jnp.take_along_axis(elements, replaced, axis=-1)
        selected[h, w] = selected.get((h, w), 0) + elements
    return selected


def _matrix_elements(elements, amplitudes, current):
    """Sum of ``<current|O|replaced> psi(replaced) / psi(current)`` over the positions of a patch."""
    old = jnp.take_along_axis(amplitudes, current[..., None], axis=-1)
    return jnp.sum(elements * amplitudes / old)


def _open_row(top, tensors, states, bottom, kernel, to_left=False):
    """Pass over one row between two boundaries.

    Args:
        tensors: for every column the site in all states, see ``boundary.cut_row``.

    Returns:
        For every column the environment before it, of unit norm, and those after it with its site in
        every state, along the first axis. The one with the current state has unit norm, and the
        others share its factor.
    """
    move = kernel.move_left if to_left else kernel.move_right

    def visit(environment, column):
        top, variants, state, bottom = column
        opened = move(environment, top, variants, bottom)
        _, lognorm = normalize(opened[state])
        opened = (wide(opened) * jnp.exp(-lognorm)).astype(opened.dtype)
        return opened[state], (environment, opened)

    columns = list(zip(top, tensors, states, bottom, strict=True))
    _, out = scan_columns(
        visit, closed(top[0].dtype, top[0].ndim - 2), columns, reverse=to_left
    )
    return zip(*out, strict=True)


def _row_energy(top, tensors, states, bottom, terms, kernel):
    """Terms on single sites and horizontal pairs of one row.

    Returns:
        The energy, and for every column the normalized environments left and right of it, and both with the
        last site in every state.
    """
    tensors = cut_row(tensors, top[0].shape[-1], bottom[0].shape[-1])
    lefts, opened = _open_row(top, tensors, states, bottom, kernel)
    rights, partners = _open_row(top, tensors, states, bottom, kernel, to_left=True)
    total = jnp.zeros((), top[0].dtype)
    if (1, 1) in terms:
        amplitudes = [
            overlap(a, b, "s...,...->s") for a, b in zip(opened, rights, strict=True)
        ]
        total = _matrix_elements(terms[1, 1], jnp.stack(amplitudes), states)
    if (1, 2) in terms:
        amplitudes = jnp.stack(list(map(_pair_amplitudes, opened[:-1], partners[1:])))
        total = total + _pair_energy(terms[1, 2], amplitudes, states[:-1], states[1:])
    return total, lefts, rights, opened, partners


def _pair_amplitudes(lefts, rights):
    """Closes the left parts (s, ...) of a network with the right parts (t, ...)."""
    lefts, rights = (a.reshape(*a.shape[:2], -1) for a in (lefts, rights))
    return overlap(lefts, rights, "sab,tab->st")


def _pair_energy(elements, amplitudes, left_states, right_states):
    """Terms on pairs of neighbouring columns, whose amplitudes have axes for the states of both sites."""
    d = amplitudes.shape[-1]
    amplitudes = amplitudes.reshape(*amplitudes.shape[:-2], d * d)
    return _matrix_elements(elements, amplitudes, left_states * d + right_states)


def _compress(opened, to_basis, expression):
    """The half (s, bond, row bonds, bond) of two rows in the basis of a boundary.

    ``to_basis`` (new bond, old bond, row bonds) is a map from ``absorb_variants``. The row has a bond for
    every layer, which are taken together.
    """
    new, old, *bonds = to_basis.shape
    opened = opened.reshape(*opened.shape[:2], -1, *opened.shape[2 + len(bonds) :])
    return contract(expression, opened, to_basis.reshape(new, old, -1))


def _energy(network, site_tensors, qn, terms, derivative=False):
    """The terms within a row, and those on a site and its lower right neighbour.

    With ``derivative`` also the derivatives (L, L, D, D, D, D) of ``ln(psi)``, otherwise ``None``.

    ``site_tensors`` (L, L, r, ..., D, D, D, D) has every site in the states that can replace its own, whose
    position is in ``qn``. A density matrix has such an array for every layer, and that of the column layer
    has only the current state.

    A diagonal pair is cut between its columns. The upper boundary is compressed from the right and the
    lower one from the left, so the maps of both take the exact halves of two rows to the compressed
    ones: the left half with the upper site replaced needs the lower row only in compressed form, and
    the right half with the lower site replaced the upper row. Both follow from the environments of one
    row, and no tensor of two rows appears.
    """
    chi, kernel = network.chi, network.kernel
    diagonal = terms.get((2, 2))
    single = {patch: m for patch, m in terms.items() if patch[0] == 1}
    sites = jax.tree.map(lambda a: select(a, qn), site_tensors)
    L = len(qn)

    # The mixtures are only useful for the diagonals.
    variants = site_tensors
    if diagonal is None:
        variants = jax.tree.map(lambda a: a[:, :, None], sites)
    current = qn if diagonal is not None else jnp.zeros_like(qn)

    # A backward pass repeats every row instead of storing its intermediate tensors.
    @jax.checkpoint
    @jax.vmap
    def absorb(boundary, row):
        new, _, maps = absorb_variants(boundary, *row, chi, kernel)
        return new, maps

    def both(a):
        mirrored = a[:, ::-1].swapaxes(-3, -2)
        upside_down = a.swapaxes(-4, -1)[::-1]
        return jnp.stack([mirrored, upside_down], 1)

    rows = (
        jax.tree.map(both, variants),
        jnp.stack([current[:, ::-1], current[::-1]], 1),
    )
    # XLA fails to compile the fusion of a reversed array with the slices of a scan.
    rows = jax.lax.optimization_barrier(rows)
    # Nothing lies behind the last row.
    rows = jax.tree.map(lambda a: a[:-1], rows)
    boundaries, first_maps, maps = absorb_rows(absorb, rows)

    def maps_of(k, way):
        """The maps of the ``k``-th row from the top or from the bottom."""
        if isinstance(k, int) and k == 0:
            return [m[way] for m in first_maps]
        return [m[k - 1, way] for m in maps]

    def halves_of(y, opened, partners):
        """The left halves of rows y and y + 1, and the right halves of rows y - 1 and y."""
        # The last row has no left halves and the first row no right ones. Zeros stand in for them, because
        # all rows must return the same shapes.
        empty = jnp.zeros_like(opened[0], shape=(L - 1, len(opened[0]), chi, chi))
        left = right = empty
        if not (isinstance(y, int) and y == L - 1):
            # The upper boundary is mirrored.
            below = maps_of(y, 0)[::-1]
            to_basis = partial(_compress, expression="sapk,jap->sjk")
            left = map(to_basis, opened[:-1], below)
        if not (isinstance(y, int) and y == 0):
            above = maps_of(L - 1 - y, 1)
            to_basis = partial(_compress, expression="tjqb,kbq->tjk")
            right = map(to_basis, partners[1:], above)
        return jnp.stack(list(left)), jnp.stack(list(right))

    def visit(y, top, bottom):
        # Bound before the checkpoint, the ``y`` of the first and the last row stay Python integers.
        return jax.checkpoint(partial(row, y))(top, bottom)

    def row(y, top, bottom):
        # The boundaries above are in the order from the last column.
        top = mirror(top)
        layers = jax.tree.map(lambda a: a[y], (site_tensors, sites))
        elements = jax.tree.map(lambda m: m[y], single)
        energy, lefts, rights, opened, partners = _row_energy(
            top, layers[0], qn[y], bottom, elements, kernel
        )
        halves = holes = None
        if diagonal is not None:
            halves = halves_of(y, opened, partners)
        if derivative:
            holes = row_holes(top, layers[1], bottom, lefts, rights, kernel)
        return energy, halves, holes

    energies, halves, holes = map_rows(
        visit, boundaries, trivial_boundary(L, network.tensors.dtype, network.layers)
    )
    total = jnp.sum(energies)
    if diagonal is not None:
        # Rows y and y + 1 meet between the columns x and x + 1.
        left, right = halves[0][:-1], halves[1][1:]
        amplitudes = overlap(left, right, "yxsjk,yxtjk->yxst")
        total = total + _pair_energy(diagonal, amplitudes, qn[:-1, :-1], qn[1:, 1:])
    return total, holes


def _orientations(terms):
    """Split the selected terms into those of the lattice and those of the lattice rotated by 90 degrees.

    The rotation turns vertical pairs into horizontal ones and one diagonal into the other. This saves
    more than the second pair of boundaries costs.
    """
    turned = {(2, 1): (1, 2), (2, -2): (2, 2)}
    upright = {patch: m for patch, m in terms.items() if patch not in turned}
    rotated = {turned[k]: jnp.rot90(terms[k]) for k in turned if k in terms}
    return upright, rotated


def _prepare(network, qn, terms):
    """The sites in the coupled states, the positions of ``qn`` in them, and the ``_orientations``."""
    # The samples can be stored in eight bits, too few for the joint labels of a pair.
    qn = qn.astype(jnp.int32)
    orientations = _orientations(_select_rows(terms, qn))
    if terms.coupled is None:
        return network.tensors, qn, *orientations
    return network.replaced(terms.coupled[qn]), jnp.zeros_like(qn), *orientations


def _rotated_energy(network, sites, qn, terms):
    """``_energy`` on the lattice rotated by 90 degrees."""
    return _energy(network, jax.tree.map(rotate, sites), jnp.rot90(qn), terms)[0]


def local_energy(network, qn, terms):
    r"""Local estimator :math:`\sum_{\sigma'} \langle\sigma|O|\sigma'\rangle \psi(\sigma')/\psi(\sigma)`.

    For a density matrix the ratio is :math:`\rho(\sigma', \sigma)/\rho(\sigma, \sigma)`.

    Args:
        network: a ``Ket``, or a ``Density`` through its method of the same name.
        qn: (L, L) local-state indices of one configuration.
        terms: from ``patch_terms``, for a density matrix those of an operator on the physical sites.

    Returns:
        The local estimator of the configuration.
    """
    sites, qn, upright, rotated = _prepare(network, qn, terms)
    if not rotated:
        return terms.constant + _energy(network, sites, qn, upright)[0]
    if not upright:
        return terms.constant + _rotated_energy(network, sites, qn, rotated)
    # One batch for both orientations takes less time than one after the other.
    both = upright | rotated
    upright, rotated = (
        {patch: part.get(patch, jnp.zeros_like(both[patch])) for patch in both}
        for part in (upright, rotated)
    )
    turned = jax.tree.map(rotate, sites), jnp.rot90(qn), rotated
    stacked = jax.tree.map(lambda *a: jnp.stack(a), (sites, qn, upright), turned)
    energies = jax.vmap(lambda *args: _energy(network, *args)[0])(*stacked)
    return terms.constant + jnp.sum(energies)


def local_energy_and_derivative(network, qn, terms):
    """``local_energy`` and the logarithmic derivatives (L, L, D, D, D, D) of the amplitude.

    The derivatives reuse the environments of the horizontal terms.
    """
    sites, qn, upright, rotated = _prepare(network, qn, terms)
    total, derivative = _energy(network, sites, qn, upright, derivative=True)
    if rotated:
        total = total + _rotated_energy(network, sites, qn, rotated)
    return total + terms.constant, derivative
