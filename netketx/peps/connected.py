r"""The elements of a density matrix that an operator connects to its diagonal.

One pass over the boundary environments of :math:`\rho(s, s)` gives all ratios

.. math::

    r_t = \langle s|O|t\rangle \, \rho(t, s) / \rho(s, s) ,

whose sum is the local estimator. Its derivative goes backward through the whole pass, with the
projections that truncate the boundaries. They must not be held fixed: a fixed projection keeps the
boundary, but not the directions in which it changes. On 8x8 sites with ``D = 4``, ``chi = 16``
and single precision, the mean derivative of a thermal state had a systematic error of about 2 %. The
energy and the entropy nearly cancel in the force of the Renyi-2 free energy, whose error was 12 % of its
length in the metric of the reconfiguration.
"""

import jax
import jax.numpy as jnp

from .boundary import (
    absorb_pair,
    absorb_rows,
    both_ways,
    cut_row,
    map_rows,
    overlap,
    reflect,
    select,
    trivial_boundary,
)
from .energy import _open_row, _pair_amplitudes, _select_rows
from .kernels import two_layers

#: The patches whose elements ``ratios`` finds: single sites and nearest neighbours.
PATCHES = {(1, 1), (1, 2), (2, 1)}


def covers(terms):
    """Whether ``ratios`` finds the elements of all ``terms``."""
    return set(terms.matrices) <= PATCHES


def _row(top, tensors, states, bottom):
    """Amplitudes of a row with one site of the row layer changed, and with two neighbours.

    Args:
        top, bottom: boundaries above and below the row.
        tensors: the layers (L, r, K, D, D, D, D) and (L, 1, K, D, D, D, D) of the row. The column layer does
            not change.
        states: (L,) positions of the current states among the ``r`` of the row layer.

    Returns:
        Arrays (L, r) and (L - 1, r, r), divided by the amplitudes of the configuration.
    """
    sites = cut_row(tensors, top[0].shape[-1], bottom[0].shape[-1])
    _, lefts = _open_row(top, sites, states, bottom, two_layers)
    behind, rights = _open_row(top, sites, states, bottom, two_layers, to_left=True)
    single = jnp.stack(
        [overlap(a, b, "s...,...->s") for a, b in zip(lefts, behind, strict=True)]
    )
    pairs = jnp.stack(list(map(_pair_amplitudes, lefts[:-1], rights[1:])))
    x = jnp.arange(len(states))
    old = pairs[x[:-1], states[:-1], states[1:]]
    return single / single[x, states][:, None], pairs / old[:, None, None]


def ratios(tensors, chi, qn, terms):
    """All ``r_t`` of the configuration ``qn`` (L, L), for the patches of ``terms``.

    Args:
        tensors: (L, L, d, K, D, D, D, D).
        chi: bond dimension of the boundary.
        terms: from ``patch_terms``, for the operator on the physical sites.

    Returns:
        A dict from the patch to an array (rows, columns, r**n), where the last axis has the states that
        replace those of the patch: all of them, or ``terms.coupled``.
    """
    qn = qn.astype(jnp.int32)
    elements = _select_rows(terms, qn)
    variants, current = _variants(tensors.shape[2], qn, terms)
    y, x = jnp.indices(qn.shape)
    network = (
        select(tensors, qn),
        tensors[y[..., None], x[..., None], variants],
        current,
    )
    # The lattice reflected about its diagonal turns vertical pairs into horizontal ones.
    if (2, 1) not in elements:
        network = jax.tree.map(lambda a: a[None], network)
    else:
        rows, opened, current = network
        turned = reflect(rows), reflect(opened), current.T
        network = jax.tree.map(lambda *a: jnp.stack(a), network, turned)

    def amplitudes(rows, opened, current):
        layers = jax.tree.map(lambda a: a[:-1], both_ways((rows, rows.conj())))
        # The backward pass repeats every row instead of storing its intermediate tensors.
        absorb = jax.checkpoint(absorb_pair(chi, two_layers))
        boundaries, *_ = absorb_rows(absorb, layers)

        @jax.checkpoint
        def visit(y, top, bottom):
            tensors = opened[y], rows[y][:, None].conj()
            return _row(top, tensors, current[y], bottom)

        return map_rows(visit, boundaries, trivial_boundary(len(rows), rows.dtype, 2))

    single, pairs = jax.vmap(amplitudes)(*network)
    found = {(1, 1): single[0], (1, 2): pairs[0], (2, 1): pairs[-1].swapaxes(0, 1)}
    return {
        patch: matrix * found[patch].reshape(matrix.shape)
        for patch, matrix in elements.items()
    }


def _variants(d, qn, terms):
    """The states (L, L, r) that can replace those of ``qn``, and the positions of ``qn`` among them."""
    if terms.coupled is None:
        return jnp.broadcast_to(jnp.arange(d, dtype=qn.dtype), (*qn.shape, d)), qn
    return terms.coupled[qn].astype(qn.dtype), jnp.zeros_like(qn)
