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

from .boundary import normalize, overlap, reflect, select
from .density import all_boundaries
from .energy import _select_rows
from .kernels.einsum import contract

#: The patches whose elements ``ratios`` finds: single sites and nearest neighbours.
PATCHES = {(1, 1), (1, 2), (2, 1)}


def covers(terms):
    """Whether ``ratios`` finds the elements of all ``terms``."""
    return set(terms.matrices) <= PATCHES


def _row(top, variants, cols, bottom, current):
    """Amplitudes of a row with one site of the row layer changed, and with two neighbours.

    Args:
        top, bottom: boundaries (L, chi, chi, D, D).
        variants: tensors (L, r, D, D, D, D, K) of the row layer, of which ``current`` (L,) are those of
            the configuration.
        cols: tensors (L, D, D, D, D, K) of the column layer. It does not change, so it is contracted once.

    Returns:
        Arrays (L, r) and (L - 1, r, r), divided by the amplitudes of the configuration.
    """
    chi, D = top.shape[-3], top.shape[-1]
    closed = jnp.zeros_like(top, shape=(chi, D, D, chi)).at[0, 0, 0, 0].set(1)

    @jax.checkpoint
    def to_right(left, column):
        t, A, B, b, state = column
        out = contract("alpc,abuv->lpcbuv", left, t)
        out = contract("lpcbuv,vpqek->lcbuqek", out, B)
        out = contract("lcbuqek,sulrdk->scbrqde", out, A)
        opened = contract("scbrqde,cfde->sbrqf", out, b)
        return normalize(opened[state])[0], opened

    @jax.checkpoint
    def to_left(right, column):
        t, A, B, b, state = column
        out = contract("brqf,cfde->brqcde", right, b)
        out = contract("brqcde,vpqek->brcdvpk", out, B)
        out = contract("brcdvpk,sulrdk->sbcvpul", out, A)
        opened = contract("sbcvpul,abuv->salpc", out, t)
        return normalize(opened[state])[0], (right, opened)

    columns = top, variants, cols, bottom, current
    _, lefts = jax.lax.scan(to_right, closed, columns)
    _, (behind, rights) = jax.lax.scan(to_left, closed, columns, reverse=True)
    single = overlap(lefts, behind, "xsbrqf,xbrqf->xs")
    pairs = overlap(lefts[:-1], rights[1:], "xsbrqf,xtbrqf->xst")
    x = jnp.arange(len(cols))
    old = pairs[x[:-1], current[:-1], current[1:]]
    return single / single[x, current][:, None], pairs / old[:, None, None]


def ratios(tensors, chi, qn, terms):
    """All ``r_t`` of the configuration ``qn`` (L, L), for the patches of ``terms``.

    Args:
        tensors: (L, L, d, D, D, D, D, K).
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
        turned = reflect(rows[:, :, None])[:, :, 0], reflect(opened), current.T
        network = jax.tree.map(lambda *a: jnp.stack(a), network, turned)

    def amplitudes(rows, opened, current):
        cols = rows.conj()
        # The backward pass repeats every step instead of storing its intermediate tensors.
        top, bottom, _ = all_boundaries(rows, cols, chi, jax.checkpoint)
        return jax.vmap(_row)(top, opened, cols, bottom, current)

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
