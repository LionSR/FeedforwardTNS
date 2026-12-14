r"""Boundary-MPS environments of an open PEPS, reused across local changes.

A configuration that differs from :math:`\sigma` only in row :math:`r` has the amplitude

.. math::

    \psi = \langle \mathrm{top}_r | \, \mathrm{row}_r \, | \mathrm{bottom}_r \rangle ,

where :math:`\mathrm{top}_r` absorbs the rows above :math:`r` and
:math:`\mathrm{bottom}_r` the rows below. Both depend only on the unchanged rows, so
they are computed once per :math:`\sigma`: the only truncations are the
:math:`2(L-1)` row absorptions, and the strip itself is contracted without truncation.
Within the strip the columns left and right of the changed site are reused as well.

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


def _row_amplitudes(top, row, row_tensors, bottom):
    """Amplitudes (L, d) with one site of a row replaced by each local state."""
    chi, D = top.shape[-2], top.shape[-1]
    closed = jnp.zeros((chi, D, chi), top.dtype).at[0, 0, 0].set(1)
    columns = (top, row, bottom)

    def to_right(left, column):
        return jnp.einsum("alb,axu,ulrd,byd->xry", left, *column), left

    def to_left(right, column):
        return jnp.einsum("xry,axu,ulrd,byd->alb", right, *column), right

    _, lefts = jax.lax.scan(to_right, closed, columns)
    _, rights = jax.lax.scan(to_left, closed, columns, reverse=True)
    return jnp.einsum(
        "calb,caxu,csulrd,cbyd,cxry->cs", lefts, top, row_tensors, bottom, rights
    )


def single_site_amplitudes(site_tensors, qn, chi):
    r"""Amplitudes of ``qn`` with one site set to each of its local states.

    Entry ``[r, c, s]`` is :math:`\psi` of the configuration that equals ``qn``
    except for the value ``s`` at site ``(r, c)``; ``s = qn[r, c]`` gives
    :math:`\psi(\mathrm{qn})` itself as seen through row ``r``.

    Args:
        site_tensors: (L, L, d, D, D, D, D), as from ``AbstractPEPSOpen.site_tensors``.
        qn: (L, L) local-state indices of one configuration.
        chi: bond dimension of the boundary MPS.

    Returns:
        An (L, L, d) array.
    """
    top, bottom = environments(select(site_tensors, qn), chi)
    return jax.vmap(_row_amplitudes)(top, select(site_tensors, qn), site_tensors, bottom)
