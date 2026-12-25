r"""The density matrix of a purified PEPS applied to the purification.

A purification :math:`\Psi(s, k)` of spins ``s`` and ancillas ``k`` has the density matrix
:math:`\rho = \Psi \Psi^\dagger`. With :math:`f = (\rho \Psi) / \Psi` the mean of ``f`` over
:math:`|\Psi|^2` is :math:`\mathrm{tr} \rho^2 / \mathrm{tr} \rho`, the purity of a normalized state, and
the derivative of the Renyi-2 entropy is a covariance with ``f``. The amplitude

.. math::

    (\rho \Psi)(s, k) = \sum_{t, q} \Psi(s, q) \, \Psi^*(t, q) \, \Psi(t, k)

is a network of three layers. Joined to one PEPS it has the bond dimension ``D**3``. Here a boundary
keeps one tensor for every layer of a site, and a row absorbs the layers one after the other: it is a row
of ``3 L`` sites, in which the bonds of two layers pass by the third. The leading cost falls from
``chi**2 D**12`` to ``chi**2 D**6 + chi**3 D**4``. See ``boundary`` for the truncation.

The tensors at the edges have fewer bonds and take a small part of the time: a lattice of 4x4 sites costs
little more than its 4 inner sites. Only the kernels of a fixed size pad all tensors to the size of an inner one.
"""

from math import prod

import jax
import jax.numpy as jnp

from . import kernels
from .boundary import complex_log
from .density import log_density
from .kernels.einsum import contract, orthonormal

#: Places of the bonds for the next layer, see ``kernels.layers_einsum``. A sketch passes the layers from
#: the last to the first, a projection from the first to the last, and then the next column follows.
_SKETCH = (("l", "s1", "s2"), ("l", "s2", "s1"), ("s1", "l", "s2"))
_PROJECT = (("r", "s2", "s1"), ("s1", "r", "s2"), ("s2", "r", "s1"))


def _orthonormal(Y):
    """Orthonormal basis of the columns of (n, q, d, k) for every sample."""
    columns = Y.reshape(len(Y), -1, Y.shape[-1])
    # The columns are products of random numbers and differ by orders of magnitude.
    size = jnp.linalg.norm(columns, axis=1, keepdims=True)
    return jax.vmap(orthonormal)(columns / jnp.where(size > 0, size, 1)).reshape(
        Y.shape
    )


def _identity(n, shape, dtype):
    """The basis of all vectors with the axes ``shape``, for ``n`` samples."""
    size = prod(shape)
    return jnp.broadcast_to(
        jnp.eye(size, dtype=dtype).reshape(*shape, size), (n, *shape, size)
    )


def _factors(v):
    """The inverse of the largest entry of every sample, so that half precision can hold it."""
    size = jnp.abs(v).max(tuple(range(1, v.ndim))).astype(jnp.float32)
    return 1 / jnp.maximum(size, jnp.finfo(jnp.float32).tiny)


def _tables(site, size):
    """Tables (index, p, l, u, r, v, d) of the three layers of a site (s, D, D, D, D, k).

    The first layer is chosen by ``s``, the last by ``k``, and the middle one is the same for all samples.
    ``size`` is that of the padded bonds, or None.
    """
    first = contract("spnrdk->spnrkd", site)[:, :, :, None]
    middle = contract("spnrdk->pnkrsd", site.conj())[None]
    last = contract("spnrdk->kpnsrd", site)[:, :, :, :, :, None]
    if size is None:
        return first, middle, last

    def pad(table):
        widths = [(0, 0)] * table.ndim
        for axis in (1, 2, 4, 6):  # the bonds p, l, r, d
            widths[axis] = (0, size - table.shape[axis])
        for axis in (3, 5):  # u and v: the tiles of a GPU kernel are powers of two
            n = table.shape[axis]
            widths[axis] = (0, (1 << (n - 1).bit_length()) - n)
        return jnp.pad(table, widths)

    return tuple(map(pad, (first, middle, last)))


def _absorb_row(boundary, tables, indices, vectors, kernel, padded):
    """The truncated boundary after one more row, and the logarithms of its norms.

    Args:
        boundary: for every column and layer a tensor (n, left, D, right) with bonds up to ``chi``.
        tables, indices: for every column and layer the table and its indices (n,).
        vectors: (L, 3, D, chi).
        padded: whether all tensors have the size of an inner one.
    """
    L, (n, bond, D, _) = len(boundary), boundary[0][0].shape
    dtype, chi = boundary[0][0].dtype, vectors.shape[-1]
    ones = jnp.ones(n, jnp.float32)
    # The bonds beyond the edge have size 1, or that of an inner bond with padding.
    outer = D if padded else 1
    edge = n, outer, outer, bond, outer, 1

    # All vectors start from the closed edge.
    right = jnp.zeros((*edge, chi), dtype).at[:, 0, 0, 0, 0, 0].set(1)
    factors = ones
    behind = [[None] * 3 for _ in range(L)]
    for x in reversed(range(L)):
        for j in reversed(range(3)):
            behind[x][j] = right, factors
            if (x, j) == (0, 0):
                break
            right = kernel.sketch(
                boundary[x][j],
                right,
                tables[x][j],
                indices[x][j],
                vectors[x, j, : tables[x][j].shape[-1]],
                factors,
                _SKETCH[j],
            )
            factors = _factors(right)

    left = jnp.zeros((*edge, bond), dtype).at[:, 0, 0, 0, 0, 0, 0].set(1)
    factors = ones
    new, lognorm = [], jnp.zeros(n, jnp.finfo(dtype).dtype)
    for x in range(L):
        new.append([])
        for j in range(3):
            site = tables[x][j], indices[x][j]
            m = boundary[x][j]
            right, right_factors = behind[x][j]
            rows, after = (left.shape[3], site[0].shape[-1]), right.shape[1:-1]
            before, beyond = prod(rows), prod(after)
            if not padded and before <= min(chi, beyond):
                Q = _identity(n, rows, dtype)  # nothing to truncate
            else:
                if not padded and beyond <= chi:
                    # As many random vectors as dimensions would be close to linearly dependent.
                    right, right_factors = _identity(n, after, dtype), ones
                Q = _orthonormal(
                    kernel.close(left, m, *site, right, factors, right_factors)
                )
            left = kernel.project(Q, left, *site, m, factors, _PROJECT[j])
            lognorm = lognorm - jnp.log(factors.astype(lognorm.dtype))
            factors = _factors(left)
            new[x].append(Q)
    rest = left[:, 0, 0, :, 0, 0, 0]
    norm = jnp.linalg.norm(rest, axis=1)
    last = contract("nqdk,nk->nqd", Q, rest / norm[:, None])
    new[-1][-1] = jnp.zeros_like(Q).at[..., 0].set(last)
    return new, lognorm + jnp.log(norm)


def log_trace(tensors, chi):
    r"""Real :math:`\ln \mathrm{tr} \rho`, the squared norm of a purification (L, L, d, D, D, D, D, K)."""
    traced = jnp.moveaxis(tensors, 2, -2)
    traced = traced.reshape(*traced.shape[:-2], -1)
    return log_density(traced, traced.conj(), chi).real


def log_density_times_purification(tensors, states, chi, impl="auto"):
    r"""Complex :math:`\ln (\rho \Psi)(s, k)` for a batch of samples.

    The contraction has no derivative rule: the gradient of the Renyi-2 entropy needs only the values.

    The truncation makes the purity too small. For a trained state of 4x4 spins with ``D = 3`` the mean of
    ``f`` is lower than at ``chi = 96`` by 7 % at 32, 1.7 % at 48 and 0.6 % at 64. The kernels
    ``"triton"`` are fastest at powers of two, and much slower beyond 64.

    The kernels ``"triton"`` multiply in half precision. They pad the edges, so their advantage grows with
    the lattice: for 4x4 sites with ``D = 4`` and ``chi = 32`` they are 1.4 times faster than ``"einsum"``. Their
    results agree for states of 4x4 spins with a Renyi-2 entropy near 2, but at an entropy of 9 single values
    are wrong by more than the mean, which itself is off by about ten percent. Compare a few hundred samples
    with ``"einsum"`` first.

    Args:
        tensors: (L, L, d, D, D, D, D, K) with the bonds up, left, right, down.
        states: (n, L, L), the state ``s * K + k`` of every site.
        chi: bond dimension of the boundary, which has a tensor for every layer.
        impl: ``"einsum"``, which ``"auto"`` also selects, or ``"triton"``, see above.
    """
    L, _, d, D, *_, K = tensors.shape
    n, dtype = len(states), tensors.dtype
    kernel = kernels.choose(impl, chi, D, dtype, kernels.LAYERS, legs=max(d, K))
    spins, ancillas = (v.astype(jnp.int32) for v in jnp.divmod(states, K))
    real = jnp.finfo(dtype).dtype
    # Every column has vectors of its own: shared ones would only span symmetric products.
    vectors = jax.random.normal(jax.random.key(0), (L, 3, D, chi), real)
    size = kernel.table_size(D)
    padded = size is not None
    shape = (n, chi, D, chi) if padded else (n, 1, 1, 1)
    start = jnp.zeros(shape, dtype).at[:, 0, 0, 0].set(1)

    def table(site, x, first):
        """The layers of a site (s, up, left, right, down, k) without the bonds beyond the edge."""
        edges = first, x == 0, x == L - 1, L == 1
        up, left, right, down = (slice(1 if v else D) for v in edges)
        return _tables(site[:, up, left, right, down], size)

    middle = L // 2
    total, boundaries = 0, []
    for rows, sites in (
        (range(middle), tensors),
        (range(L - 1, middle - 1, -1), tensors.swapaxes(3, 6)),
    ):
        boundary = [[start] * 3] * L
        for y in rows:
            tables = [table(sites[y, x], x, y == rows[0]) for x in range(L)]
            indices = [
                (spins[:, y, x], jnp.zeros(n, jnp.int32), ancillas[:, y, x])
                for x in range(L)
            ]
            boundary, lognorm = _absorb_row(
                boundary, tables, indices, vectors, kernel, padded
            )
            total = total + lognorm
        boundaries.append([m for column in boundary for m in column])

    value = jnp.zeros((n, shape[1], shape[1]), dtype).at[:, 0, 0].set(1)
    for above, below in zip(*boundaries):
        value = contract("nab,napc->nbpc", value, above)
        value = contract("nbpc,nbpd->ncd", value, below)
        norm = jnp.linalg.norm(value, axis=(1, 2), keepdims=True)
        value = value / norm
        total = total + jnp.log(norm[:, 0, 0])
    return complex_log(value[:, 0, 0], total)
