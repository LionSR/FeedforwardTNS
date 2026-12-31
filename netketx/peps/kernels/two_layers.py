"""The contractions of ``einsum`` for the two layers of a density matrix, which stay apart.

A layer has legs (Kraus, up, left, right, down) and both share the Kraus leg. A tensor of the boundary or an
environment has one leg for the row layer and one for the column layer wherever that of ``einsum`` has one
leg for a layer. A double-layer tensor would have ``D**8`` entries, and a boundary would absorb it with
``D**12`` operations at ``chi = D**2``. Through one layer after the other it takes ``D**10`` operations and
keeps ``chi**2 D**2`` entries per site. ``einsum`` chooses the order of the moves of a sweep, and multiplies the
two layers first only if the Kraus leg is so large that this takes fewer operations.

Letters: ``a, b`` are bonds of the upper boundary, ``c, f`` of the lower one. The row layer is ``kulrd`` and
the column layer ``kvpqe``.
"""

import jax
import jax.numpy as jnp

from . import einsum
from .einsum import contract, unit_scale

#: Singular values of a sketch below this fraction of its norm are damped in the derivative of the basis.
CUT = 1e-3


@jax.custom_jvp
def orthonormal(Y):
    """``einsum.orthonormal`` with a derivative for a sketch of nearly lower rank.

    With ``Y = Q R`` the space of the basis changes by ``(1 - Q Q^+) dY R^-1``. A rotation within the
    basis cancels in the network, so it is left out. The small singular values of ``R`` are damped below
    ``CUT``: their inverse amplifies rounding errors, and in single precision the derivative of one local
    energy in about ten thousand was wrong by its own size.

    The derivative solves small systems in double precision. Without ``jax_enable_x64`` they stay in single
    precision, and the outliers of the derivative are larger.
    """
    return einsum.orthonormal(Y)


@orthonormal.defjvp
def _orthonormal_jvp(primals, tangents):
    (Y,), (dY,) = primals, tangents
    Q = orthonormal(Y)
    # The scale of the sketch is taken out, so its square cannot vanish, and a zero sketch is damped too.
    scaled, scale = unit_scale(Y)
    R = (Q.conj().T @ scaled).astype(jnp.promote_types(Y.dtype, jnp.float64))
    gram = R @ R.conj().T
    trace = jnp.trace(gram).real
    damping = CUT**2 * jnp.where(trace > 0, trace, 1)
    gram = gram + damping * jnp.eye(len(gram), dtype=gram.dtype)
    factor = jnp.linalg.cholesky(gram), True
    # The second term removes most of the error of the damping at the larger singular values.
    first = jax.scipy.linalg.cho_solve(factor, R)
    inverse = first + damping * jax.scipy.linalg.cho_solve(factor, first)
    return Q, ((dY - Q @ (Q.conj().T @ dY)) / scale) @ inverse.conj().T.astype(Y.dtype)


def refines(dtype):
    """A second pass costs as much as the first one, and a derivative would go through both."""
    return False


def _join(opened):
    """One axis for the states of both layers, those of the row layer first."""
    return opened.reshape(-1, *opened.shape[2:])


def move_right(left, top, sites, bottom):
    """The environment left of a column, moved across it, for all states of both layers."""
    out = contract("alpc,abuv,skulrd,tkvpqe,cfde->stbrqf", left, top, *sites, bottom)
    return _join(out)


def move_left(right, top, sites, bottom):
    """The environment right of a column, moved across it, for all states of both layers."""
    out = contract("brqf,abuv,skulrd,tkvpqe,cfde->stalpc", right, top, *sites, bottom)
    return _join(out)


def block(carry, m, site):
    """The part of a row left of a cut, with the new site, before its projection."""
    return contract("galp,abuv,kulrd,kvpqe->gdebrq", carry, m, *site)


def close(carry, m, site, behind):
    """The sketch of one site of the compressed boundary."""
    return contract("gdebrq,brqs->gdes", block(carry, m, site), behind)


def project(carry, m, site, Q):
    """What is left of the row after the projection on ``Q``."""
    return contract("gdej,gdebrq->jbrq", Q.conj(), block(carry, m, site))


def sketch(m, behind, sites, vectors):
    """The part of the row behind a cut times test vectors that are products over the layers."""
    A, B = (
        contract("skulrd,dx->skulrx", site, v)
        for site, v in zip(sites, vectors, strict=True)
    )
    out = contract("abuv,brqx->auvrqx", m, behind)
    out = contract("auvrqx,skulrx->savqlkx", out, A)
    return _join(contract("savqlkx,tkvpqx->stalpx", out, B))


def hole(site, left, top, right, bottom):
    """A row without its ``site`` in one layer and in the other."""
    A, B = site
    left = contract("alpc,abuv->lpcbuv", left, top)
    right = contract("brqf,cfde->brqcde", right, bottom)
    # The layer that is differentiated is left out, so no D**8 tensor appears.
    row = contract("lpcbuv,kvpqe->lcbuqek", left, B)
    col = contract("lpcbuv,kulrd->pcbvrdk", left, A)
    return (
        contract("lcbuqek,brqcde->kulrd", row, right),
        contract("pcbvrdk,brqcde->kvpqe", col, right),
    )
