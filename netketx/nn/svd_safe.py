"""Singular value decompositions A = U S V^H of real and complex matrices.

Their derivative replaces 1/x by x/(x² + ε), which stays finite where singular
values are degenerate or vanish. It is a JVP that is linear in the tangent, so
forward and reverse mode both work, also inside `jax.lax.scan`.

Under `jax.checkpoint` use the policy `STORE_FACTORS`. The phases of singular
vectors are free, and a GPU that repeats a decomposition in the backward pass can
return other ones than in the forward pass. The gradient is then wrong.
"""

from functools import partial
from math import prod

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

DEFAULT_EPS = 1e-12
STORE_FACTORS = jax.checkpoint_policies.save_only_these_names("svd_factors")


def _safe_inverse(x, eps):
    return x / (x**2 + eps)


def _stored(x):
    """Mark ``x`` for `STORE_FACTORS`, by real parts: JAX fails on complex arrays."""
    if jnp.iscomplexobj(x):
        return jax.lax.complex(_stored(x.real), _stored(x.imag))
    return checkpoint_name(x, "svd_factors")


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def svd(A, epsilon=DEFAULT_EPS):
    """Factors U (m, k), S (k,) and Vh (k, n) of an m x n matrix, k = min(m, n).

    They come from LAPACK or its GPU form. S is real and not negative, in
    descending order; U and Vh are isometric.
    ``epsilon`` is the small parameter of the safe inverse in the derivative.
    """
    return tuple(jnp.linalg.svd(A, full_matrices=False))


@svd.defjvp
def _svd_jvp(epsilon, primals, tangents):
    (A,), (dA,) = primals, tangents
    factors = jax.tree.map(_stored, svd(A, epsilon))
    return factors, svd_tangent(A, dA, factors, epsilon)


@partial(jax.custom_jvp, nondiff_argnums=(1,))
@jax.default_matmul_precision("highest")
def svd_eigh(A, epsilon=DEFAULT_EPS):
    """Like `svd`, from ``eigh`` of the smaller Gram matrix, which GPUs batch better.

    The eigenvectors give the singular vectors on the short side and the
    matrix maps them to those on the long side. Squaring the matrix halves the
    precision: singular values below about sqrt(machine epsilon) times the
    largest one cannot be told from zero. They are returned as exact zeros,
    together with zero vectors on the long side. The product needs full precision,
    which an A100 or newer GPU does not use by default for single-precision data.

    The derivative describes the factors up to the phase of each pair of
    singular vectors, which is all that a product of the factors depends on.
    """
    m, n = A.shape
    short = A if m <= n else A.conj().T
    E, W = jnp.linalg.eigh(short @ short.conj().T)
    E, W = E[::-1], W[:, ::-1]

    keep = E[0] * len(E) * jnp.finfo(E.dtype).eps < E
    S = jnp.sqrt(jnp.where(keep, E, 0))
    S_inv = jnp.where(keep, 1 / jnp.where(keep, S, 1), 0)
    X = (short.conj().T @ W) * S_inv

    U, V = (W, X) if m <= n else (X, W)
    return U, S, V.conj().T


@svd_eigh.defjvp
def _svd_eigh_jvp(epsilon, primals, tangents):
    (A,), (dA,) = primals, tangents
    factors = jax.tree.map(_stored, svd_eigh(A, epsilon))
    return factors, svd_tangent(A, dA, factors, epsilon)


@jax.default_matmul_precision("highest")
def svd_tangent(A, dA, factors, epsilon=DEFAULT_EPS):
    """First-order change (dU, dS, dVh) of the SVD ``factors`` of A along dA.

    With dP = U^H dA V, the singular values change by the real diagonal of dP
    and the vectors rotate by anti-Hermitian matrices,

        dU = U W_U + (1 - U U^H) dA V / S,    dV = V W_V + (1 - V V^H) dA^H U / S,

        W_U[i, j] = (dP[i, j] S[j] + S[i] conj(dP[j, i])) / (S[j]^2 - S[i]^2),
        W_V[i, j] = (S[i] dP[i, j] + conj(dP[j, i]) S[j]) / (S[j]^2 - S[i]^2).

    For a complex matrix the phase of each pair of singular vectors is free;
    as in `jax.numpy.linalg.svd` it is fixed by W_V[i, i] = 0. Each inverse is
    a safe one, so equal or vanishing singular values give zero instead of a
    division by zero.

    The map is linear in dA, which lets JAX transpose it for reverse mode.
    """
    U, S, Vh = factors
    Uh, V = U.conj().T, Vh.conj().T
    s = S.astype(A.dtype)

    dP = Uh @ dA @ V
    dPh = dP.conj().T
    dS = jnp.diagonal(dP).real

    # 1 / (S[j]^2 - S[i]^2), zero on the diagonal.
    gap = _safe_inverse(S[None, :] - S[:, None], epsilon)
    gap = (gap * _safe_inverse(S[None, :] + S[:, None], epsilon)).astype(A.dtype)
    s_inv = _safe_inverse(S, epsilon).astype(A.dtype)

    phase = jnp.diagonal(dP - dPh) * s_inv / 2
    dU = U @ (gap * (dP * s + s[:, None] * dPh) + jnp.diag(phase))
    dV = V @ (gap * (s[:, None] * dP + dPh * s))

    # The part of the change that leaves the span of the singular vectors. It
    # vanishes on a side whose vectors span the whole space; they do not for a
    # rectangular matrix, nor where `svd_eigh` returns zero vectors.
    dAV = dA @ V
    dU = dU + (dAV - U @ (Uh @ dAV)) * s_inv
    dAhU = dA.conj().T @ U
    dV = dV + (dAhU - V @ (Vh @ dAhU)) * s_inv

    return dU, dS, dV.conj().T


def tensor_svd(A, u_legs, vh_legs, chi_max=None, *, decompose=svd):
    """Decompose a tensor between two groups of legs by `svd` or `svd_eigh`.

    Each leg of ``A`` appears once in ``u_legs`` or ``vh_legs``, whose orders set
    the leg orders of the isometries U, of shape (*u, k), and Vh, of shape (k, *vh).
    At most the ``chi_max`` largest singular values are kept.
    """
    u_shape = [A.shape[leg] for leg in u_legs]
    vh_shape = [A.shape[leg] for leg in vh_legs]
    matrix = jnp.transpose(A, (*u_legs, *vh_legs)).reshape(prod(u_shape), -1)
    U, S, Vh = decompose(matrix)
    U, S, Vh = U[:, :chi_max], S[:chi_max], Vh[:chi_max]
    return U.reshape(*u_shape, len(S)), S, Vh.reshape(len(S), *vh_shape)
