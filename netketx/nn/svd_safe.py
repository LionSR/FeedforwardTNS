"""
SVD with a derivative for real and complex matrices that uses a safe inverse,
"safe" in light of degenerate or vanishing singular values

with various convenience wrappers

Under `jax.checkpoint` use the policy `STORE_FACTORS`. The phases of singular
vectors are free, and a GPU that repeats a decomposition in the backward pass can
return other ones than in the forward pass. The gradient is then wrong.
"""

from functools import partial
from math import prod

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

from .linalg_ops import _safe_inverse

DEFAULT_EPS = 1e-12
STORE_FACTORS = jax.checkpoint_policies.save_only_these_names("svd_factors")


def stored(x):
    """Mark ``x`` for `STORE_FACTORS`, a complex array by its two real parts.

    JAX 0.12 fails when a checkpoint stores a marked complex array.
    """
    if jnp.iscomplexobj(x):
        return jax.lax.complex(stored(x.real), stored(x.imag))
    return checkpoint_name(x, "svd_factors")


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def svd(A, epsilon=DEFAULT_EPS):
    """
    SVD with a differentiation rule for real and complex matrices and safe inverse
    (for stability when singular values are degenerate or zero)

    Computes `U`, `S`, `Vh` such that
    1)
        ```
        A
        == (U * S) @ Vh
        == U @ jnp.diag(S) @ Vh
        == U @ (S[:, None] * Vh)
        ```
    2) S is real, non-negative
    3) U and Vh are isometric (`Hc(U) @ U == eye(k)` and `Vh @ Hc(Vh) == eye(k)`)

    The rule is a JVP that is linear in the tangent, so forward and reverse mode
    both work, also inside `jax.lax.scan`.

    Parameters
    ----------
    A : jax.numpy.ndarray
        The matrix to perform the SVD on. Shape (m,n)
    epsilon : float
        The control parameter for safe inverse. 1/x is replaced by x/(x**2 + epsilon)
        Should be very small.

    Returns
    -------
    U : jax.numpy.ndarray
        2D array. shape (m,k) where k = min(m,n) and (m,n) = A.shape
    S : jax.numpy.ndarray
        1D array of real, non-negative singular values. shape (k,)  where k = min(m,n) and (m,n) = A.shape
    Vh : jax.numpy.ndarray
        2D array. shape (k,n) where k = min(m,n) and (m,n) = A.shape
    """
    assert epsilon > 0
    U, S, Vh = jnp.linalg.svd(A, full_matrices=False)
    return U, S, Vh


@svd.defjvp
def _svd_jvp(epsilon, primals, tangents):
    (A,), (dA,) = primals, tangents
    factors = jax.tree.map(stored, svd(A, epsilon))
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


def truncate(factors, chi_max):
    """Keep the ``chi_max`` largest singular values; None keeps all."""
    U, S, Vh = factors
    return U[:, :chi_max], S[:chi_max], Vh[:chi_max, :]


def tensor_decomposition(svd, A, u_legs, vh_legs, chi_max=None):
    """Group the legs of ``A`` into a matrix, apply ``svd``, and ungroup them.

    Each leg of ``A`` appears once in ``u_legs`` or ``vh_legs``, whose orders set
    the leg orders of the isometries U, of shape (*u, k), and Vh, of shape (k, *vh).
    """
    u_shape = [A.shape[leg] for leg in u_legs]
    vh_shape = [A.shape[leg] for leg in vh_legs]
    matrix = jnp.transpose(A, (*u_legs, *vh_legs)).reshape(prod(u_shape), -1)
    U, S, Vh = truncate(svd(matrix), chi_max)
    return U.reshape(*u_shape, len(S)), S, Vh.reshape(len(S), *vh_shape)


def svd_truncated_static(A, chi_max, epsilon=DEFAULT_EPS):
    """Like `svd`, but keep at most ``chi_max`` singular values."""
    return truncate(svd(A, epsilon), chi_max)


def tensor_svd(A, u_legs, vh_legs, epsilon=DEFAULT_EPS):
    """`svd` of a tensor between two groups of legs."""
    return tensor_decomposition(partial(svd, epsilon=epsilon), A, u_legs, vh_legs)


def tensor_svd_truncated(A, u_legs, vh_legs, chi_max=None, epsilon=DEFAULT_EPS):
    """Like `tensor_svd`, but keep at most ``chi_max`` singular values."""
    decompose = partial(svd, epsilon=epsilon)
    return tensor_decomposition(decompose, A, u_legs, vh_legs, chi_max)
