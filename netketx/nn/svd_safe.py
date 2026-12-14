"""
SVD with a derivative for real and complex matrices that uses a safe inverse,
"safe" in light of degenerate or vanishing singular values

with various convenience wrappers
"""

from functools import partial
from math import prod

import jax
import jax.numpy as jnp

from .linalg_ops import _safe_inverse

DEFAULT_EPS = 1e-12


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
    both work, also inside `jax.lax.scan` and `jax.checkpoint`.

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
    factors = svd(A, epsilon)
    return factors, svd_tangent(A, dA, factors, epsilon)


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


def svd_truncated_static(A, chi_max, epsilon=DEFAULT_EPS):
    """
    Like `svd`, but keeps at most `chi_max` many singular values`
    """
    U, S, Vh = svd(A, epsilon=epsilon)

    U = U[:, :chi_max]
    S = S[:chi_max]
    Vh = Vh[:chi_max, :]

    return U, S, Vh


def tensor_svd(A, u_legs, vh_legs, epsilon=DEFAULT_EPS):
    """
    SVD for tensors.
    (group legs, perform SVD, ungroup legs)

    Parameters
    ----------
    A : jax.numpy.ndarray
        The tensor to perform the svd on. shape (a1,a2,...)
    u_legs : List of int
        The indices/legs of `A` that are grouped to the first matrix index for SVD
        (they end up as legs of `U`). The order determines the leg-order of `U`
        Each integer in range(len(A.shape)) must appear exactly once in `u_legs` xor `vh_legs`
    vh_legs : List of int
        The indices/legs of `A` that are grouped to the second matrix index for SVD
        (they end up as legs of `Vh`). The order determines the leg-order of `Vh`
        Each integer in range(len(A.shape)) must appear exactly once in `u_legs` xor `vh_legs`
    epsilon : float
        The control parameter for safe inverse. 1/x is replaced by x/(x**2 + epsilon)
        Should be very small.


    Returns
    -------
    U : jax.numpy.ndarray
        Isometric tensor with shape (u1,u2,...,k) where ui = A.shape[u_legs[i]]
    S : jax.numpy.ndarray
        1D array of singular values with shape (k,)
    Vh : jax.numpy.ndarray
        Isometric tensor with shape (k,vh1,vh2,...) where vhi = A.shape[vh_legs[i]]
    """

    u_leg_dims = [A.shape[u_leg] for u_leg in u_legs]
    m = prod(u_leg_dims)
    vh_leg_dims = [A.shape[vh_leg] for vh_leg in vh_legs]
    n = prod(vh_leg_dims)

    A_mat = jnp.reshape(jnp.transpose(A, u_legs + vh_legs), [m, n])
    U_mat, S, Vh_mat = svd(A_mat, epsilon)
    k = len(S)
    U = jnp.reshape(U_mat, u_leg_dims + [k])
    Vh = jnp.reshape(Vh_mat, [k] + vh_leg_dims)

    return U, S, Vh


def tensor_svd_truncated(A, u_legs, vh_legs, chi_max=None, epsilon=DEFAULT_EPS):
    """
    Like `tensor_svd`, but keeps at most `chi_max` many singular values and ignores singular values below `cutoff
    """

    u_leg_dims = [A.shape[u_leg] for u_leg in u_legs]
    m = prod(u_leg_dims)
    vh_leg_dims = [A.shape[vh_leg] for vh_leg in vh_legs]
    n = prod(vh_leg_dims)

    A_mat = jnp.reshape(jnp.transpose(A, u_legs + vh_legs), [m, n])
    U_mat, S, Vh_mat = svd_truncated_static(A_mat, chi_max, epsilon)
    k = len(S)
    U = jnp.reshape(U_mat, u_leg_dims + [k])
    Vh = jnp.reshape(Vh_mat, [k] + vh_leg_dims)

    return U, S, Vh
