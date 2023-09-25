from functools import partial

import jax.numpy as jnp

# from jax import jit
from jax import custom_vjp
from jax.lax import dynamic_slice_in_dim

from math import prod

from .linalg_ops import _safe_inverse, fill_diagonal

DEFAULT_EPS = 1e-12

# it is giving nan...


@partial(custom_vjp, nondiff_argnums=(1,))
def eigh(A, epsilon=DEFAULT_EPS):
    assert epsilon > 0
    E, U = jnp.linalg.eigh(A)
    return jnp.nan_to_num(E), jnp.nan_to_num(U)


def _eigh_fwd(A, epsilon):
    assert epsilon > 0
    E, U = eigh(A, epsilon=epsilon)
    # E = jnp.nan_to_num(E)
    # U = jnp.nan_to_num(U)
    res = (E, U)
    return (E, U), res


def _eigh_bwd(epsilon, res, g):
    assert epsilon > 0
    dE, dU = g
    E, U = res

    E = jnp.nan_to_num(E)
    U = jnp.nan_to_num(U)

    F = E - E[:, None]
    F = _safe_inverse(F, epsilon)
    F = jnp.nan_to_num(F)
    F = fill_diagonal(F, 0)

    Ut = U.T
    UdU = jnp.matmul(Ut, dU)
    dA = U @ (jnp.diag(dE) + F * (UdU - UdU.T) / 2) @ Ut
    return (dA,)


eigh.defvjp(_eigh_fwd, _eigh_bwd)


def svd_eigh(matrix, epsilon=DEFAULT_EPS):
    assert epsilon > 0
    assert matrix.shape[0] <= matrix.shape[1]

    # Compute the eigenvalues and eigenvectors of AA^T
    E, U = eigh(matrix @ matrix.T, epsilon=epsilon)
    E = jnp.nan_to_num(E)
    U = jnp.nan_to_num(U)

    # Sort eigenvalues in descending order
    # idx = jnp.argsort(E)[::-1]
    # S = jnp.sqrt(E[idx])
    # U = U[:, idx]
    # Vh = (matrix.T @ U) / S
    # return U, S, Vh.T

    # Compute Vt using the relation AV = UΣ
    S = jnp.sqrt(E[::-1])
    S_inv = jnp.nan_to_num(_safe_inverse(S, epsilon))
    # S_inv = jnp.nan_to_num(1 / S)
    U = U[:, ::-1]

    Vh = (matrix.T @ U) * S_inv
    return U, S, Vh.T


def svd_truncated_static_eigh(A, chi_max, epsilon=DEFAULT_EPS):
    """
    Like `svd`, but keeps at most `chi_max` many singular values`
    """
    U, S, Vh = svd_eigh(A, epsilon=epsilon)

    # U = U[:, :chi_max]
    # S = S[:chi_max]
    # Vh = Vh[:chi_max, :]
    U = dynamic_slice_in_dim(U, 0, chi_max, 1)
    S = dynamic_slice_in_dim(S, 0, chi_max, 0)
    Vh = dynamic_slice_in_dim(Vh, 0, chi_max, 0)

    return U, S, Vh


def tensor_svd_eigh(A, u_legs, vh_legs, epsilon=DEFAULT_EPS):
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
    U_mat, S, Vh_mat = svd_eigh(A_mat, epsilon)
    k = len(S)
    U = jnp.reshape(U_mat, u_leg_dims + [k])
    Vh = jnp.reshape(Vh_mat, [k] + vh_leg_dims)

    return U, S, Vh


def tensor_svd_truncated_static_eigh(A, u_legs, vh_legs, chi_max=None, epsilon=DEFAULT_EPS):
    """
    Like `tensor_svd`, but keeps at most `chi_max` many singular values and ignores singular values below `cutoff
    """

    u_leg_dims = [A.shape[u_leg] for u_leg in u_legs]
    m = prod(u_leg_dims)
    vh_leg_dims = [A.shape[vh_leg] for vh_leg in vh_legs]
    n = prod(vh_leg_dims)

    A_mat = jnp.reshape(jnp.transpose(A, u_legs + vh_legs), [m, n])
    U_mat, S, Vh_mat = svd_truncated_static_eigh(A_mat, chi_max, epsilon)
    k = len(S)
    U = jnp.reshape(U_mat, u_leg_dims + [k])
    Vh = jnp.reshape(Vh_mat, [k] + vh_leg_dims)

    return U, S, Vh
