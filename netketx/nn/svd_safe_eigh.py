"""
SVD from the eigendecomposition of a Gram matrix, with a derivative for real
and complex matrices that uses a safe inverse, "safe" in light of degenerate
or vanishing singular values

with various convenience wrappers
"""

from functools import partial
from math import prod

import jax
import jax.numpy as jnp

from .svd_safe import svd_tangent

DEFAULT_EPS = 1e-12


def svd_eigh_impl(matrix, epsilon=DEFAULT_EPS):
    """Factors (U, S, Vh) of ``matrix`` from ``eigh`` of its smaller Gram matrix.

    The eigenvectors give the singular vectors on the short side and the
    matrix maps them to those on the long side. Squaring the matrix halves the
    precision: singular values below about sqrt(machine epsilon) times the
    largest one cannot be told from zero. They are returned as exact zeros,
    together with zero vectors on the long side.
    """
    m, n = matrix.shape
    short = matrix if m <= n else matrix.conj().T
    E, W = jnp.linalg.eigh(short @ short.conj().T)
    E, W = E[::-1], W[:, ::-1]

    keep = E > E[0] * len(E) * jnp.finfo(E.dtype).eps
    S = jnp.sqrt(jnp.where(keep, E, 0))
    S_inv = jnp.where(keep, 1 / jnp.where(keep, S, 1), 0)
    X = (short.conj().T @ W) * S_inv

    U, V = (W, X) if m <= n else (X, W)
    return U, S, V.conj().T


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def svd_eigh(A, epsilon=DEFAULT_EPS):
    """Like `svd_safe.svd`, computed with `svd_eigh_impl`.

    The derivative is the same linear JVP rule, so forward and reverse mode
    both work. It describes the factors up to the phase of each pair of
    singular vectors, which is all that a product of the factors depends on.
    """
    assert epsilon > 0
    return svd_eigh_impl(A)


@svd_eigh.defjvp
def _svd_eigh_jvp(epsilon, primals, tangents):
    (A,), (dA,) = primals, tangents
    factors = svd_eigh(A, epsilon)
    return factors, svd_tangent(A, dA, factors, epsilon)


def svd_truncated_static_eigh(A, chi_max, epsilon=DEFAULT_EPS):
    """
    Like `svd`, but keeps at most `chi_max` many singular values`
    """
    U, S, Vh = svd_eigh(A, epsilon=epsilon)

    U = U[:, :chi_max]
    S = S[:chi_max]
    Vh = Vh[:chi_max, :]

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


def tensor_svd_truncated_eigh(A, u_legs, vh_legs, chi_max=None, epsilon=DEFAULT_EPS):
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
