"""
SVD from the eigendecomposition of a Gram matrix, with a derivative for real
and complex matrices that uses a safe inverse, "safe" in light of degenerate
or vanishing singular values

with various convenience wrappers
"""

from functools import partial

import jax
import jax.numpy as jnp

from .svd_safe import (
    DEFAULT_EPS,
    stored,
    svd_tangent,
    tensor_decomposition,
    truncate,
)


@jax.default_matmul_precision("highest")
def svd_eigh_impl(matrix, epsilon=DEFAULT_EPS):
    """Factors (U, S, Vh) of ``matrix`` from ``eigh`` of its smaller Gram matrix.

    The eigenvectors give the singular vectors on the short side and the
    matrix maps them to those on the long side. Squaring the matrix halves the
    precision: singular values below about sqrt(machine epsilon) times the
    largest one cannot be told from zero. They are returned as exact zeros,
    together with zero vectors on the long side. The product needs full precision,
    which an A100 or newer GPU does not use by default for single-precision data.
    """
    m, n = matrix.shape
    short = matrix if m <= n else matrix.conj().T
    E, W = jnp.linalg.eigh(short @ short.conj().T)
    E, W = E[::-1], W[:, ::-1]

    keep = E[0] * len(E) * jnp.finfo(E.dtype).eps < E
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
    factors = jax.tree.map(stored, svd_eigh(A, epsilon))
    return factors, svd_tangent(A, dA, factors, epsilon)


def svd_truncated_static_eigh(A, chi_max, epsilon=DEFAULT_EPS):
    """Like `svd_eigh`, but keep at most ``chi_max`` singular values."""
    return truncate(svd_eigh(A, epsilon), chi_max)


def tensor_svd_eigh(A, u_legs, vh_legs, epsilon=DEFAULT_EPS):
    """`svd_eigh` of a tensor between two groups of legs."""
    return tensor_decomposition(partial(svd_eigh, epsilon=epsilon), A, u_legs, vh_legs)


def tensor_svd_truncated_eigh(A, u_legs, vh_legs, chi_max=None, epsilon=DEFAULT_EPS):
    """Like `tensor_svd_eigh`, but keep at most ``chi_max`` singular values."""
    decompose = partial(svd_eigh, epsilon=epsilon)
    return tensor_decomposition(decompose, A, u_legs, vh_legs, chi_max)
