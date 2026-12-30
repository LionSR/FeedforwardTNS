r"""The gauge freedom of an open PEPS.

A matrix on one end of a bond and the inverse of its transpose on the other end leave every amplitude as
it is. The metric with a diagonal shift does depend on them, and so does the rounding error. During an
optimization of a mixed state the two ends drift apart until the steps become unstable.
"""

from functools import partial

import jax
import jax.numpy as jnp


def _powers(matrix, *exponents):
    """Powers of a positive matrix, with eigenvalues of at least 1e-10 of the largest one."""
    w, U = jnp.linalg.eigh(matrix)
    w = jnp.maximum(w, 1e-10 * w[-1])
    return [(U * w**p) @ U.conj().T for p in exponents]


def _balance_bond(first, second):
    """Balance the leading legs of two tensors, contracted as ``sum_b first[b] second[b]``."""
    shapes = first.shape, second.shape
    first, second = (a.reshape(len(a), -1) for a in (first, second))
    S = first @ first.conj().T
    R = second.conj() @ second.T
    root, inverse = _powers(S, 0.5, -0.5)
    (middle,) = _powers(root @ R @ root, 0.5)
    # The solution P of P S P = R, whose root makes both Gram matrices equal.
    change, back = _powers(inverse @ middle @ inverse, 0.5, -0.5)
    return (change @ first).reshape(shapes[0]), (back.T @ second).reshape(shapes[1])


@partial(jax.jit, static_argnames="sweeps")
def balance(tensors, sweeps=1, norm=None):
    """The same PEPS with equal Gram matrices on both ends of every bond, and sites of equal norm.

    Changing one bond changes the Gram matrices of the others, so a few sweeps are needed at the start.
    The amplitudes stay the same up to rounding, which bonds of almost no weight amplify.

    Args:
        tensors: (L, L, d, D, D, D, D) with the bonds up, left, right, down.
        sweeps: number of sweeps over all bonds.
        norm: the norm of every site afterwards, which rescales the state. By default the state keeps its
            scale.
    """
    dtype = tensors.dtype
    A = tensors.astype(jnp.result_type(dtype, jnp.float64))
    pair = jax.vmap(jax.vmap(_balance_bond))

    def along(A, near, far):
        """Balance the bonds between neighbours in the second axis, every other one at a time."""
        for start in (0, 1):
            a, b = A[:, start:-1:2], A[:, start + 1 :: 2]
            if a.shape[1] == 0:
                continue
            a, b = pair(jnp.moveaxis(a, near, 2), jnp.moveaxis(b, far, 2))
            A = A.at[:, start:-1:2].set(jnp.moveaxis(a, 2, near))
            A = A.at[:, start + 1 :: 2].set(jnp.moveaxis(b, 2, far))
        return A

    for _ in range(sweeps):
        A = along(A, 5, 4)
        A = along(A.swapaxes(0, 1), 6, 3).swapaxes(0, 1)
    norms = site_norms(A)
    if norm is None:
        norm = jnp.exp(jnp.mean(jnp.log(norms)))
    return (A / norms * norm).astype(dtype)


def site_norms(tensors):
    """The norm of every site tensor, with axes of length one for the other indices."""
    axes = tuple(range(2, tensors.ndim))
    return jnp.sqrt(jnp.sum(jnp.abs(tensors) ** 2, axis=axes, keepdims=True))
