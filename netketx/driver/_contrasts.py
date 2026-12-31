"""Centering the rows of a Jacobian without subtracting their mean.

The derivative of a logarithm is huge at a sample near a zero. Subtracting the mean puts a part of this row
into every other row, where rounding then erases the row itself. Differences between the samples need no
mean. Those of a Helmert matrix, taken from the smallest row to the largest, leave the huge row in the last
difference only, so the others keep their digits whatever its size.
"""

import jax
import jax.numpy as jnp


class Contrasts:
    r"""An isometry :math:`C` from the centered functions of ``n`` samples to ``n - 1`` numbers.

    For a function ``x`` of the samples with weights ``p`` of sum one,
    :math:`\sum_k (Cx)_k^* (Cy)_k = \langle x^* y \rangle - \langle x \rangle^* \langle y \rangle`.

    Args:
        sizes: the norms of the rows of the Jacobian, which set the order of the samples.
        p: the weights of the samples, by default ``1 / n``.
    """

    def __init__(self, sizes, p=None):
        self.order = jnp.argsort(sizes)
        self.p = jnp.full_like(sizes, 1 / len(sizes)) if p is None else p

    def _factors(self, dtype):
        p = self.p[self.order].astype(dtype)
        total = jnp.cumsum(p)
        before = jnp.maximum(total[:-1], jnp.finfo(dtype).tiny)
        return p, before, jnp.sqrt(p[1:] * (before / total[1:]))

    def __call__(self, x):
        """``C x`` along the first axis: ``(n, ...)`` to ``(n - 1, ...)``."""
        x = x[self.order]
        shape = (-1,) + (1,) * (x.ndim - 1)
        p, before, scale = (
            a.reshape(shape) for a in self._factors(jnp.finfo(x.dtype).dtype)
        )
        return scale * (jnp.cumsum(p * x, axis=0)[:-1] / before - x[1:])

    def transpose(self, y):
        """``C.T y`` of a vector: one coefficient per sample, with sum zero."""
        zeros = jnp.zeros(len(self.order), y.dtype)
        (out,) = jax.linear_transpose(self, zeros)(y)
        return out

    def congruence(self, kernel):
        """``C kernel C.T`` for the overlaps ``kernel`` of the rows."""
        return self(self(kernel).T).T
