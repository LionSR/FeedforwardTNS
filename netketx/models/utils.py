from math import isqrt

import jax.numpy as jnp
import numpy as np


def local_indices(hilbert, x):
    """Flatten the batch axes: [..., n] -> (integer labels [batch, n], batch shape)."""
    x = jnp.atleast_2d(x)
    labels = hilbert.states_to_local_indices(x.reshape(-1, x.shape[-1]))
    return labels, x.shape[:-1]


def local_indices_mixed(hilbert, x):
    """Split [..., 2n] into row and column labels [batch, n] and the batch shape."""
    labels, batch_shape = local_indices(hilbert, x)
    return *jnp.split(labels, 2, axis=-1), batch_shape


def snake_orderings(N):
    """Four boustrophedon paths over an L x L lattice: by rows, by columns, mirrored."""
    L = isqrt(N)
    snake = np.arange(N).reshape(L, L)
    snake[1::2] = snake[1::2, ::-1]
    return tuple(
        path.flatten()
        for path in (snake, snake.T, np.fliplr(snake), np.flipud(snake.T))
    )


def _unit_cell_period(length, period):
    if period is None:
        period = length
    if period <= 0 or length % period:
        raise AssertionError(
            "The MPS period must be a positive divisor of the chain length"
        )
    return period
