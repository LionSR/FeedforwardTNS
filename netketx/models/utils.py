from collections.abc import Sequence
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


def maybe_broadcast(x: int | Sequence[int] | None, filter_shape) -> tuple[int, ...]:
    if x is None:
        # backward compatibility with using None as sentinel for
        # broadcast 1
        x = 1
    if isinstance(x, int):
        return (x,) * len(filter_shape)
    return tuple(x)


def snake_ordering(a):
    a[1::2, :] = a[1::2, ::-1]
    return a


def mixed_ordering(a, N):
    return np.concatenate([a, a + N])


def get_orderings_2d_mixed(N):
    return tuple(mixed_ordering(path, N) for path in get_orderings_2d_pure(N))


def get_orderings_2d_pure(N):
    L = isqrt(N)
    snake = snake_ordering(np.arange(N).reshape(L, L))
    return tuple(
        path.flatten()
        for path in (snake, snake.T, np.fliplr(snake), np.flipud(snake.T))
    )


def get_orderings_2d_pure_zigzag(N):
    L = isqrt(N)
    arr = np.arange(N).reshape((L, L))

    ordering1 = np.ravel(arr[:, ::-1] if L % 2 == 0 else arr)
    ordering2 = np.ravel(arr.T[:, ::-1] if L % 2 == 0 else arr.T)
    ordering3 = np.ravel(arr[::-1, ::-1])
    ordering4 = np.ravel(arr.T[::-1, ::-1])

    return ordering1, ordering2, ordering3, ordering4


def get_orderings_2d_mixed_zigzag(N):
    return tuple(mixed_ordering(path, N) for path in get_orderings_2d_pure_zigzag(N))


def _unit_cell_period(length, period):
    if period is None:
        period = length
    if period <= 0 or length % period:
        raise AssertionError(
            "The MPS period must be a positive divisor of the chain length"
        )
    return period
