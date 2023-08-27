from typing import Union, Optional, Sequence, Tuple

from math import isqrt
import numpy as np
import jax.numpy as jnp


def maybe_broadcast(x: Optional[Union[int, Sequence[int]]], kernel_size) -> Tuple[int, ...]:
    if x is None:
        # backward compatibility with using None as sentinel for
        # broadcast 1
        x = 1
    if isinstance(x, int):
        return (x,) * len(kernel_size)
    return tuple(x)


def snake_ordering(a):
    a[1::2, :] = a[1::2, ::-1]
    return a


def mixed_ordering(a, N):
    return np.concatenate([a, a + N])


def get_orderings_2d_mixed(N):
    L = isqrt(N)
    arr = np.arange(N).reshape((L, L))

    ordering1 = mixed_ordering(snake_ordering(arr.copy()).flatten(), N)
    ordering2 = mixed_ordering(snake_ordering(arr.copy()).T.flatten(), N)
    ordering3 = mixed_ordering(np.fliplr(ordering1[:N].reshape(L, L)), N).flatten()
    ordering4 = mixed_ordering(np.flipud(ordering2[:N].reshape(L, L)), N).flatten()

    return ordering1, ordering2, ordering3, ordering4


def get_orderings_2d_pure(N):
    L = isqrt(N)
    arr = np.arange(N).reshape((L, L))

    ordering1 = snake_ordering(arr.copy()).flatten()
    ordering2 = snake_ordering(arr.copy()).T.flatten()
    ordering3 = np.fliplr(ordering1.reshape(L, L)).flatten()
    ordering4 = np.flipud(ordering2.reshape(L, L)).flatten()

    return ordering1, ordering2, ordering3, ordering4


def get_orderings_2d_pure_zigzag(N):
    L = isqrt(N)
    arr = np.arange(N).reshape((L, L))

    ordering1 = np.ravel(arr[:, ::-1] if L % 2 == 0 else arr)
    ordering2 = np.ravel(arr.T[:, ::-1] if L % 2 == 0 else arr.T)
    ordering3 = np.ravel(arr[::-1, ::-1])
    ordering4 = np.ravel(arr.T[::-1, ::-1])

    return ordering1, ordering2, ordering3, ordering4


def get_orderings_2d_mixed_zigzag(N):
    L = isqrt(N)
    arr = np.arange(N).reshape((L, L))

    ordering1 = mixed_ordering(np.ravel(arr[:, ::-1] if L % 2 == 0 else arr), N)
    ordering2 = mixed_ordering(np.ravel(arr.T[:, ::-1] if L % 2 == 0 else arr.T), N)
    ordering3 = mixed_ordering(np.ravel(arr[::-1, ::-1]), N)
    ordering4 = mixed_ordering(np.ravel(arr.T[::-1, ::-1]), N)

    return ordering1, ordering2, ordering3, ordering4
