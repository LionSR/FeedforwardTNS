import math
import numpy as np


def get_orderings_2d_mixed(N):
    L = int(np.sqrt(N))
    arr = np.arange(N).reshape((L, L))

    def snake_ordering(a):
        a[1::2, :] = a[1::2, ::-1]
        return a

    def mixed_ordering(a):
        return np.concatenate([a, a + N])

    ordering1 = mixed_ordering(snake_ordering(arr.copy()).flatten())
    ordering2 = mixed_ordering(snake_ordering(arr.copy()).T.flatten())
    ordering3 = mixed_ordering(np.fliplr(ordering1[:N].reshape(L,L))).flatten()
    ordering4 = mixed_ordering(np.flipud(ordering2[:N].reshape(L,L))).flatten()

    return ordering1, ordering2, ordering3, ordering4



def get_orderings_2d_pure(N):
    L = math.isqrt(N)
    ordering0 = np.concatenate([np.arange(N), np.arange(N) + N])
    a = np.arange(N).reshape([L, L])
    a[1::2, :] = a[1::2, ::-1]
    ordering1 = a.flatten()

    a = np.arange(N).reshape([L, L])
    a[1::2, :] = a[1::2, ::-1]
    a = a.transpose()
    ordering2 = a.flatten()

    b1 = np.fliplr(ordering1[:N].reshape(L, L)).flatten()
    ordering3 = b1

    b1 = np.flipud(ordering2[:N].reshape(L, L)).flatten()
    ordering4 = b1

    return ordering1, ordering2, ordering3, ordering4


def get_orderings_2d_pure_zigzag(N):
    L = math.isqrt(N)
    arr = np.arange(N).reshape((L, L))

    ordering1 = np.ravel(arr[:, ::-1] if L % 2 == 0 else arr)
    ordering2 = np.ravel(arr.T[:, ::-1] if L % 2 == 0 else arr.T)
    ordering3 = np.ravel(arr[::-1, ::-1])
    ordering4 = np.ravel(arr.T[::-1, ::-1])

    return ordering1, ordering2, ordering3, ordering4