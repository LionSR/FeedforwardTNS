import math
import numpy as np

def get_orderings_2d_mixed(N):
    L = math.isqrt(N)
    ordering0 = np.concatenate([np.arange(N), np.arange(N) + N])
    a = np.arange(N).reshape([L, L])
    a[1::2, :] = a[1::2, ::-1]
    b1 = a.flatten()
    b2 = b1 + N
    ordering1 = np.concatenate([b1, b2])
    
    a = np.arange(N).reshape([L, L])
    a[1::2, :] = a[1::2, ::-1]
    a = a.transpose()
    b1 = a.flatten()
    b2 = b1 + N
    ordering2 = np.concatenate([b1, b2])
    
    b1 = np.fliplr(ordering1[:N].reshape(L, L)).flatten()
    b2 = b1 + N
    ordering3 = np.concatenate([b1, b2])

    b1 = np.flipud(ordering2[:N].reshape(L, L)).flatten()
    b2 = b1 + N
    ordering4 = np.concatenate([b1, b2])
    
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