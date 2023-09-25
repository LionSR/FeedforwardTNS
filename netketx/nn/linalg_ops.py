import jax.numpy as jnp

Array = jnp.ndarray


def _safe_inverse(x, eps):
    return x / (x**2 + eps)


def fill_diagonal(a, val):
    assert a.ndim >= 2
    i, j = jnp.diag_indices(min(a.shape[-2:]))
    return a.at[..., i, j].set(val)


# noinspection PyPep8Naming
def T(x: Array) -> Array:
    """
    Returns the transpose
    `T(x) == jax.numpy.transpose(x)`
    """
    return jnp.transpose(x)


# noinspection PyPep8Naming
def Cc(x: Array) -> Array:
    return jnp.conjugate(x)


# noinspection PyPep8Naming
def Hc(x: Array) -> Array:
    """
    Returns the is_hermitian conjugate
    `Hc(x) == jax.numpy.transpose(x.conjugate())`
    """
    return T(Cc(x))
