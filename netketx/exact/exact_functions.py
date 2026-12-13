"""Legacy mixed-state objectives for supplied matrices, including raw states."""

import jax.numpy as jnp
import netket as nk
import numpy as np


def central_diff_grad(func, x, eps, *args, dtype=None):
    """Central differences, using the conjugate Wirtinger derivative for complex x."""
    result_type = nk.jax.maybe_promote_to_complex(
        x.dtype, np.asarray(func(x, *args)).dtype
    )
    grad = np.empty(len(x), dtype=result_type)
    step = np.zeros(len(x), dtype=x.dtype if dtype is None else dtype)
    for i in range(len(x)):
        step[i] = eps
        real = (func(x + step, *args) - func(x - step, *args)) / (2 * eps)
        if nk.jax.is_complex_dtype(x.dtype):
            imag = (func(x + 1j * step, *args) - func(x - 1j * step, *args)) / (2 * eps)
            grad[i] = (real + 1j * imag) / 2
        else:
            grad[i] = real
        step[i] = 0
    return grad


def _trace_product(a, b):
    return jnp.einsum("ij,ji->", a, b)


def _entropy(rho):
    purity = _trace_product(rho, rho).real
    return -jnp.log(purity), purity


def expect_exact_vstate(vstate, H_dense):
    return _trace_product(H_dense, vstate.to_matrix(normalize=True)).real


def entropy_exact_vstate(vstate):
    """Return the Rényi-2 entropy and purity."""
    return _entropy(vstate.to_matrix(normalize=True))


def free_energy_exact_vstate(vstate, H_dense, invT):
    rho = vstate.to_matrix(normalize=True)
    return (invT * _trace_product(H_dense, rho)).real - _entropy(rho)[0]


def finite_energy_exact_vstate(vstate, H_dense, E, lamda):
    rho = vstate.to_matrix(normalize=True)
    energy = _trace_product(H_dense, rho)
    return (0.5 * lamda**2 * (energy - E) ** 2).real - _entropy(rho)[0]


def expect_exact(x, unravel, vstate, H_dense):
    vstate.parameters = unravel(x)
    return expect_exact_vstate(vstate, H_dense)


def entropy_exact(x, unravel, vstate):
    vstate.parameters = unravel(x)
    return entropy_exact_vstate(vstate)[0]


def free_energy_exact(x, unravel, vstate, H_dense, beta):
    vstate.parameters = unravel(x)
    return free_energy_exact_vstate(vstate, H_dense, beta)


def finite_energy_exact(x, unravel, vstate, H_dense, E, lamda):
    vstate.parameters = unravel(x)
    return finite_energy_exact_vstate(vstate, H_dense, E, lamda)
