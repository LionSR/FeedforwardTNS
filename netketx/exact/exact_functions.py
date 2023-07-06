import numpy as np
import netket as nk

# from jax import numpy as jnp
from jax import numpy as jnp

# from netket.vqs.mc_mixed_state import MCMixedState
# from netket.operator import DiscreteOperator

## Finite differences


def central_diff_grad(func, x, eps, *args, dtype=None):
    """ """
    if dtype is None:
        dtype = x.dtype

    grad = np.zeros(len(x), dtype=nk.jax.maybe_promote_to_complex(x.dtype, func(x, *args).dtype))
    epsd = np.zeros(len(x), dtype=dtype)
    epsd[0] = eps
    for i in range(len(x)):
        assert not np.any(np.isnan(x + epsd))
        grad_r = 0.5 * (func(x + epsd, *args) - func(x - epsd, *args))
        if nk.jax.is_complex(x):
            grad_i = 0.5 * (func(x + 1j * epsd, *args) - func(x - 1j * epsd, *args))
            grad[i] = 0.5 * grad_r + 0.5j * grad_i
        else:
            # grad_i = 0.0
            grad[i] = grad_r

        assert not np.isnan(grad[i])
        grad[i] /= eps
        epsd = np.roll(epsd, 1)
    return grad


def expect_exact(x, unravel, vstate, H_dense):
    """
    Exact expectation value of the operator Ô
    """
    vstate.parameters = unravel(x)
    rho = vstate.to_matrix(normalize=True)
    expval = jnp.real(jnp.trace(jnp.dot(H_dense, rho)))
    return expval


def entropy_exact(x, unravel, vstate):
    """
    Exact entropy of the variational state
    """
    vstate.parameters = unravel(x)
    rho = vstate.to_matrix(normalize=True)
    extropy = -jnp.log(jnp.real(jnp.trace(jnp.dot(rho, rho))))
    return extropy


def free_energy_exact(x, unravel, vstate, H_dense, beta):
    """
    Exact free energy of the variational state
    """
    vstate.parameters = unravel(x)
    rho = vstate.to_matrix(normalize=True)
    energy = np.real(jnp.trace(jnp.dot(H_dense, rho)))
    purity = np.real(jnp.trace(jnp.dot(rho, rho)))
    entropy = -np.log(purity)
    free_energy = beta * energy - entropy
    return free_energy


def finite_energy_exact(x, unravel, vstate, H_dense, E, lamda):
    """
    Exact finite energy of the variational state
    """
    vstate.parameters = unravel(x)
    rho = vstate.to_matrix(normalize=True)
    energy = np.real(jnp.trace(jnp.dot(H_dense, rho)))
    purity = np.real(jnp.trace(jnp.dot(rho, rho)))
    entropy = -np.log(purity)
    finite_energy = (lamda**2) / 2 * (energy - E) ** 2 - entropy
    return finite_energy


## Exact calculations


def expect_exact_vstate(vstate, H_dense):
    """
    Compute the exact expectation value of the operator Ô
    """
    rho = vstate.to_matrix(normalize=True)
    expval = jnp.real(jnp.trace(jnp.dot(H_dense, rho)))
    return expval


def entropy_exact_vstate(vstate):
    """
    Compute the exact entropy of the variational state
    """
    rho = vstate.to_matrix(normalize=True)
    purity = np.real(jnp.trace(jnp.dot(rho, rho)))
    entropy = -np.log(purity)
    return entropy, purity


def free_energy_exact_vstate(vstate, H_dense, invT):
    """
    Compute the exact free energy of the variational state
    """
    rho = vstate.to_matrix(normalize=True)
    purity = np.real(jnp.trace(jnp.dot(rho, rho)))
    entropy = -np.log(purity)
    expval = jnp.trace(jnp.dot(H_dense, rho))
    free_energy = np.real(invT * expval - entropy)
    return free_energy


def finite_energy_exact_vstate(vstate, H_dense, E, lamda):
    """
    Compute the exact finite energy of the variational state
    """
    rho = vstate.to_matrix(normalize=True)
    purity = np.real(jnp.trace(jnp.dot(rho, rho)))
    entropy = -np.log(purity)
    expval = jnp.trace(jnp.dot(H_dense, rho))
    finite_energy = np.real((lamda**2) / 2 * (expval - E) ** 2 - entropy)
    return finite_energy
