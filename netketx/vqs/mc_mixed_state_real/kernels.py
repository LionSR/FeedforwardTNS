from typing import Callable, Optional
from functools import partial

import jax
import jax.numpy as jnp

from netket.utils.types import PyTree, Array
import netket.jax as nkjax
import netketx.jax as nkjax_real


def local_value_op_op_cost(rho: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    Compute the local value for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return jnp.sum(mel * (rho(pars, σ_σp) / rho(pars, σ_σ)))


def local_values_op_op_cost(rho: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    Compute the local values for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return mel * (rho(pars, σ_σp) / rho(pars, σ_σ))


def local_grad_value_op_op_cost(rho: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    Compute the local gradient value for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    O_loc = mel / rho(pars, σ_σ)

    _, vjp_fun_vals, *new_model_state = nkjax.vjp(
        rho,
        pars,
        σ_σp,
        conjugate=True,
        has_aux=False,
    )
    der_loc_vals = vjp_fun_vals(O_loc)[0]
    return der_loc_vals


# Chunked versions of the above kernels are defined below.
def local_values_kernel_chunked(
    psi: Callable,
    pars: PyTree,
    σ: Array,
    args: PyTree,
    *,
    chunk_size: Optional[int] = None,
):
    """
    Compute the local values for MCState and generic operators in chunks.
    """
    σp, mels = args

    if jnp.ndim(σp) != 3:
        σp = jnp.reshape(σp, (σ.shape[0], -1, σ.shape[-1]))
        mels = jnp.reshape(mels, σp.shape[:-1])

    psi_chunked = nkjax.vmap_chunked(partial(psi, pars), in_axes=0, chunk_size=chunk_size)
    N = σ.shape[-1]

    psi_σ = psi_chunked(σ.reshape((-1, N))).reshape(σ.shape[:-1] + (1,))
    psi_σp = psi_chunked(σp.reshape((-1, N))).reshape(σp.shape[:-1])

    return mels * (psi_σp / psi_σ)


def local_values_op_op_cost_chunked(
    rho: Callable,
    pars: PyTree,
    σ: Array,
    args: PyTree,
    *,
    chunk_size: Optional[int] = None,
):
    """
    Compute the local values for MCMixedState and generic operators in chunks.
    """
    σp, mels = args
    if jnp.ndim(σp) != 3:
        σp = jnp.reshape(σp, (σ.shape[0], -1, σ.shape[-1]))
        mels = jnp.reshape(mels, σp.shape[:-1])

    σ_σp = jax.vmap(
        lambda σpi, σi: jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σpi, σi),
        in_axes=(0, 0),
        out_axes=0,
    )(σp, σ)
    σ_σ = jax.vmap(lambda σi: jnp.hstack((σi, σi)), in_axes=0)(σ)

    return local_values_kernel_chunked(rho, pars, σ_σ, (σ_σp, mels), chunk_size=chunk_size)

# the following two functions are wrong and should be fixed
def local_value_op_op_cost_chunked(
    rho: Callable,
    pars: PyTree,
    σ: Array,
    args: PyTree,
    *,
    chunk_size: Optional[int] = None,
):
    """
    Compute the local value for MCMixedState and generic operators in chunks.
    """
    σp, mel = args
    if jnp.ndim(σp) != 3:
        σp = jnp.reshape(σp, (σ.shape[0], -1, σ.shape[-1]))
        mel = jnp.reshape(mel, σp.shape[:-1])

    σ_σp = jax.vmap(
        lambda σpi, σi: jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σpi, σi),
        in_axes=(0, 0),
        out_axes=0,
    )(σp, σ)
    σ_σ = jax.vmap(lambda σi: jnp.hstack((σi, σi)), in_axes=0)(σ)

    return jnp.sum(local_values_kernel_chunked(rho, pars, σ_σ, (σ_σp, mel), chunk_size=chunk_size))

def local_grad_value_op_op_cost_chunked(
    rho: Callable,
    pars: PyTree,
    σ: Array,
    args: PyTree,
    *,
    chunk_size: Optional[int] = None,
):
    """
    Compute the local gradient value for MCMixedState and generic operators in chunks.
    """
    σp, mel = args
    if jnp.ndim(σp) != 3:
        σp = jnp.reshape(σp, (σ.shape[0], -1, σ.shape[-1]))
        mel = jnp.reshape(mel, σp.shape[:-1])

    σ_σp = jax.vmap(
        lambda σpi, σi: jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σpi, σi),
        in_axes=(0, 0),
        out_axes=0,
    )(σp, σ)
    σ_σ = jax.vmap(lambda σi: jnp.hstack((σi, σi)), in_axes=0)(σ)

    O_loc = mel / rho(pars, σ_σ)

    _, vjp_fun_vals, *new_model_state = nkjax.vjp(
        rho,
        pars,
        σ_σp,
        conjugate=True,
        has_aux=False,
    )
    der_loc_vals = vjp_fun_vals(O_loc)[0]
    return der_loc_vals
    