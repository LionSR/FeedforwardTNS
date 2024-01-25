from typing import Callable, Optional
from functools import partial

import jax
import jax.numpy as jnp

from netket.utils.types import PyTree, Array
import netket.jax as nkjax
from netket.operator import DiscreteJaxOperator
from netket.vqs.mc.kernels import batch_discrete_kernel


@batch_discrete_kernel
def local_value_op_op_cost_batch(logrho: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σp, mel = args

    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return jnp.sum(mel * jnp.exp(logrho(pars, σ_σp) - logrho(pars, σ_σ)))


def local_value_op_op_cost(logrho: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σp, mel = args

    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return jnp.sum(mel * jnp.exp(logrho(pars, σ_σp) - logrho(pars, σ_σ)))


def local_value_op_op_cost_jax(logrho: Callable, pars: PyTree, σ: Array, O: DiscreteJaxOperator):
    """
    Compute the local value for MCMixedState and generic operators.
    """
    σp, mels = O.get_conn_padded(σ)

    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None))(σp, σ)
    σ_σp = jnp.swapaxes(σ_σp, 0, 1)
    σ_σ = jnp.hstack((σ, σ))

    logrho_σ_σ = logrho(pars, σ_σ)
    logrho_σ_σp = logrho(pars, σ_σp.reshape(-1, σ_σp.shape[-1])).reshape(σ_σp.shape[:-1])

    return jnp.sum(mels * jnp.exp(logrho_σ_σp - jnp.expand_dims(logrho_σ_σ, -1)), axis=-1)


def batch_discrete_op_op_kernel(kernel):
    """
    Batch a kernel that only works with 1 sample so that it works with a
    batch of samples.

    Works only for discrete-kernels who take two args as inputs
    """

    def vmapped_kernel(logrho, pars, σ, ρσ_σ, args):
        """
        local_value kernel for MCState and generic operators
        """
        σp, mels = args

        if jnp.ndim(σp) != 3:
            σp = σp.reshape((σ.shape[0], -1, σ.shape[-1]))
            mels = mels.reshape(σp.shape[:-1])

        vkernel = jax.vmap(kernel, in_axes=(None, None, 0, 0, (0, 0)), out_axes=0)
        return vkernel(logrho, pars, σ, ρσ_σ, (σp, mels))

    return vmapped_kernel


def local_value_and_grad_op_op_cost(logrho: Callable, pars: PyTree, σ: Array, log_ρσ_σ: Array, args: PyTree):
    """
    Compute the local gradient value for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)

    log_ρσ_σp, vjp_fun, *new_model_state = nkjax.vjp(
        logrho,
        pars,
        σ_σp,
        conjugate=True,
        has_aux=False,
    )
    O_locs = mel * jnp.exp(log_ρσ_σp - log_ρσ_σ)

    der_loc_vals = vjp_fun(O_locs)[0]
    O_loc = jnp.sum(O_locs)
    return O_loc, der_loc_vals


@batch_discrete_op_op_kernel
def local_value_and_grad_op_op_cost_batch(logrho: Callable, pars: PyTree, σ: Array, log_ρσ_σ: Array, args: PyTree):
    """
    Compute the local gradient value for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)

    log_ρσ_σp, vjp_fun, *new_model_state = nkjax.vjp(
        logrho,
        pars,
        σ_σp,
        conjugate=True,
        has_aux=False,
    )
    O_locs = mel * jnp.exp(log_ρσ_σp - log_ρσ_σ)

    der_loc_vals = vjp_fun(O_locs)[0]
    O_loc = jnp.sum(O_locs)
    return O_loc, der_loc_vals


# local_values
def local_values_op_op_cost(logrho: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σp, mel = args
    # print("σ.shape=", σ.shape, "σp.shape=", σp.shape, "mel.shape=", mel.shape)
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))

    return mel * jnp.exp(logrho(pars, σ_σp) - logrho(pars, σ_σ))


# Chunked versions of those kernels are defined below.


def local_values_kernel_chunked(
    logrho: Callable,
    pars: PyTree,
    σ: Array,
    args: PyTree,
    *,
    chunk_size: Optional[int] = None,
):
    """
    local_value kernel for MCState and generic operators
    """
    σp, mels = args

    if jnp.ndim(σp) != 3:
        σp = jnp.reshape(σp, (σ.shape[0], -1, σ.shape[-1]))
        mels = jnp.reshape(mels, σp.shape[:-1])

    logrho_chunked = nkjax.vmap_chunked(partial(logrho, pars), in_axes=0, chunk_size=chunk_size)
    N = σ.shape[-1]

    logrho_σ = logrho_chunked(σ.reshape((-1, N))).reshape(σ.shape[:-1] + (1,))
    logrho_σp = logrho_chunked(σp.reshape((-1, N))).reshape(σp.shape[:-1])

    return mels * jnp.exp(logrho_σp - logrho_σ)


def local_values_op_op_cost_chunked(
    logrho: Callable,
    pars: PyTree,
    σ: Array,
    args: PyTree,
    *,
    chunk_size: Optional[int] = None,
):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σp, mels = args
    # print("σ.shape=", σ.shape, "σp.shape=", σp.shape, "mels.shape=", mels.shape)
    if jnp.ndim(σp) != 3:
        σp = jnp.reshape(σp, (σ.shape[0], -1, σ.shape[-1]))
        mels = jnp.reshape(mels, σp.shape[:-1])

    σ_σp = jax.vmap(
        lambda σpi, σi: jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σpi, σi),
        in_axes=(0, 0),
        out_axes=0,
    )(σp, σ)
    σ_σ = jax.vmap(lambda σi: jnp.hstack((σi, σi)), in_axes=0)(σ)

    return local_values_kernel_chunked(logrho, pars, σ_σ, (σ_σp, mels), chunk_size=chunk_size)
