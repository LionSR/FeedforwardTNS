from typing import Callable, Optional
from functools import partial

import jax
import jax.numpy as jnp

from netket.utils.types import PyTree, Array
import netket.jax as nkjax
import netketx.jax as nkjax_real

from netket.vqs.mc.kernels import batch_discrete_kernel


def batch_discrete_kernel2(kernel):
    """
    Batch a kernel that only works with 1 sample so that it works with a
    batch of samples.

    Works only for discrete-kernels who take two args as inputs
    """

    def vmapped_kernel(logpsi, pars, σ, ρσ_σ, args):
        """
        local_value kernel for MCState and generic operators
        """
        σp, mels = args

        if jnp.ndim(σp) != 3:
            σp = σp.reshape((σ.shape[0], -1, σ.shape[-1]))
            mels = mels.reshape(σp.shape[:-1])

        vkernel = jax.vmap(kernel, in_axes=(None, None, 0, 0, (0, 0)), out_axes=0)
        return vkernel(logpsi, pars, σ, ρσ_σ, (σp, mels))

    return vmapped_kernel


@batch_discrete_kernel
def local_value_op_op_cost_batch(rho: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    Compute the local value for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return jnp.sum(mel * (rho(pars, σ_σp) / rho(pars, σ_σ)))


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
    O_locs = mel / rho(pars, σ_σ)

    _, vjp_fun, *new_model_state = nkjax.vjp(
        rho,
        pars,
        σ_σp,
        conjugate=True,
        has_aux=False,
    )
    der_loc_vals = vjp_fun(O_locs)[0]
    return der_loc_vals


def local_value_and_grad_op_op_cost(rho: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    Compute the local gradient value for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))

    ρσ_σ = rho(pars, σ_σ)
    O_locs = mel / ρσ_σ

    ρσ_σp, vjp_fun, *new_model_state = nkjax.vjp(
        rho,
        pars,
        σ_σp,
        conjugate=True,
        has_aux=False,
    )
    der_loc_vals = vjp_fun(O_locs)[0]
    O_loc = jnp.sum(mel * (ρσ_σp / ρσ_σ))
    return O_loc, der_loc_vals


def local_value_and_grad_op_op_cost2(rho: Callable, pars: PyTree, σ: Array, ρσ_σ: Array, args: PyTree):
    """
    Compute the local gradient value for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    O_locs = mel / ρσ_σ

    ρσ_σp, vjp_fun, *new_model_state = nkjax.vjp(
        rho,
        pars,
        σ_σp,
        conjugate=True,
        has_aux=False,
    )
    der_loc_vals = vjp_fun(O_locs)[0]
    O_loc = jnp.sum(mel * (ρσ_σp / ρσ_σ))
    return O_loc, der_loc_vals


@batch_discrete_kernel2
def local_value_and_grad_op_op_cost2_batch(rho: Callable, pars: PyTree, σ: Array, ρσ_σ: Array, args: PyTree):
    """
    Compute the local gradient value for MCMixedState and generic operators.
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    O_locs = mel / ρσ_σ

    ρσ_σp, vjp_fun, *new_model_state = nkjax.vjp(
        rho,
        pars,
        σ_σp,
        conjugate=True,
        has_aux=False,
    )
    der_loc_vals = vjp_fun(O_locs)[0]
    O_loc = jnp.sum(mel * (ρσ_σp / ρσ_σ))
    return O_loc, der_loc_vals


# Chunked versions of the above kernels are defined below.
def local_value_kernel_chunked(
    psi: Callable,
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
        σp = σp.reshape((σ.shape[0], -1, σ.shape[-1]))
        mels = mels.reshape(σp.shape[:-1])

    psi_chunked = nkjax.vmap_chunked(partial(psi, pars), in_axes=0, chunk_size=chunk_size)
    N = σ.shape[-1]

    psi_σ = psi_chunked(σ.reshape((-1, N))).reshape(σ.shape[:-1] + (1,))
    psi_σp = psi_chunked(σp.reshape((-1, N))).reshape(σp.shape[:-1])

    return jnp.sum(mels * psi_σp / psi_σ, axis=-1)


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


# not used right now
def local_value_op_op_cost_chunked(
    rho: Callable,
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

    if jnp.ndim(σp) != 3:
        σp = σp.reshape((σ.shape[0], -1, σ.shape[-1]))
        mels = mels.reshape(σp.shape[:-1])

    σ_σp = jax.vmap(
        lambda σpi, σi: jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σpi, σi),
        in_axes=(0, 0),
        out_axes=0,
    )(σp, σ)
    σ_σ = jax.vmap(lambda σi: jnp.hstack((σi, σi)), in_axes=0)(σ)

    return local_value_kernel_chunked(rho, pars, σ_σ, (σ_σp, mels), chunk_size=chunk_size)


# not used right now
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


# the following function is wrong and should be fixed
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

    print("σp shape:", σp.shape)
    print("σ shape:", σ.shape)
    σ_σp = jax.vmap(
        lambda σpi, σi: jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σpi, σi),
        in_axes=(0, 0),
        out_axes=0,
    )(σp, σ)
    print("σ_σp shape:", σ_σp.shape)
    # optimizable?
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))  # added
    print("σ_σp shape:", σ_σp.shape)

    σ_σ = jax.vmap(lambda σi: jnp.hstack((σi, σi)), in_axes=0)(σ)
    rho_chunked = nkjax.vmap_chunked(partial(rho, pars), in_axes=0, chunk_size=chunk_size)
    N = σ.shape[-1]

    rho_σ = rho_chunked(σ_σ.reshape((-1, 2 * N))).reshape(σ_σ.shape[:-1] + (1,))
    print("rho_σ shape:", rho_σ.shape)
    O_locs = mel / rho_σ
    print("mel shape:", mel.shape)
    print("O_loc shape:", O_locs.shape)
    O_locs = O_locs.reshape(-1)  # added
    print("O_loc shape:", O_locs.shape)

    vjp_fun_chunked = nkjax.vjp_chunked(
        rho,
        pars,
        σ_σp,
        conjugate=True,
        chunk_size=chunk_size,
        chunk_argnums=1,
        nondiff_argnums=1,
    )

    der_loc_vals = vjp_fun_chunked(O_locs)[0]
    return der_loc_vals
