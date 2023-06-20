from typing import Callable, Optional
from functools import partial

import jax
import jax.numpy as jnp

from netket.utils.types import PyTree, Array
import netket.jax as nkjax


def local_values_op_op_cost(psi: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return mel * (psi(pars, σ_σp) / psi(pars, σ_σ))
    # return mel * psi(pars, σ_σp) / psi(pars, σ_σ)


## Chunked versions of those kernels are defined below.
def local_values_kernel_chunked(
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
        σp = jnp.reshape(σp, (σ.shape[0], -1, σ.shape[-1]))
        mels = jnp.reshape(mels, σp.shape[:-1])

    psi_chunked = nkjax.vmap_chunked(partial(psi, pars), in_axes=0, chunk_size=chunk_size)
    N = σ.shape[-1]

    psi_σ = psi_chunked(σ.reshape((-1, N))).reshape(σ.shape[:-1] + (1,))
    psi_σp = psi_chunked(σp.reshape((-1, N))).reshape(σp.shape[:-1])

    return mels * (psi_σp / psi_σ)


def local_values_op_op_cost_chunked(
    psi: Callable,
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

    return local_values_kernel_chunked(psi, pars, σ_σ, (σ_σp, mels), chunk_size=chunk_size)
