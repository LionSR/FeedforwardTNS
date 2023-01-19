from typing import Callable, Optional
from functools import partial

import jax
import jax.numpy as jnp

from netket.utils.types import PyTree, Array
import netket.jax as nkjax

# from netket.vqs.mc import batch_discrete_kernel

def local_values_op_op_cost(logpsi: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σp, mel = args
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return mel * jnp.exp(logpsi(pars, σ_σp) - logpsi(pars, σ_σ))


# def local_values_op_op_cost(logpsi: Callable, pars: PyTree, σ: Array, σp, mel):
#     """
#     local_value kernel for MCMixedState and generic operators
#     """
#     σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
#     σ_σ = jnp.hstack((σ, σ))
#     return mel * jnp.exp(logpsi(pars, σ_σp) - logpsi(pars, σ_σ))


## Chunked versions of those kernels are defined below.

# def local_value_kernel_chunked(
#     logpsi: Callable,
#     pars: PyTree,
#     σ: Array,
#     args: PyTree,
#     *,
#     chunk_size: Optional[int] = None,
# ):
#     """
#     local_value kernel for MCState and generic operators
#     """
#     σp, mels = args

#     if jnp.ndim(σp) != 3:
#         σp = σp.reshape((σ.shape[0], -1, σ.shape[-1]))
#         mels = mels.reshape(σp.shape[:-1])

#     logpsi_chunked = nkjax.vmap_chunked(
#         partial(logpsi, pars), in_axes=0, chunk_size=chunk_size
#     )
#     N = σ.shape[-1]

#     logpsi_σ = logpsi_chunked(σ.reshape((-1, N))).reshape(σ.shape[:-1] + (1,))
#     logpsi_σp = logpsi_chunked(σp.reshape((-1, N))).reshape(σp.shape[:-1])

#     return mels * jnp.exp(logpsi_σp - logpsi_σ)

# def local_value_op_op_cost_chunked(
#     logpsi: Callable,
#     pars: PyTree,
#     σ: Array,
#     args: PyTree,
#     *,
#     chunk_size: Optional[int] = None,
# ):
#     """
#     local_value kernel for MCMixedState and generic operators
#     """
#     σp, mels = args

#     if jnp.ndim(σp) != 3:
#         σp = σp.reshape((σ.shape[0], -1, σ.shape[-1]))
#         mels = mels.reshape(σp.shape[:-1])

#     σ_σp = jax.vmap(
#         lambda σpi, σi: jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(
#             σpi, σi
#         ),
#         in_axes=(0, 0),
#         out_axes=0,
#     )(σp, σ)
#     σ_σ = jax.vmap(lambda σi: jnp.hstack((σi, σi)), in_axes=0)(σ)

#     return local_value_kernel_chunked(
#         logpsi, pars, σ_σ, (σ_σp, mels), chunk_size=chunk_size
#     )