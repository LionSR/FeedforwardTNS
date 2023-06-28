"""
This module implements some common kernels used by MCState and MCMixedState.
"""

from typing import Callable, Optional
from functools import partial

import jax
import jax.numpy as jnp

from netket.utils.types import PyTree, Array
import netket.jax as nkjax
from netket.operator import DiscreteJaxOperator

from netket.vqs.mc.kernels import batch_discrete_kernel


@batch_discrete_kernel
def local_value_kernel(psi: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    local_value kernel for MCState and generic operators
    """
    σp, mel = args
    return jnp.sum(mel * psi(pars, σp) / psi(pars, σ))

def local_value_kernel_jax(
    logpsi: Callable, pars: PyTree, σ: Array, O: DiscreteJaxOperator
):
    """
    local_value kernel for MCState for jax-compatible operators
    """
    σp, mel = O.get_conn_padded(σ)
    logpsi_σ = logpsi(pars, σ)
    logpsi_σp = logpsi(pars, σp)
    return jnp.sum(mel * jnp.exp(logpsi_σp - jnp.expand_dims(logpsi_σ, -1)), axis=-1)


def local_value_squared_kernel(psi: Callable, pars: PyTree, σ: Array, args: PyTree):
    """
    local_value kernel for MCState and Squared (generic) operators
    """
    return jnp.abs(local_value_kernel(psi, pars, σ, args)) ** 2


## Chunked versions of those kernels are defined below.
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

def local_value_kernel_jax_chunked(
    logpsi: Callable,
    pars: PyTree,
    σ: Array,
    O: DiscreteJaxOperator,
    *,
    chunk_size: Optional[int] = None,
):
    """
    local_value kernel for MCState and jaxcoompatible operators
    """
    local_value_kernel = lambda s: local_value_kernel_jax(logpsi, pars, s, O)

    local_value_chunked = nkjax.vmap_chunked(
        local_value_kernel, in_axes=0, chunk_size=chunk_size
    )

    return local_value_chunked(σ)


def local_value_squared_kernel_chunked(
    psi: Callable,
    pars: PyTree,
    σ: Array,
    args: PyTree,
    *,
    chunk_size: Optional[int] = None,
):
    """
    local_value kernel for MCState and Squared (generic) operators
    """
    return jnp.abs(local_value_kernel_chunked(psi, pars, σ, args, chunk_size=chunk_size)) ** 2
