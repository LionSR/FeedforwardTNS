from typing import Callable, Optional
from functools import partial

import jax
import jax.numpy as jnp

from netket.utils.types import PyTree, Array
import netket.jax as nkjax

# from netket.vqs.mc import batch_discrete_kernel


def local_values_op_op_cost(logpsi: Callable, pars: PyTree, σ: Array, σp, mel):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return mel * jnp.exp(logpsi(pars, σ_σp) - logpsi(pars, σ_σ))


## Chunked versions of those kernels are defined below.
