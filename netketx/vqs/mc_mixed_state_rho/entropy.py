from collections.abc import Callable
from functools import partial

import netket as nk
from netket.utils.types import PyTree, Array

import jax
from jax import numpy as jnp
from jax import vmap

from netket.stats import Stats

# Is the mpi_statistics function needed?
# from netket.stats import statistics as mpi_statistics

from .state import MCMixedStateRho
from .state import entropy, purity


# Calculate entropy without chunking
@entropy.dispatch
def entropy_chunking_unspecified(
    vstate: MCMixedStateRho,
    chunk_size: None,
) -> tuple[Stats, Stats]:
    purity_stats = _purity_chunking_unspecified(
        purity_value_kernel,
        vstate._apply_fun,
        vstate.parameters,
        vstate.diagonal.samples,
    )
    purity_mean = purity_stats.mean
    entropy_stats = nk.stats.Stats(
        -jnp.log(purity_mean),
        purity_stats.error_of_mean / purity_mean,
        purity_stats.variance / purity_mean,
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )
    return entropy_stats, purity_stats


# Calculate purity without chunking
@purity.dispatch
def purity_chunking_unspecified(
    vstate: MCMixedStateRho,
    chunk_size: None,
) -> Stats:
    return _purity_chunking_unspecified(
        purity_value_kernel,
        vstate._apply_fun,
        vstate.parameters,
        vstate.diagonal.samples,
    )


@partial(jax.jit, static_argnums=(0, 1))
def _purity_chunking_unspecified(
    purity_value_kernel: Callable,
    model_apply_fun: Callable,
    parameters: PyTree,
    σ0: jnp.ndarray,
) -> Stats:
    # Define rho function
    rho = lambda w, σ: model_apply_fun({"params": w}, σ)

    # Reshape σ0 if necessary
    σ0_shape = σ0.shape
    if jnp.ndim(σ0) != 2:
        σ0 = σ0.reshape((-1, σ0_shape[-1]))

    σ, σp = jax.numpy.split(σ0, 2, axis=-2)

    purity = purity_value_kernel(rho, parameters, σ, σp)

    purity_stats = nk.stats.statistics(purity)
    return purity_stats


def purity_value_kernel(
    rho: Callable,
    pars: PyTree,
    σ: Array,
    σp: Array,
):
    def Gamma(rho: Callable, pars: PyTree, x: Array, y: Array):
        σ_σp = rho(pars, jnp.hstack((x, y)))
        σp_σ = jnp.conj(σ_σp)
        σ_σ = rho(pars, jnp.hstack((x, x)))
        σp_σp = rho(pars, jnp.hstack((y, y)))
        # return (σp_σ / σ_σ) * (σ_σp / σp_σp)
        return jnp.real((σp_σ / σ_σ) * (σ_σp / σp_σp))

    f = lambda x, y: Gamma(rho, pars, x, y)
    mp = vmap(vmap(f, (None, 0)), (0, None))
    return mp(σ, σp)
