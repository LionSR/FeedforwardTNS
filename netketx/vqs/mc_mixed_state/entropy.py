from collections.abc import Callable
from functools import partial

import netket as nk
from netket.utils.types import PyTree, Array

import jax
from jax import numpy as jnp
from jax import vmap

from netket.stats import Stats

# is the mpi_statistics function needed?
# from netket.stats import statistics as mpi_statistics

from .state import MCMixedState
from .state import entropy, purity


# Dispatching the entropy function to calculate entropy without chunking
@entropy.dispatch
def entropy_chunking_unspecified(
    vstate: MCMixedState,
    chunk_size: None,
) -> tuple[Stats, Stats]:
    # Calculate purity statistics
    purity_stats = _purity_chunking_unspecified(
        purity_value_kernel,
        vstate._apply_fun,
        vstate.parameters,
        vstate.diagonal.samples,
    )
    purity_mean = purity_stats.mean
    # Calculate entropy statistics
    entropy_stats = nk.stats.Stats(
        -jnp.log(purity_mean),
        purity_stats.error_of_mean / purity_mean,
        purity_stats.variance / purity_mean,
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )
    return entropy_stats, purity_stats


# Dispatching the purity function to calculate purity without chunking
@purity.dispatch
def purity_chunking_unspecified(
    vstate: MCMixedState,
    chunk_size: None,
) -> Stats:
    return _purity_chunking_unspecified(
        purity_value_kernel,
        vstate._apply_fun,
        vstate.parameters,
        vstate.diagonal.samples,
    )


# Function to calculate purity without chunking
# Note: This function is compiled just once and reused in every iteration
@partial(jax.jit, static_argnums=(0, 1))
def _purity_chunking_unspecified(
    purity_value_kernel: Callable,
    model_apply_fun: Callable,
    parameters: PyTree,
    σ0: jnp.ndarray,
) -> Stats:
    # Function to calculate logrho
    logrho = lambda w, σ: model_apply_fun({"params": w}, σ)

    σ0_shape = σ0.shape
    if jnp.ndim(σ0) != 2:
        σ0 = σ0.reshape((-1, σ0_shape[-1]))

    σ, σp = jax.numpy.split(σ0, 2, axis=-2)

    # Calculate purity
    purity = purity_value_kernel(logrho, parameters, σ, σp)

    # Calculate purity statistics
    purity_stats = nk.stats.statistics(purity)
    return purity_stats


# Function to calculate purity value kernel
def purity_value_kernel(
    logrho: Callable,
    pars: PyTree,
    σ: Array,
    σp: Array,
):
    # Function to calculate gamma
    def gamma(logrho: Callable, pars: PyTree, x: Array, y: Array):
        log_ρσ_σp = logrho(pars, jnp.hstack((x, y)))
        log_ρσp_σ = jnp.conj(log_ρσ_σp)
        log_ρσ_σ = logrho(pars, jnp.hstack((x, x)))
        log_ρσp_σp = logrho(pars, jnp.hstack((y, y)))
        # return jnp.exp(jnp.real(log_ρσp_σ + log_ρσ_σp - log_ρσ_σ - log_ρσp_σp))
        return jnp.real(jnp.exp(log_ρσp_σ + log_ρσ_σp - log_ρσ_σ - log_ρσp_σp))

    # Function to map gamma over σ and σp
    f = lambda x, y: gamma(logrho, pars, x, y)
    mp = vmap(vmap(f, (None, 0)), (0, None))
    return mp(σ, σp)
