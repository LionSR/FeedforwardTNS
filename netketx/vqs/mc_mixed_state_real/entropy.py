from typing import Callable, Tuple
from functools import partial

import netket as nk
from netket.utils.types import PyTree, Array

import jax
from jax import numpy as jnp
from jax import vmap

from netket.stats import Stats, statistics as mpi_statistics

from .state import MCMixedStateReal
from .state import entropy_sample, purity_sample

# Calculate entropy without chunking
@entropy_sample.dispatch
def entropy_sample_nochunking(
    vstate: MCMixedStateReal,
    chunk_size: None,
) -> Tuple[Stats, Stats]:
    purity_stats = _purity_nochunking(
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
@purity_sample.dispatch
def purity_sample_nochunking(
    vstate: MCMixedStateReal,
    chunk_size: None,
) -> Stats:
    return _purity_nochunking(
        purity_value_kernel,
        vstate._apply_fun,
        vstate.parameters,
        vstate.diagonal.samples,
    )

# Calculate purity without chunking, with JIT compilation
@partial(jax.jit, static_argnums=(0, 1))
def _purity_nochunking(
    purity_value_kernel: Callable,
    model_apply_fun: Callable,
    parameters: PyTree,
    σ0: jnp.ndarray,
) -> Stats:
    psi = lambda w, σ: model_apply_fun({"params": w}, σ)

    σ0_shape = σ0.shape
    if jnp.ndim(σ0) != 2:
        σ0 = σ0.reshape((-1, σ0_shape[-1]))

    σ, σp = jax.numpy.split(σ0, 2, axis=-2)

    purity = purity_value_kernel(psi, parameters, σ, σp)

    purity_stats = nk.stats.statistics(purity)
    return purity_stats

# Calculate the purity value
def purity_value_kernel(
    rho: Callable,
    pars: PyTree,
    σ: Array,
    σp: Array,
):
    def gamma(rho: Callable, pars: PyTree, x: Array, y: Array):
        σ_σp = rho(pars, jnp.hstack((x, y)))
        σp_σ = jnp.conj(σ_σp)
        σ_σ = rho(pars, jnp.hstack((x, x)))
        σp_σp = rho(pars, jnp.hstack((y, y)))
        return (σp_σ / σ_σ) * (σ_σp / σp_σp)

    f = lambda x, y: gamma(rho, pars, x, y)
    mp = vmap(vmap(f, (None, 0)), (0, None))
    return mp(σ, σp)
