from typing import Callable, Tuple
from functools import partial

import netket as nk
from netket.utils.types import PyTree, Array

import jax
from jax import numpy as jnp
from jax import vmap

from netket.stats import Stats, statistics as mpi_statistics

# from netket.stats import mean
# from netket.vqs import MCMixedState
from .state import MCMixedState
from .state import entropy_sample, purity_sample


@entropy_sample.dispatch
def entropy_sample_nochunking(
    vstate: MCMixedState, 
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

@purity_sample.dispatch
def purity_sample_nochunking(
    vstate: MCMixedState,
    chunk_size: None,
) -> Stats:
    return _purity_nochunking(
        purity_value_kernel,
        vstate._apply_fun,
        vstate.parameters,
        vstate.diagonal.samples,
    )


# Does it re-compiling for every iteration?
@partial(jax.jit, static_argnums=(0, 1))
def _purity_nochunking(
    purity_value_kernel: Callable,
    model_apply_fun: Callable,
    parameters: PyTree,
    σ0: jnp.ndarray,
) -> Stats:
    def logpsi(w, σ):
        return model_apply_fun({"params": w}, σ)

    σ0_shape = σ0.shape
    if jnp.ndim(σ0) != 2:
        σ0 = σ0.reshape((-1, σ0_shape[-1]))

    σ, σp = jax.numpy.split(σ0, 2, axis=-2)

    purity = purity_value_kernel(logpsi, parameters, σ, σp)

    purity_stats = nk.stats.statistics(purity)
    return purity_stats


def purity_value_kernel(
    logpsi: Callable,
    pars: PyTree,
    σ: Array,
    σp: Array,
):
    def gamma(logpsi: Callable, pars: PyTree, x: Array, y: Array):
        logσ_σp = logpsi(pars, jnp.hstack((x, y)))
        logσp_σ = jnp.conj(logσ_σp)
        logσ_σ = logpsi(pars, jnp.hstack((x, x)))
        logσp_σp = logpsi(pars, jnp.hstack((y, y)))
        return jnp.exp(jnp.real(logσp_σ + logσ_σp - logσ_σ - logσp_σp))

    f = lambda x, y: gamma(logpsi, pars, x, y)
    mp = vmap(vmap(f, (None, 0)), (0, None))
    return mp(σ, σp)
