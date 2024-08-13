from collections.abc import Callable
from functools import partial

from netket.utils.types import PyTree, Array

import jax
from jax import numpy as jnp

import netket as nk
import netket.jax as nkjax

from netket.stats import Stats

# is the mpi_statistics function needed?
# from netket.stats import statistics as mpi_statistics

from .state import MCMixedState
from .state import entropy, purity


@entropy.dispatch
def entropy_chunked(
    vstate: MCMixedState,
    chunk_size: int,
    *args,
    **kwargs,
) -> tuple[Stats, Stats]:
    # print("chunked with chunk_size = ", chunk_size)

    purity_stats = _purity_chunked(
        purity_value_kernel_chunked,
        chunk_size,
        vstate._apply_fun,
        vstate._diagonal._apply_fun,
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


@purity.dispatch
def purity_chunked(
    vstate: MCMixedState,
    chunk_size: int,
    *args,
    **kwargs,
) -> Stats:
    return _purity_chunked(
        purity_value_kernel_chunked,
        chunk_size,
        vstate._apply_fun,
        vstate._diagonal._apply_fun,
        vstate.parameters,
        vstate.diagonal.samples,
    )


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _purity_chunked(
    purity_value_kernel: Callable,
    chunk_size: int,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    parameters: PyTree,
    σ0: jnp.ndarray,
) -> Stats:
    # Define rho function
    rho = lambda w, σ: model_apply_fun({"params": w}, σ)
    rho_diag = lambda w, σ: model_apply_fun_diag({"params": w}, σ)

    # Reshape σ0 if necessary
    σ0_shape = σ0.shape
    if jnp.ndim(σ0) != 2:
        σ0 = σ0.reshape((-1, σ0_shape[-1]))

    σs, σps = jax.numpy.split(σ0, 2, axis=-2)

    purity_chunked = purity_value_kernel(rho, rho_diag, parameters, σs, σps, chunk_size)

    # Compute the statistics of the purity
    purity_chunked_stats = nk.stats.statistics(purity_chunked)
    return purity_chunked_stats


def purity_value_kernel_chunked(
    rho: Callable,
    rho_diag: Callable,
    pars: PyTree,
    σs: Array,
    σps: Array,
    chunk_size: int,
):
    def gamma_chunked(logrho: Callable, logrho_diag: Callable, pars: PyTree, σ: Array, σps: Array):
        # Stack σ and σps along the last dimension
        σ_σps = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σps, σ)
        # Compute rho values
        log_ρσ_σps = logrho(pars, σ_σps)
        log_ρσps_σ = jnp.conj(log_ρσ_σps)
        log_ρσ_σ = logrho_diag(pars, σ)
        log_ρσps_σps = logrho_diag(pars, σps)

        # value = jnp.mean((ρσps_σ / ρσ_σ) * (ρσ_σps / ρσps_σps))
        # value = jnp.mean(jnp.abs(ρσ_σps)**2 / ρσ_σ / ρσps_σps)

        value = jnp.mean(jnp.real(jnp.exp(log_ρσps_σ - log_ρσ_σ) * jnp.exp(log_ρσ_σps - log_ρσps_σps)))
        return value

    purity_chunked = nkjax.vmap_chunked(
        partial(gamma_chunked, rho, rho_diag, pars),
        in_axes=(0, None),
        chunk_size=chunk_size,
    )(σs, σps)

    return purity_chunked
