"""Raw purity uses all cross pairs of two halves, not matched replica pairs."""

from functools import partial

import jax
import jax.numpy as jnp
import netket as nk

from ..mc_mixed_state.state import entropy, purity
from .state import MCMixedStateRho


@entropy.dispatch
def _entropy(state: MCMixedStateRho, chunk_size: int | None):
    stats = purity(state, chunk_size)
    mean = stats.mean
    return nk.stats.Stats(
        -jnp.log(mean),
        stats.error_of_mean / mean,
        stats.variance / mean,
        stats.tau_corr,
        stats.R_hat,
    ), stats


@purity.dispatch
def _purity(state: MCMixedStateRho, chunk_size: int | None):
    return _cross_pairs(
        state._apply_fun, state.variables, state.diagonal.samples, chunk_size
    )


@partial(jax.jit, static_argnames=("apply", "chunk_size"))
def _cross_pairs(apply, variables, samples, chunk_size):
    left, right = jnp.split(samples.reshape(-1, samples.shape[-1]), 2)

    def row(variables, x, right):
        def rho(x, y):
            return apply(variables, jnp.concatenate((x, y), axis=-1))

        xy = rho(jnp.broadcast_to(x, right.shape), right)
        ratios = ((xy.conj() / rho(x, x)) * (xy / rho(right, right))).real
        # Preserve the legacy statistics: chunked rows are reduced in place.
        return ratios if chunk_size is None else ratios.mean()

    values = nk.jax.vmap_chunked(row, in_axes=(None, 0, None), chunk_size=chunk_size)(
        variables, left, right
    )
    return nk.stats.statistics(values)
