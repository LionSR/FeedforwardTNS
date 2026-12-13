"""Optional thermal Rényi-2 measurements in nats. Not used by the VMC force."""

from functools import partial

import jax
import jax.numpy as jnp
import netket as nk

from .state import MCMixedState, entropy, purity


def _negative_log(mean):
    return -jnp.log(mean[0])


@partial(jax.jit, static_argnames=("apply", "chunk_size"))
def _ratios(apply, variables, samples, chunk_size):
    """Independent P × P chains; each ratio is bounded by one for PSD kernels."""
    chains, steps, sites = samples.shape
    if chains < 4 or chains % 2:
        raise ValueError(
            "Thermal purity requires at least four diagonal chains, in independent pairs."
        )
    left, right = jnp.split(samples.reshape(-1, sites), 2)
    evaluate = nk.jax.apply_chunked(apply, in_axes=(None, 0), chunk_size=chunk_size)

    def log_abs(x, y):
        return evaluate(variables, jnp.concatenate((x, y), axis=-1)).real

    ratio = jnp.exp(
        2 * log_abs(left, right) - log_abs(left, left) - log_abs(right, right)
    )
    return ratio.reshape(chains // 2, steps)


def _samples(state, chunk_size):
    return _ratios(
        state._apply_fun, state.variables, state.diagonal.samples, chunk_size
    )


@purity.dispatch
def _purity(state: MCMixedState, chunk_size: int | None):
    return nk.stats.statistics(_samples(state, chunk_size))


@entropy.dispatch
def _entropy(state: MCMixedState, chunk_size: int | None):
    ratios = _samples(state, chunk_size)
    batch = nk.stats.LocalEstimatorsBatch(
        data=ratios[..., None], combinator=_negative_log
    )
    return batch.to_stats(), nk.stats.statistics(ratios)
