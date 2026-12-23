"""Optional thermal Rényi measurements in nats. Not used by the VMC force."""

from functools import cache, partial

import jax
import jax.numpy as jnp
import netket as nk

from .cycle import cycle_pairs
from .state import MCMixedState, entropy, purity


@partial(jax.jit, static_argnames=("apply", "chunk_size", "order"))
def _ratios(apply, variables, samples, chunk_size, order):
    """Independent chains Pⁿ; each ratio is bounded by one for PSD kernels.

    tr ρⁿ is the mean over n independent diagonal configurations of
    ρ(s₁, s₂) ⋯ ρ(sₙ, s₁) / [ρ(s₁, s₁) ⋯ ρ(sₙ, sₙ)], and is real. Chains that do not
    fill a group of n are left out.
    """
    chains, steps, sites = samples.shape
    groups = chains // order
    if groups < 2:
        raise ValueError(
            f"An entropy of order {order} requires at least {2 * order} diagonal chains."
        )
    evaluate = nk.jax.apply_chunked(apply, in_axes=(None, 0), chunk_size=chunk_size)
    flat = samples[: groups * order].reshape(-1, sites)
    diagonal = evaluate(variables, jnp.concatenate((flat, flat), axis=-1)).real
    diagonal = diagonal.reshape(order, -1)
    replicas = flat.reshape(order, -1, sites)
    if order == 2:
        pair = jnp.concatenate((replicas[0], replicas[1]), axis=-1)
        ratio = jnp.exp(2 * evaluate(variables, pair).real - diagonal.sum(0))
    else:
        cycle = replicas.swapaxes(0, 1).reshape(-1, order * sites)
        pairs = cycle_pairs(cycle, order).reshape(-1, 2 * sites)
        product = evaluate(variables, pairs).reshape(-1, order).sum(-1)
        ratio = jnp.exp(product - diagonal.sum(0)).real
    return ratio.reshape(groups, steps)


def _samples(state, chunk_size, order):
    return _ratios(
        state._apply_fun,
        state.variables,
        state.diagonal.samples,
        chunk_size,
        order,
    )


@purity.dispatch
def _purity(state: MCMixedState, chunk_size: int | None):
    return nk.stats.statistics(_samples(state, chunk_size, 2))


def _entropy_of_trace(order, mean):
    return jnp.log(mean[0]) / (1 - order)


# One function object per order, so that NetKet does not recompile its statistics.
@cache
def _combinator(order):
    return partial(_entropy_of_trace, order)


@entropy.dispatch
def _entropy(state: MCMixedState, chunk_size: int | None):
    ratios = _samples(state, chunk_size, state.order)
    batch = nk.stats.LocalEstimatorsBatch(
        data=ratios[..., None], combinator=_combinator(state.order)
    )
    return batch.to_stats(), nk.stats.statistics(ratios)
