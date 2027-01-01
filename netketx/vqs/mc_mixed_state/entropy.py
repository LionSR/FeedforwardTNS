"""Thermal Rényi measurements in nats. Not used by the VMC force."""

from functools import cache, partial
from math import isqrt

import jax
import jax.numpy as jnp
import netket as nk
from jax.scipy.special import logsumexp

from netketx.sampler import (
    MetropolisPEPS,
    MetropolisStrings,
    UniformExchangeRule,
    renyi_samplers,
)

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


@partial(jax.jit, static_argnames=("apply", "chunk_size"))
def _bridge(apply, chunk_size, variables, pairs):
    """log f₀ and log(f₁/f₀) of f₀ = ρ̃(s,s) ρ̃(t,t) and f₁ = |ρ̃(s,t)|²."""
    s, t = jnp.split(pairs, 2, axis=-1)

    evaluate = nk.jax.apply_chunked(apply, in_axes=(None, 0), chunk_size=chunk_size)

    def log_abs(x, y):
        return evaluate(variables, jnp.concatenate((x, y), axis=-1)).real

    diagonal = log_abs(s, s) + log_abs(t, t)
    return diagonal, 2 * log_abs(s, t) - diagonal


def _bridge_machine(apply, chunk_size, parameters, pairs):
    """Half the log weight of π_λ ∝ f₀^(1−λ) f₁^λ."""
    diagonal, ratio = _bridge(apply, chunk_size, parameters["variables"], pairs)
    lam = parameters["lam"]
    # Where ρ̃(s,t) = 0 the ratio is -inf, but f₀ still has weight there.
    return (diagonal + jnp.where(lam == 0, 0, lam * ratio)) / 2


def _any_machine(sampler):
    """A sampler with the moves of ``sampler`` for amplitudes that are a function."""
    if not isinstance(sampler, MetropolisStrings | MetropolisPEPS):
        return sampler
    physical = sampler.hilbert.physical
    if not sampler.exchange:
        rule = nk.sampler.rules.LocalRule()
    elif isinstance(sampler, MetropolisStrings):
        rule = UniformExchangeRule(nk.graph.Graph(edges=list(sampler.moves)))
    else:
        L = isqrt(physical.size)
        rule = UniformExchangeRule(nk.graph.Grid([L, L], pbc=False))
    # These samplers count passes and NetKet moves, by default one per label.
    sweep_size = sampler.sweep_size * sampler.hilbert.size
    generic, _ = renyi_samplers(physical, rule=rule, sweep_size=sweep_size)
    return generic.replace(dtype=sampler.dtype)


def annealed_entropy(
    state: MCMixedState,
    *,
    bridges: int | None = None,
    chains: int = 256,
    burn_in: int = 64,
    seed: int = 0,
) -> nk.stats.Stats:
    r"""Rényi-2 entropy by annealed importance sampling from P × P to Q.

    tr ρ² / (tr ρ)² is the ratio of the normalizations of
    f₁ = |ρ̃(s,t)|² and f₀ = ρ̃(s,s) ρ̃(t,t). The direct estimator averages f₁/f₀
    over f₀ and needs e^{S₂} samples. Here every chain starts from f₀ and passes
    through π_λ ∝ f₀^{1−λ} f₁^λ in ``bridges`` steps of one sweep each, by default 64
    per site, so the cost grows with S₂ itself. It collects the weight
    ∏ (f₁/f₀)^{1/bridges}, taken before each sweep, whose mean is the ratio even if
    the chains lag behind λ (Neal, Stat. Comput. 11, 125 (2001)). Only the start has
    to be in equilibrium, after ``burn_in`` sweeps. Lagging chains spread the weights
    and so increase the error, which more bridges or chains reduce. If a few chains
    carry most of the weight, the entropy tends to be too high and its error too low.

    The sweeps are those of ``state.sampler``. π_λ is not a product of chains, so for
    ``MetropolisStrings`` and ``MetropolisPEPS`` a sampler of the same kind of moves
    evaluates the model.
    """
    bridges = bridges or 64 * state.diagonal.hilbert.size
    # Every device holds the same number of chains.
    chains += -chains % jax.device_count()
    # Hashable, so that a second call reuses the compiled sampler.
    kernel = (state._apply_fun, state.chunk_size_entropy)
    machine = nk.jax.HashablePartial(_bridge_machine, *kernel)
    # The chains are carried from one λ to the next, so they must not restart.
    sampler = _any_machine(state.sampler)
    sampler = sampler.replace(n_chains=chains, machine_pow=2, reset_chains=False)
    parameters = dict(variables=state.variables, lam=jnp.zeros(()))
    chain = sampler.init_state(machine, parameters, seed=seed)
    chain = sampler.reset(machine, parameters, state=chain)
    _, chain = sampler.sample(machine, parameters, state=chain, chain_length=burn_in)
    log_weight = 0
    for k in range(bridges):
        _, ratio = _bridge(*kernel, state.variables, chain.σ)
        log_weight = log_weight + ratio / bridges
        parameters = parameters | dict(lam=jnp.asarray((k + 1) / bridges))
        # The chain caches the log weight of its configuration: refresh it for this λ.
        chain = sampler.reset(machine, parameters, state=chain)
        _, chain = sampler.sample(machine, parameters, state=chain, chain_length=1)
    log_mean = logsumexp(log_weight) - jnp.log(chains)
    weight = jnp.exp(log_weight - log_mean)  # Of mean one.
    # The chains are independent, so their spread gives the error.
    return nk.stats.Stats(
        mean=-log_mean,
        error_of_mean=jnp.sqrt(weight.var(ddof=1) / chains),
    )
