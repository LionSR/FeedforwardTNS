"""Thermal Rényi measurements in nats. Not used by the VMC force."""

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
    return (diagonal + parameters["lam"] * ratio) / 2


def annealed_entropy(
    state: MCMixedState,
    *,
    bridges: int | None = None,
    chains: int = 256,
    sweeps: int = 16,
    burn_in: int = 64,
    seed: int = 0,
) -> nk.stats.Stats:
    r"""Rényi-2 entropy from a ladder of distributions between P × P and Q.

    tr ρ² / (tr ρ)² is the ratio of the normalizations of
    f₁ = |ρ̃(s,t)|² and f₀ = ρ̃(s,s) ρ̃(t,t). The direct estimator averages f₁/f₀
    over f₀ and needs e^{S₂} samples. Here each of the ``bridges`` factors
    ⟨(f₁/f₀)^{1/bridges}⟩ is sampled from π_λ ∝ f₀^{1−λ} f₁^λ, so the cost grows
    with S₂ itself. The default is four bridges per site. Chains are carried from
    one bridge to the next and run ``sweeps`` sweeps at each, the first half to
    catch up: measuring on lagging chains overestimates the entropy.
    """
    hilbert = state.diagonal.hilbert
    bridges = bridges or 4 * hilbert.size
    # Every device holds the same number of chains.
    chains += -chains % jax.device_count()
    # Hashable, so that a second call reuses the compiled sampler.
    kernel = (state._apply_fun, state.chunk_size_entropy)
    machine = nk.jax.HashablePartial(_bridge_machine, *kernel)
    # The chains are carried from one λ to the next, so they must not restart.
    sampler = state.sampler.replace(n_chains=chains, machine_pow=2, reset_chains=False)
    parameters = dict(variables=state.variables, lam=jnp.zeros(()))
    chain = sampler.init_state(machine, parameters, seed=seed)
    chain = sampler.reset(machine, parameters, state=chain)
    _, chain = sampler.sample(machine, parameters, state=chain, chain_length=burn_in)
    step = 1 / bridges
    logs, variances = [], []
    for k in range(bridges):
        parameters = parameters | dict(lam=jnp.asarray(k * step))
        # The chain caches the log weight of its configuration: refresh it for this λ.
        chain = sampler.reset(machine, parameters, state=chain)
        pairs, chain = sampler.sample(
            machine, parameters, state=chain, chain_length=sweeps
        )
        # The first half of the sweeps lets the chains catch up with this λ.
        pairs = pairs[:, sweeps // 2 :]
        flat = pairs.reshape(-1, pairs.shape[-1])
        _, ratio = _bridge(*kernel, state.variables, flat)
        exponent = step * ratio.reshape(pairs.shape[:-1])
        shift = exponent.max()
        # One mean per chain: the sweeps of a chain are correlated.
        factor = jnp.exp(exponent - shift).mean(axis=1)
        logs.append(jnp.log(factor.mean()) + shift)
        variances.append(factor.var(ddof=1) / chains / factor.mean() ** 2)
    return nk.stats.Stats(
        mean=-jnp.sum(jnp.asarray(logs)),
        error_of_mean=jnp.sqrt(jnp.sum(jnp.asarray(variances))),
    )
