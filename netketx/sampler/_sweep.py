"""What the samplers that sweep a lattice share."""

import jax
import jax.numpy as jnp
from netket.jax.sharding import shard_along_axis


def reset_without_amplitudes(sampler, machine, parameters, state):
    """``MetropolisSampler._reset`` without the amplitudes of the old samples.

    A sweep has no use for them, and gives those of the new samples.
    """
    σ = state.σ
    if sampler.reset_chains:
        rng, key = jax.random.split(state.rng)
        σ = sampler.rule.random_state(sampler, machine, parameters, state, key)
        state = state.replace(rng=rng)
    return state.replace(
        σ=shard_along_axis(σ, axis=0),
        log_prob=jnp.full_like(state.log_prob, -jnp.inf),
        n_steps_proc=jnp.zeros_like(state.n_steps_proc),
        n_accepted_proc=jnp.zeros_like(state.n_accepted_proc),
    )
