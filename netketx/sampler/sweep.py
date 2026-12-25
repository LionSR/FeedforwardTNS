"""Markov chains advanced by the model's own sweeps.

A model that can reuse its contractions along a pass over the lattice updates a
configuration far more cheaply than one evaluation per proposal. Such a model has
a method ``sweep(key, σ)``; the sampler only keeps the chains.
"""

from functools import partial

import jax
import jax.numpy as jnp
from netket.jax.sharding import shard_along_axis
from netket.sampler import Sampler, SamplerState
from netket.utils import struct


class SweepSamplerState(SamplerState):
    σ: jax.Array = struct.field(
        sharded=struct.ShardedFieldSpec(
            sharded=True, deserialization_function="relaxed-ignore-errors"
        )
    )
    """Current configuration of every chain."""
    rng: jax.Array = struct.field(
        sharded=struct.ShardedFieldSpec(
            sharded=True, deserialization_function="relaxed-rng-key"
        )
    )

    def __init__(self, σ, rng):
        self.σ = σ
        self.rng = rng
        super().__init__()


class SweepSampler(Sampler):
    r"""Sample :math:`|\psi|^2` with chains whose steps are sweeps of the model.

    ``model.sweep(key, σ)`` returns the configurations ``σ`` [chains, n] after one
    pass of updates that leaves :math:`|\psi|^2` invariant, as
    :meth:`netketx.models.peps.AbstractPEPSOpen.sweep` does. Consecutive samples of
    a chain are one sweep apart.
    """

    n_chains: int = struct.field(pytree_node=False)
    """Number of independent chains."""

    def __init__(self, hilbert, *, n_chains: int = 16, dtype=None):
        super().__init__(hilbert, machine_pow=2, dtype=dtype)
        self.n_chains = n_chains

    def _init_state(self, machine, parameters, key):
        key, rng = jax.random.split(key)
        σ = self.hilbert.random_state(key, self.n_chains, dtype=self.dtype)
        return SweepSamplerState(shard_along_axis(σ, axis=0), rng)

    def _reset(self, machine, parameters, state):
        return state

    @partial(
        jax.jit, static_argnames=("machine", "chain_length", "return_log_probabilities")
    )
    def _sample_chain(
        self, machine, parameters, state, chain_length, return_log_probabilities=False
    ):
        def step(σ, key):
            σ = machine.apply(parameters, key, σ, method=machine.sweep)
            return σ, σ

        rng, key = jax.random.split(state.rng)
        σ, samples = jax.lax.scan(step, state.σ, jax.random.split(key, chain_length))
        samples = shard_along_axis(jnp.swapaxes(samples, 0, 1), axis=0)
        state = state.replace(σ=shard_along_axis(σ, axis=0), rng=rng)
        if return_log_probabilities:
            return (samples, self.log_pdf(machine)(parameters, samples)), state
        return samples, state
