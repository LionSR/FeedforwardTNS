"""Local moves for single and doubled Hilbert spaces."""

import jax
import jax.numpy as jnp
from netket.hilbert.random import flip_state
from netket.sampler import MetropolisRule
from netket.sampler.rules import LocalRule as LocalRule


class TwoLocalRule(MetropolisRule):
    """Flip two randomly chosen sites per chain."""

    def transition(self, sampler, machine, parameters, state, key, σ):
        index_key, flip_key = jax.random.split(key)
        sites = jax.random.randint(index_key, (len(σ), 2), 0, sampler.hilbert.size)
        proposed, _ = flip_state(sampler.hilbert, flip_key, σ, sites)
        return proposed, None

    def __repr__(self):
        return "TwoLocalRule"


class CustomLocalRule(MetropolisRule):
    """Mix one random flip with flips at corresponding sites in both replicas."""

    def _local(self, sampler, machine, parameters, state, key, σ):
        return LocalRule().transition(sampler, machine, parameters, state, key, σ)[0]

    def transition(self, sampler, machine, parameters, state, key, σ):
        local_key, site_key, first_key, second_key, choice_key = jax.random.split(
            key, 5
        )
        local = self._local(sampler, machine, parameters, state, local_key, σ)
        hilbert = sampler.hilbert
        n = hilbert.size // 2
        sites = jax.random.randint(site_key, (len(σ),), 0, n)
        paired, _ = flip_state(hilbert, first_key, σ, sites)
        paired, _ = flip_state(hilbert, second_key, paired, sites + n)
        use_local = jax.random.bernoulli(choice_key, shape=(len(σ), 1))
        return jnp.where(use_local, local, paired), None

    def __repr__(self):
        return type(self).__name__


class CustomTwoLocalRule(CustomLocalRule):
    """Mix two random flips with flips at corresponding sites in both replicas."""

    def _local(self, sampler, machine, parameters, state, key, σ):
        return TwoLocalRule().transition(sampler, machine, parameters, state, key, σ)[0]
