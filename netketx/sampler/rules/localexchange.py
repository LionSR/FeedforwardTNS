"""Per-chain mixtures of a native local flip and uniform exchange."""

import jax
import jax.numpy as jnp
from netket.sampler.rules import LocalRule

from .exchange import CustomExchangeRule, ExchangeRule


class _LocalMixture:
    """Choose a local flip or a uniform exchange with equal probability."""

    def transition(self, sampler, machine, parameters, state, key, σ):
        local_key, exchange_key, choice_key = jax.random.split(key, 3)
        local, _ = LocalRule().transition(
            sampler, machine, parameters, state, local_key, σ
        )
        exchange = self._exchange(exchange_key, σ)
        use_local = jax.random.bernoulli(choice_key, shape=(len(σ), 1))
        return jnp.where(use_local, local, exchange), None


class LocalExchangeRule(_LocalMixture, ExchangeRule):
    """Mix local flips with uniform exchange."""


class CustomLocalExchangeRule(_LocalMixture, CustomExchangeRule):
    """Mix local flips with exchange in the spin-reversed replica basis."""
