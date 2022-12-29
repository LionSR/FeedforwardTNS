import numpy as np
import jax
from jax import numpy as jnp
import netket as nk
from flax import struct

from netket.hilbert.random import flip_state

# from netket.sampler.metropolis import MetropolisRule
# from netketx.sampler.metropolis import MetropolisRule
from .base import MetropolisRule


@struct.dataclass
class LocalRule(MetropolisRule):
    r"""
    A transition rule acting on the local degree of freedom.

    This transition acts locally only on one local degree of freedom :math:`s_i`,
    and proposes a new state: :math:`s_1 \dots s^\prime_i \dots s_N`,
    where :math:`s^\prime_i \neq s_i`.

    The transition probability associated to this
    sampler can be decomposed into two steps:

    1. One of the site indices :math:`i = 1\dots N` is chosen
    with uniform probability.
    2. Among all the possible (:math:`m`) values that :math:`s_i` can take,
    one of them is chosen with uniform probability.
    """

    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2 = jax.random.split(key, 2)

        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        indxs = jax.random.randint(key1, shape=(n_chains,), minval=0, maxval=hilb.size)
        σp, _ = flip_state(hilb, key2, σ, indxs)

        return σp, None

    def __repr__(self):
        return "LocalRule()"


@struct.dataclass
class CustomLocalRule(MetropolisRule):
    """
    Custom local rule for Metropolis sampling.
    """

    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3, key4, key5 = jax.random.split(key, 5)
        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        indxs = jax.random.randint(key1, shape=(n_chains,), minval=0, maxval=hilb.size)
        σp_s, _ = flip_state(hilb, key2, σ, indxs)

        indxs_s = jax.random.randint(
            key3, shape=(n_chains,), minval=0, maxval=hilb.size // 2
        )

        σp_ss, _ = flip_state(hilb, key4, σ, indxs_s)
        σp_ss, _ = flip_state(
            hilb, key4, σp_ss, indxs_s + hilb.size // 2
        )

        condition = jax.random.randint(key5, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.transpose((jnp.transpose(σp_s) * (condition))) + jnp.transpose(
            jnp.transpose(σp_ss) * (jnp.logical_not(condition))
        )
        return σp, None
        # return σp_ss, None

    def __repr__(self):
        return "CustomLocalRule"


## Local rules


@struct.dataclass
class TwoLocalRule(MetropolisRule):
    def transition(self, sampler, machine, parameters, state, key, σ):
        # Deduce the number of MCMC chains from input shape
        n_chains = σ.shape[0]

        # Load the Hilbert space of the sampler
        hilb = sampler.hilbert

        # Split the rng key into 2: one for each random operation
        key_indx, key_flip = jax.random.split(key, 2)

        # Pick two random sites on every chain
        indxs = jax.random.randint(
            key_indx, shape=(n_chains, 2), minval=0, maxval=hilb.size
        )

        # flip those sites
        σp, _ = flip_state(hilb, key_flip, σ, indxs)

        # If this transition had a correcting factor L, it's possible
        # to return it as a vector in the second value
        return σp, None

    def __repr__(self):
        return "TwoLocalRule"


# Special rule
@struct.dataclass
class CustomTwoLocalRule(MetropolisRule):
    """
    Custom local rule for Metropolis sampling (two flips each step)
    """

    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3, key4, key5 = jax.random.split(key, 5)
        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        # one flip: two spins
        indxs = jax.random.randint(
            key1, shape=(n_chains, 2), minval=0, maxval=hilb.size
        )
        σp_s, _ = flip_state(hilb, key2, σ, indxs)

        # two flips: two spins
        indxs_s = jax.random.randint(
            key3, shape=(n_chains, 2), minval=0, maxval=hilb.size // 2
        )

        σp_ss, _ = flip_state(hilb, key4, σ, indxs_s)
        σp_ss, _ = flip_state(
            hilb, key4, σp_ss, indxs_s + hilb.size // 2
        )

        condition = jax.random.randint(key5, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.transpose((jnp.transpose(σp_s) * (condition))) + jnp.transpose(
            jnp.transpose(σp_ss) * (jnp.logical_not(condition))
        )
        return σp, None
        # return σp_ss, None

    def __repr__(self):
        return "CustomTwoLocalRule"
