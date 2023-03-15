import numpy as np
import jax
from jax import numpy as jnp
import netket as nk
from flax import struct

from netket.hilbert.random import flip_state

from netket.sampler.metropolis import MetropolisRule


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
class TwoLocalRule(MetropolisRule):

    r"""
    A custom transition rule for Metropolis sampling with two flips each step.
    """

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


@struct.dataclass
class CustomLocalRule(MetropolisRule):
    r"""
    A custom transition rule for Metropolis sampling that introduces a conditional choice between
    one flip or two simultaneous flips with equal probability.

    This transition acts locally on one local degree of freedom :math:`s_i`,
    and proposes a new state: :math:`s_1 \dots s^\prime_i \dots s_N`,
    where :math:`s^\prime_i \neq s_i`.

    The transition probability associated with this sampler is a combination of two cases,
    each of which is decomposed into two steps:

    1. One of the site indices :math:`i = 1\dots N` is chosen
    with uniform probability.
    2. Among all the possible (:math:`m`) values that :math:`s_i` can take,
    one of them is chosen with uniform probability.

    The rule randomly selects between the cases of one flip and two simultaneous flips.
    """

    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3, key4, key5 = jax.random.split(key, 5)
        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        # Flip indices for s and ss
        indxs = jax.random.randint(key1, shape=(n_chains,), minval=0, maxval=hilb.size)
        indxs_s = jax.random.randint(key2, shape=(n_chains,), minval=0, maxval=hilb.size // 2)
        
        # Perform flips for s and ss
        σp_s, _ = flip_state(hilb, key3, σ, indxs)
        σp_ss, _ = flip_state(hilb, key4, σ, indxs_s)
        σp_ss, _ = flip_state(hilb, key4, σp_ss, indxs_s + hilb.size // 2)

        # Condition for choosing between s and ss
        condition = jax.random.randint(key5, shape=(n_chains,), minval=0, maxval=2)
        # Combine s and ss results based on condition
        σp = jnp.where(condition[:, None], σp_s, σp_ss)
    
        return σp, None

    def __repr__(self):
        return "CustomLocalRule"


@struct.dataclass
class CustomTwoLocalRule(MetropolisRule):
    r"""
    A custom transition rule for Metropolis sampling that introduces a conditional choice between
    one flip with two spins or two simultaneous flips with one spin each, with equal probability.

    This transition acts locally on one local degree of freedom :math:`s_i`,
    and proposes a new state: :math:`s_1 \dots s^\prime_i \dots s_N`,
    where :math:`s^\prime_i \neq s_i`.

    The transition probability associated with this sampler is a combination of two cases,
    each of which is decomposed into two steps:

    1. One of the site indices :math:`i = 1\dots N` is chosen
    with uniform probability.
    2. Among all the possible (:math:`m`) values that :math:`s_i` can take,
    one of them is chosen with uniform probability.

    The rule randomly selects between the cases of one flip with two spins and two simultaneous flips with one spin each.
    """

    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3, key4, key5 = jax.random.split(key, 5)
        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        # Flip indices for s and ss
        indxs = jax.random.randint(key1, shape=(n_chains, 2), minval=0, maxval=hilb.size)
        indxs_s = jax.random.randint(key2, shape=(n_chains,), minval=0, maxval=hilb.size // 2)

        # Perform flips for s and ss
        σp_s, _ = flip_state(hilb, key3, σ, indxs)
        σp_ss, _ = flip_state(hilb, key4, σ, indxs_s)
        σp_ss, _ = flip_state(hilb, key4, σp_ss, indxs_s + hilb.size // 2)

        # Condition for choosing between s and ss
        condition = jax.random.randint(key5, shape=(n_chains,), minval=0, maxval=2)
        # Combine s and ss results based on condition
        σp = jnp.where(condition[:, None], σp_s, σp_ss)
        
        return σp, None

    def __repr__(self):
        return "CustomTwoLocalRule"
