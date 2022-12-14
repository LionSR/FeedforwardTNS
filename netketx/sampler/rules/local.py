import numpy as np
import jax
from jax import numpy as jnp
import netket as nk
from flax import struct

from netket.sampler.metropolis import MetropolisRule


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
        σp_s, _ = nk.hilbert.random.flip_state(hilb, key2, σ, indxs)

        indxs_s = jax.random.randint(
            key3, shape=(n_chains,), minval=0, maxval=hilb.size // 2
        )

        σp_ss, _ = nk.hilbert.random.flip_state(hilb, key4, σ, indxs_s)
        σp_ss, _ = nk.hilbert.random.flip_state(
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
        σp, _ = nk.hilbert.random.flip_state(hilb, key_flip, σ, indxs)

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
        σp_s, _ = nk.hilbert.random.flip_state(hilb, key2, σ, indxs)

        # two flips: two spins
        indxs_s = jax.random.randint(
            key3, shape=(n_chains, 2), minval=0, maxval=hilb.size // 2
        )

        σp_ss, _ = nk.hilbert.random.flip_state(hilb, key4, σ, indxs_s)
        σp_ss, _ = nk.hilbert.random.flip_state(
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
