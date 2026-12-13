"""Unsummed contributions for callers needing individual matrix elements."""

import jax.numpy as jnp


def local_values_op_op_cost(logrho, pars, σ, args):
    connected, elements = args
    pairs = jnp.concatenate((connected, jnp.broadcast_to(σ, connected.shape)), axis=-1)
    diagonal = jnp.concatenate((σ, σ), axis=-1)
    return elements * jnp.exp(logrho(pars, pairs) - logrho(pars, diagonal))
