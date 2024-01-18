from typing import Optional

import jax

from jax import numpy as jnp

from netket.graph import AbstractGraph
from netket.sampler.metropolis import MetropolisRule

from netket.hilbert.random import flip_state

from .exchange import compute_clusters


class LocalExchangeRule(MetropolisRule):
    clusters: jax.Array

    def __init__(
        self,
        *,
        clusters: Optional[list[tuple[int, int]]] = None,
        graph: Optional[AbstractGraph] = None,
        d_max: int = 1,
    ):
        if clusters is None and graph is not None:
            clusters = compute_clusters(graph, d_max)
        elif not (clusters is not None and graph is None):
            raise ValueError(
                """You must either provide the list of exchange-clusters or a netket graph, from
                              which clusters will be computed using the maximum distance d_max. """
            )

        self.clusters = jnp.array(clusters)

    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3 = jax.random.split(key, 3)

        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        # Local update
        indxs = jax.random.randint(key1, shape=(n_chains,), minval=0, maxval=hilb.size)
        σp_local, _ = flip_state(hilb, key2, σ, indxs)

        # Exchange update
        cluster_id = jax.random.randint(key, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0])

        def scalar_update_fun(σ, cluster):
            # sites to be exchanged,
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])

        σp_exchange = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id)

        # Combine updates with 50% probability
        condition = jax.random.randint(key3, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.where(condition[:, None], σp_local, σp_exchange)

        return (σp, None)

    def __repr__(self):
        return f"LocalExchangeRule(# of clusters: {len(self.clusters)})"


class CustomLocalExchangeRule(MetropolisRule):
    clusters: jax.Array

    def __init__(
        self,
        *,
        clusters: Optional[list[tuple[int, int]]] = None,
        graph: Optional[AbstractGraph] = None,
        d_max: int = 1,
    ):
        if clusters is None and graph is not None:
            clusters = compute_clusters(graph, d_max)
        elif not (clusters is not None and graph is None):
            raise ValueError(
                """You must either provide the list of exchange-clusters or a netket graph, from
                              which clusters will be computed using the maximum distance d_max. """
            )

        self.clusters = jnp.array(clusters)

    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3, key4 = jax.random.split(key, 4)

        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        # Local update
        indxs = jax.random.randint(key1, shape=(n_chains,), minval=0, maxval=hilb.size)
        σp_local, _ = flip_state(hilb, key2, σ, indxs)

        # Custom Exchange update
        N = σ.shape[1] // 2
        σ = σ.at[:, N : 2 * N].multiply(-1)

        cluster_id = jax.random.randint(key3, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0])

        def scalar_update_fun(σ, cluster):
            # sites to be exchanged,
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])

        σp_exchange = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id)
        σp_exchange = σp_exchange.at[:, N : 2 * N].multiply(-1)

        # Combine updates with 50% probability
        condition = jax.random.randint(key4, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.where(condition[:, None], σp_local, σp_exchange)

        return (σp, None)

    def __repr__(self):
        return f"CustomLocalExchangeRule(# of clusters: {len(self.clusters)})"
