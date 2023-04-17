from typing import Optional, List, Any

import jax
import numpy as np

from jax import numpy as jnp
from flax import struct

from netket.graph import AbstractGraph
from netket.sampler.metropolis import MetropolisRule
from netket.sampler import Sampler, SamplerState

from netket.utils.types import PyTree, PRNGKeyT
from typing import Any, Callable, Optional, Tuple, Union

from netket.hilbert.random import flip_state


def compute_clusters(graph, d_max):
    clusters = []
    distances = np.asarray(graph.distances())
    size = distances.shape[0]
    clusters = [(i, j) for i in range(size) for j in range(i + 1, size) if distances[i, j] <= d_max]
    res_clusters = np.empty((len(clusters), 2), dtype=np.int64)

    for i, cluster in enumerate(clusters):
        res_clusters[i] = np.asarray(cluster)

    return res_clusters


@struct.dataclass
class LocalExchangeRule_(MetropolisRule):
    clusters: Any

    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3 = jax.random.split(key, 3)

        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        # Local update
        indxs = jax.random.randint(key1, shape=(n_chains,), minval=0, maxval=hilb.size)
        σp_local, _ = flip_state(hilb, key2, σ, indxs)

        # Exchange update
        cluster_id = jax.random.randint(
            key3, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0]
        )

        def scalar_update_fun(σ, cluster):
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])

        σp_exchange = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id)

        # Combine updates with 50% probability
        condition = jax.random.randint(key3, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.where(condition[:, None], σp_local, σp_exchange)

        return σp, None

    def __repr__(self):
        return f"CombinedRule(# of clusters: {len(self.clusters)})"

def LocalExchangeRule(
    *,
    clusters: Optional[List[List[int]]] = None,
    graph: Optional[AbstractGraph] = None,
    d_max: int = 1,
):
    r"""
    A Rule that combines local and exchange updates, each with a 50% probability.

    This rule acts on local degree of freedom :math:`s_i` and a random couple of sites
    :math:`s_i` and :math:`s_j`, chosen from a list of possible couples (clusters).

    The transition probability associated with this sampler can be decomposed into two steps:

    1. With a 50% probability, perform a local update on a randomly chosen site :math:`i`.
    2. With a 50% probability, perform an exchange update on a random couple of sites :math:`i, j`
       such that :math:`\mathrm{dist}(i,j) \leq d_{\mathrm{max}}`.

    Args:
        clusters: The list of clusters that can be exchanged.
        graph: A graph, from which the edges determine the clusters that can be exchanged.
        d_max: Only valid if a graph is passed in. The maximum distance between two sites
    """
    if clusters is None and graph is not None:
        clusters = compute_clusters(graph, d_max)
    elif not (clusters is not None and graph is None):
        raise ValueError(
            """You must either provide the list of exchange-clusters or a netket graph, from
                          which clusters will be computed using the maximum distance d_max. """
        )

    return LocalExchangeRule_(jnp.array(clusters))


@struct.dataclass
class CustomLocalExchangeRule_(MetropolisRule):
    clusters: Any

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
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])

        σp_exchange = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id)
        σp_exchange = σp_exchange.at[:, N : 2 * N].multiply(-1)

        # Combine updates with 50% probability
        condition = jax.random.randint(key4, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.where(condition[:, None], σp_local, σp_exchange)

        return σp, None

    def __repr__(self):
        return f"CustomLocalExchangeRule(# of clusters: {len(self.clusters)})"


def CustomLocalExchangeRule(
    *,
    clusters: Optional[List[List[int]]] = None,
    graph: Optional[AbstractGraph] = None,
    d_max: int = 1,
):
    r"""
    A Rule that combines local and custom exchange updates, each with a 50% probability.

    This rule acts on local degree of freedom :math:`s_i` and a random couple of sites
    :math:`s_i` and :math:`s_j`, chosen from a list of possible couples (clusters).

    The transition probability associated with this sampler can be decomposed into two steps:

    1. With a 50% probability, perform a local update on a randomly chosen site :math:`i`.
    2. With a 50% probability, perform a custom exchange update on a random couple of sites :math:`i, j`
       such that :math:`\mathrm{dist}(i,j) \leq d_{\mathrm{max}}`.

    Args:
        clusters: The list of clusters that can be exchanged.
        graph: A graph, from which the edges determine the clusters that can be exchanged.
        d_max: Only valid if a graph is passed in. The maximum distance between two sites
    """
    if clusters is None and graph is not None:
        clusters = compute_clusters(graph, d_max)
    elif not (clusters is not None and graph is None):
        raise ValueError(
            """You must either provide the list of exchange-clusters or a netket graph, from
                          which clusters will be computed using the maximum distance d_max. """
        )

    return CustomLocalExchangeRule_(jnp.array(clusters))



@struct.dataclass
class CustomLocalExchangeRule2_(MetropolisRule):
    clusters: Any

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
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])

        σp_exchange = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id)
        σp_exchange = σp_exchange.at[:, N : 2 * N].multiply(-1)

        # Combine updates with 50% probability
        condition = jax.random.randint(key4, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.where(condition[:, None], σp_local, σp_exchange)

        return σp, None

    def __repr__(self):
        return f"CustomLocalExchangeRule(# of clusters: {len(self.clusters)})"