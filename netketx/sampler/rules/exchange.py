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
class ExchangeRule_(MetropolisRule):
    r"""
    A Rule exchanging the state on a random couple of sites, chosen from a list of
    possible couples (clusters).

    This rule acts on two local degree of freedom :math:`s_i` and :math:`s_j`,
    and proposes a new state: :math:`s_1 \dots s^\prime_i \dots s^\prime_j \dots s_N`,
    where in general :math:`s^\prime_i \neq s_i` and :math:`s^\prime_j \neq s_j`.
    The sites :math:`i` and :math:`j` are also chosen to be within a maximum graph
    distance of :math:`d_{\mathrm{max}}`.

    The transition probability associated to this sampler can
    be decomposed into two steps:

    1. A pair of indices :math:`i,j = 1\dots N`, and such
       that :math:`\mathrm{dist}(i,j) \leq d_{\mathrm{max}}`,
       is chosen with uniform probability.
    2. The sites are exchanged, i.e. :math:`s^\prime_i = s_j` and :math:`s^\prime_j = s_i`.

    Notice that this sampling method generates random permutations of the quantum
    numbers, thus global quantities such as the sum of the local quantum numbers
    are conserved during the sampling.
    This scheme should be used then only when sampling in a
    region where :math:`\sum_i s_i = \mathrm{constant}` is needed,
    otherwise the sampling would be strongly not ergodic.
    """

    clusters: Any

    def transition(rule, sampler, machine, parameters, state, key, σ):
        n_chains = σ.shape[0]

        # pick a random cluster
        cluster_id = jax.random.randint(
            key, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0]
        )

        def scalar_update_fun(σ, cluster):
            # sites to be exchanged,
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])

        return (
            jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id),
            None,
        )

    def __repr__(self):
        return f"ExchangeRule(# of clusters: {len(self.clusters)})"


@struct.dataclass
class CustomExchangeRule_(MetropolisRule):
    r"""
    A customized Rule extending the ExchangeRule_ with additional custom behavior.

    This rule acts on two local degree of freedom :math:`s_i` and :math:`s_j`,
    and proposes a new state: :math:`s_1 \dots s^\prime_i \dots s^\prime_j \dots s_N`,
    where in general :math:`s^\prime_i \neq s_i` and :math:`s^\prime_j \neq s_j`.
    The sites :math:`i` and :math:`j` are also chosen to be within a maximum graph
    distance of :math:`d_{\mathrm{max}}`.

    The transition probability associated to this sampler can
    be decomposed into two steps:

    1. A pair of indices :math:`i,j = 1\dots N`, and such
       that :math:`\mathrm{dist}(i,j) \leq d_{\mathrm{max}}`,
       is chosen with uniform probability.
    2. The sites are exchanged, i.e. :math:`s^\prime_i = s_j` and :math:`s^\prime_j = s_i`.

    The CustomExchangeRule_ extends the behavior of the ExchangeRule_ by allowing
    for additional custom behavior during the state transition process, such as
    generating a random state compatible with this rule.

    Args:
        clusters: The list of clusters that can be exchanged.
        graph: A graph, from which the edges determine the clusters that can be exchanged.
        d_max: Only valid if a graph is passed in. The maximum distance between two sites
    """

    def transition(rule, sampler, machine, parameters, state, key, σ):
        n_chains = σ.shape[0]
        N = σ.shape[1] // 2
        σ = σ.at[:, N : 2 * N].multiply(-1)

        # pick a random cluster
        cluster_id = jax.random.randint(key, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0])

        def scalar_update_fun(σ, cluster):
            # sites to be exchanged,
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])

        σp = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id)
        σp = σp.at[:, N : 2 * N].multiply(-1)
        return (
            σp,
            None,
        )

    def __repr__(self):
        return f"CustomExchangeRule(# of clusters: {len(self.clusters)})"




def ExchangeRule(
    *,
    clusters: Optional[List[List[int]]] = None,
    graph: Optional[AbstractGraph] = None,
    d_max: int = 1,
):
    r"""
    A Rule exchanging the state on a random couple of sites, chosen from a list of
    possible couples (clusters).

    This rule acts on two local degree of freedom :math:`s_i` and :math:`s_j`,
    and proposes a new state: :math:`s_1 \dots s^\prime_i \dots s^\prime_j \dots s_N`,
    where in general :math:`s^\prime_i \neq s_i` and :math:`s^\prime_j \neq s_j`.
    The sites :math:`i` and :math:`j` are also chosen to be within a maximum graph
    distance of :math:`d_{\mathrm{max}}`.

    The transition probability associated to this sampler can
    be decomposed into two steps:

    1. A pair of indices :math:`i,j = 1\dots N`, and such
       that :math:`\mathrm{dist}(i,j) \leq d_{\mathrm{max}}`,
       is chosen with uniform probability.
    2. The sites are exchanged, i.e. :math:`s^\prime_i = s_j` and :math:`s^\prime_j = s_i`.

    Notice that this sampling method generates random permutations of the quantum
    numbers, thus global quantities such as the sum of the local quantum numbers
    are conserved during the sampling.
    This scheme should be used then only when sampling in a
    region where :math:`\sum_i s_i = \mathrm{constant}` is needed,
    otherwise the sampling would be strongly not ergodic.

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

    return ExchangeRule_(jnp.array(clusters))


def CustomExchangeRule(
    *,
    clusters: Optional[List[List[int]]] = None,
    graph: Optional[AbstractGraph] = None,
    d_max: int = 1,
):
    r"""
    A Rule exchanging the state on a random couple of sites, chosen from a list of
    possible couples (clusters).
    This rule acts on two local degree of freedom :math:`s_i` and :math:`s_j`,
    and proposes a new state: :math:`s_1 \dots s^\prime_i \dots s^\prime_j \dots s_N`,
    where in general :math:`s^\prime_i \neq s_i` and :math:`s^\prime_j \neq s_j`.
    The sites :math:`i` and :math:`j` are also chosen to be within a maximum graph
    distance of :math:`d_{\mathrm{max}}`.
    The transition probability associated to this sampler can
    be decomposed into two steps:
    1. A pair of indices :math:`i,j = 1\dots N`, and such
       that :math:`\mathrm{dist}(i,j) \leq d_{\mathrm{max}}`,
       is chosen with uniform probability.
    2. The sites are exchanged, i.e. :math:`s^\prime_i = s_j` and :math:`s^\prime_j = s_i`.
    Notice that this sampling method generates random permutations of the quantum
    numbers, thus global quantities such as the sum of the local quantum numbers
    are conserved during the sampling.
    This scheme should be used then only when sampling in a
    region where :math:`\sum_i s_i = \mathrm{constant}` is needed,
    otherwise the sampling would be strongly not ergodic.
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

    return CustomExchangeRule_(jnp.array(clusters))


from netket.graph.abstract_graph import AbstractGraph, Edge, ColoredEdge, EdgeSequence
from netket.graph import Graph


def DoubledGraphSym(graph: AbstractGraph) -> Graph:
    n_v = graph.n_nodes
    dedges = (
        [(edge[0], edge[1]) for edge in graph.edges()]
        + [(edge[0] + n_v, edge[1] + n_v) for edge in graph.edges()]
        + [(node, node + n_v) for node in graph.nodes()]
    )
    return Graph(n_nodes=2 * n_v, edges=dedges)


@struct.dataclass
class CombineExchangeRule_(MetropolisRule):
    r"""
    A customied Rule exchanging the state on a random couple of sites, chosen from a list of
    possible couples (clusters).
    """

    clusters: Any

    def random_state(
        rule,
        sampler: Sampler,
        machine: Callable,
        parameters: PyTree,
        state: SamplerState,
        key: PRNGKeyT,
    ):
        """
        Generates a random state compatible with this rule.
        By default this calls :func:`netket.hilbert.random.random_state`.
        Arguments:
            sampler: the sampler
            machine: the function to evaluate the model
            parameters: the parameters of the model
            state: the current sampler state
            key: the PRNGKey to use to generate the random state
        """
        σ = sampler.hilbert.random_state(key, size=sampler.n_batches, dtype=sampler.dtype)
        return σ

    def transition(rule, sampler, machine, parameters, state, key, σ):
        n_chains = σ.shape[0]
        N = σ.shape[1] // 2
        key1, key2, key3 = jax.random.split(key, 3)
        # pick a random cluster

        # cluster_id_ex1 = jax.random.randint(key1, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0])
        # cluster_id_ex2 = jax.random.randint(key2, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0])

        cluster_ids = jax.random.randint(key1, shape=(2, n_chains), minval=0, maxval=rule.clusters.shape[0])
        cluster_id_ex1, cluster_id_ex2 = cluster_ids[0], cluster_ids[1]

        def scalar_update_fun(σ, cluster):
            # sites to be exchanged,
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])

        σp_ex1 = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id_ex1)
        σp_ex2 = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id_ex2)
        σp_ex2 = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id_ex2 + N)
        condition = jax.random.randint(key3, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.where(condition[:, None], σp_ex1, σp_ex2)
        return (σp, None)

    def __repr__(self):
        return f"CustomExchangeRule(# of clusters: {len(self.clusters)})"


def CombineExchangeRule(
    *,
    clusters: Optional[List[List[int]]] = None,
    graph: Optional[AbstractGraph] = None,
    d_max: int = 1,
):
    r"""
    A Rule exchanging the state on a random couple of sites, chosen from a list of
    possible couples (clusters).
    """
    if clusters is None and graph is not None:
        clusters = compute_clusters(graph, d_max)
    elif not (clusters is not None and graph is None):
        raise ValueError(
            """You must either provide the list of exchange-clusters or a netket graph, from
                          which clusters will be computed using the maximum distance d_max. """
        )

    return CustomExchangeRule_(jnp.array(clusters))


from netket.hilbert.random import flip_state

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