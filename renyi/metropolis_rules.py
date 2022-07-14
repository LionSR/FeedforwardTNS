import numpy as np
import jax
from jax import numpy as jnp
import netket as nk


from flax import struct

# Special rule
@struct.dataclass
class CustomLocalRule(nk.sampler.MetropolisRule):
    
    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3, key4, key5 = jax.random.split(key, 5)
        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        indxs = jax.random.randint(key1, shape=(n_chains,), minval=0, maxval=hilb.size)
        σp_s, _ = nk.hilbert.random.flip_state(hilb, key2, σ, indxs)
        
        indxs_s = jax.random.randint(key3, shape=(n_chains,), minval=0, maxval=hilb.size//2)
        
        σp_ss, _ = nk.hilbert.random.flip_state(hilb, key4, σ, indxs_s)
        σp_ss, _ = nk.hilbert.random.flip_state(hilb, key4, σp_ss, indxs_s+hilb.size//2)
        
        condition = jax.random.randint(key5, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.transpose((jnp.transpose(σp_s)*(condition))) + jnp.transpose(jnp.transpose(σp_ss)*(jnp.logical_not(condition)))
        return σp, None
        # return σp_ss, None

    def __repr__(self):
        return "CustomLocalRule"



    
from typing import Optional, List, Any

import jax
import numpy as np

from jax import numpy as jnp
from flax import struct

from netket.graph import AbstractGraph
from netket.sampler.metropolis import MetropolisRule
from typing import Any, Callable, Optional, Tuple, Union
from netket.utils.types import PyTree, PRNGKeyT


@struct.dataclass
class CustomExchangeRule_(MetropolisRule):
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
    
    def random_state(
        rule,
        sampler: nk.sampler.Sampler,
        machine: Callable,
        parameters: PyTree,
        state: nk.sampler.SamplerState,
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
        N = σ.shape[1]//2
        σ = σ.at[:,N:2*N].multiply(-1)
        return σ

    def transition(rule, sampler, machine, parameters, state, key, σ):
        n_chains = σ.shape[0]
        N = σ.shape[1]//2
        σ = σ.at[:,N:2*N].multiply(-1)
        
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
        
        σp = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id)
        σp = σp.at[:,N:2*N].multiply(-1)
        return (σp, None,)

    def __repr__(self):
        return f"CustomExchangeRule(# of clusters: {len(self.clusters)})"


def compute_clusters(graph, d_max):
    clusters = []
    distances = np.asarray(graph.distances())
    size = distances.shape[0]
    for i in range(size):
        for j in range(i + 1, size):
            if distances[i][j] <= d_max:
                clusters.append((i, j))

    res_clusters = np.empty((len(clusters), 2), dtype=np.int64)

    for i, cluster in enumerate(clusters):
        res_clusters[i] = np.asarray(cluster)

    return res_clusters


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
    """
    DoubledGraph(graph)
    Constructs a DoubledGraph representing the doubled hilbert space of a density
    operator. The resulting graph is composed of two disjoint sub-graphs identical
    to the input.
    Args:
        graph: The graph to double
    """

    dedges = list(graph.edges())
    n_v = graph.n_nodes

    dnodes = 2 * n_v
    dedges += [(edge[0] + n_v, edge[1] + n_v) for edge in graph.edges()]
    dedges += [(node, node + n_v) for node in graph.nodes()]

    return Graph(n_nodes=dnodes, edges=dedges)






@struct.dataclass
class CombineExchangeRule_(MetropolisRule):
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
    
    def random_state(
        rule,
        sampler: nk.sampler.Sampler,
        machine: Callable,
        parameters: PyTree,
        state: nk.sampler.SamplerState,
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
        N = σ.shape[1]//2
        return σ

    def transition(rule, sampler, machine, parameters, state, key, σ):
        n_chains = σ.shape[0]
        N = σ.shape[1]//2
        key1, key2, key3 = jax.random.split(key, 3)
        # pick a random cluster
        # check ....
        cluster_id_ex1 = jax.random.randint(
            key1, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0]
        )
        cluster_id_ex2 = jax.random.randint(
            key2, shape=(n_chains,), minval=0, maxval=rule.clusters.shape[0]
        )

        def scalar_update_fun(σ, cluster):
            # sites to be exchanged,
            si = rule.clusters[cluster, 0]
            sj = rule.clusters[cluster, 1]

            σp = σ.at[si].set(σ[sj])
            return σp.at[sj].set(σ[si])
        
        σp_ex1 = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id_ex1)
        σp_ex2 = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id_ex1)
        σp_ex2 = jax.vmap(scalar_update_fun, in_axes=(0, 0), out_axes=0)(σ, cluster_id_ex1+N)
        condition = jax.random.randint(key3, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.transpose((jnp.transpose(σp_ex1)*(condition))) + jnp.transpose(jnp.transpose(σp_ex2)*(jnp.logical_not(condition)))
        return (σp, None,)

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




## Local rules

@nk.utils.struct.dataclass
class TwoLocalRule(nk.sampler.rules.MetropolisRule):
    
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

    
# Special rule
@struct.dataclass
class CustomTwoLocalRule(nk.sampler.MetropolisRule):
    
    def transition(rule, sampler, machine, parameters, state, key, σ):
        key1, key2, key3, key4, key5 = jax.random.split(key, 5)
        n_chains = σ.shape[0]
        hilb = sampler.hilbert

        # one flip: two spins
        indxs = jax.random.randint(key1, shape=(n_chains, 2), minval=0, maxval=hilb.size)
        σp_s, _ = nk.hilbert.random.flip_state(hilb, key2, σ, indxs)
        
        # two flips: two spins
        indxs_s = jax.random.randint(key3, shape=(n_chains, 2), minval=0, maxval=hilb.size//2)
        
        σp_ss, _ = nk.hilbert.random.flip_state(hilb, key4, σ, indxs_s)
        σp_ss, _ = nk.hilbert.random.flip_state(hilb, key4, σp_ss, indxs_s+hilb.size//2)
        
        condition = jax.random.randint(key5, shape=(n_chains,), minval=0, maxval=2)
        σp = jnp.transpose((jnp.transpose(σp_s)*(condition))) + jnp.transpose(jnp.transpose(σp_ss)*(jnp.logical_not(condition)))
        return σp, None
        # return σp_ss, None

    def __repr__(self):
        return "CustomLocalRule"
