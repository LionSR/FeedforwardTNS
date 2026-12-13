"""Uniform exchange proposals for legacy mixed-state samplers."""

import jax
import jax.numpy as jnp
from netket.graph import AbstractGraph, DoubledGraph, Graph
from netket.sampler import MetropolisRule
from netket.sampler.rules import ExchangeRule as _NetKetExchangeRule


def DoubledGraphSym(graph: AbstractGraph) -> Graph:
    """Connect corresponding sites in NetKet's otherwise disjoint copies."""
    edges = list(DoubledGraph(graph).edges())
    edges.extend((i, i + graph.n_nodes) for i in graph.nodes())
    return Graph(n_nodes=2 * graph.n_nodes, edges=edges)


def _swap(σ, pairs):
    rows = jnp.arange(len(σ))
    i, j = pairs.T
    return σ.at[rows, i].set(σ[rows, j]).at[rows, j].set(σ[rows, i])


def _flip_second(σ):
    n = σ.shape[1] // 2
    return σ.at[:, n : 2 * n].multiply(-1)


class ExchangeRule(MetropolisRule):
    """Like NetKet's exchange, but keep equal-spin pairs as self-transitions."""

    clusters: jax.Array

    def __init__(self, *, clusters=None, graph: AbstractGraph | None = None, d_max=1):
        self.clusters = _NetKetExchangeRule(
            clusters=clusters, graph=graph, d_max=d_max
        ).clusters

    def _exchange(self, key, σ):
        ids = jax.random.randint(key, (len(σ),), 0, len(self.clusters))
        return _swap(σ, self.clusters[ids])

    def transition(self, sampler, machine, parameters, state, key, σ):
        return self._exchange(key, σ), None

    def __repr__(self):
        return f"{type(self).__name__}(# of clusters: {len(self.clusters)})"


class CustomExchangeRule(ExchangeRule):
    """Exchange in the basis with the second replica's spins reversed."""

    def _exchange(self, key, σ):
        return _flip_second(super()._exchange(key, _flip_second(σ)))


class CombineExchangeRule(ExchangeRule):
    """Legacy mixture using a half-system offset into the cluster list."""

    def _exchange(self, key, σ):
        pair_key, choice_key = jax.random.split(key)
        first, second = jax.random.randint(pair_key, (2, len(σ)), 0, len(self.clusters))
        choose_first = jax.random.randint(choice_key, (len(σ),), 0, 2)
        ids = jnp.where(choose_first, first, second + σ.shape[1] // 2)
        return _swap(_flip_second(σ), self.clusters[ids])
