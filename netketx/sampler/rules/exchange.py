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
        if not len(self.clusters):
            raise ValueError("An exchange rule requires at least one pair of sites.")

    def _exchange(self, key, σ):
        ids = jax.random.randint(key, (len(σ),), 0, len(self.clusters))
        rows, (i, j) = jnp.arange(len(σ)), self.clusters[ids].T
        return σ.at[rows, i].set(σ[rows, j]).at[rows, j].set(σ[rows, i])

    def transition(self, sampler, machine, parameters, state, key, σ):
        return self._exchange(key, σ), None

    def __repr__(self):
        return f"{type(self).__name__}(# of clusters: {len(self.clusters)})"


class CustomExchangeRule(ExchangeRule):
    """Exchange in the basis with the second replica's spins reversed."""

    def _exchange(self, key, σ):
        return _flip_second(super()._exchange(key, _flip_second(σ)))
