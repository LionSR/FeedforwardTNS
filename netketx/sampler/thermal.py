"""Symmetric proposals for NetKet's log-amplitude samplers (no private APIs)."""

import jax
import jax.numpy as jnp
import netket as nk


class UniformExchangeRule(nk.sampler.MetropolisRule):
    """Use all edges, including equal spins, so a joint swap is an involution."""

    edges: jax.Array

    def __init__(self, graph):
        self.edges = jnp.asarray(list(graph.edges()), dtype=jnp.int32)
        if not len(self.edges):
            raise ValueError("An exchange rule requires at least one edge.")

    def transition(self, sampler, machine, parameters, state, key, σ):
        i, j = self.edges[jax.random.randint(key, (len(σ),), 0, len(self.edges))].T
        rows = jnp.arange(len(σ))
        return σ.at[rows, i].set(σ[rows, j]).at[rows, j].set(σ[rows, i]), None


class HubbardRule(nk.sampler.MetropolisRule):
    """Uniform edge: exchange one spin species or both with equal probability.

    SpinOrbitalFermions uses two blocks of N occupations, down then up. Equal
    occupations give a self-transition. Never filter to allowed hops: filtering
    would change the proposal ratio on an irregular graph.
    """

    edges: jax.Array
    n_sites: int = nk.utils.struct.field(pytree_node=False)

    def __init__(self, graph):
        self.edges = jnp.asarray(list(graph.edges()), dtype=jnp.int32)
        self.n_sites = graph.n_nodes
        if not len(self.edges):
            raise ValueError("Hubbard moves need at least one edge.")

    def transition(self, sampler, machine, parameters, state, key, σ):
        if σ.shape[1] != 2 * self.n_sites:
            raise ValueError("Expected two spin blocks on the same lattice.")
        edge_key, kind_key = jax.random.split(key)
        edges = self.edges[jax.random.randint(edge_key, (len(σ),), 0, len(self.edges))]
        # 0 or 1: a single species; 2 or 3: exchange the whole site.
        kinds = jax.random.randint(kind_key, (len(σ),), 0, 4)

        def swap(x, edge, kind):
            spin = jnp.arange(2)
            i, j = edge[:, None] + spin * self.n_sites
            active = (kind >= 2) | (spin == kind)
            src = jnp.where(active, j, i)
            dst = jnp.where(active, i, j)
            return x.at[i].set(x[src]).at[j].set(x[dst])

        return jax.vmap(swap)(σ, edges, kinds), None


class ReplicaRule(nk.sampler.MetropolisRule):
    """Lift a symmetric permutation/flip proposal to one or both replicas.

    The same random permutation must apply to either configuration for joint
    moves. Use only state-independent involutions (as below), not a generic
    state-dependent proposal. Diagonal starts allow sampling K close to I.
    """

    move: nk.sampler.MetropolisRule

    def __init__(self, move):
        if not isinstance(
            move, (HubbardRule, UniformExchangeRule, nk.sampler.rules.LocalRule)
        ):
            raise TypeError(
                "ReplicaRule supports Hubbard, spin exchange or Ising flips."
            )
        self.move = move

    def random_state(self, sampler, machine, params, sampler_state, key):
        x = sampler.hilbert.physical.random_state(
            key, size=sampler.n_batches, dtype=sampler.dtype
        )
        return jnp.concatenate((x, x), axis=-1)

    def transition(self, sampler, machine, parameters, state, key, σ):
        proposal_key, copy_key = jax.random.split(key)
        x, y = jnp.split(σ, 2, axis=-1)

        # vmap broadcasts the random proposal, not two independent draws.
        def propose(z):
            if isinstance(self.move, nk.sampler.rules.LocalRule):
                i = jax.random.randint(proposal_key, (len(z),), 0, z.shape[1])
                return z.at[jnp.arange(len(z)), i].multiply(-1)
            return self.move.transition(
                sampler, machine, parameters, state, proposal_key, z
            )[0]

        xp, yp = jax.vmap(propose)(jnp.stack((x, y)))
        copy = jax.random.randint(copy_key, (len(x), 1), 0, 4)
        return jnp.concatenate(
            (jnp.where(copy == 0, x, xp), jnp.where(copy == 1, y, yp)), axis=-1
        ), None


def renyi_samplers(hilbert, graph, *, n_chains=16, sweep_size=None):
    """Return (Q, P), in get_sampler_mixed order, for a model returning log ρ̃."""
    if (
        isinstance(hilbert, nk.hilbert.SpinOrbitalFermions)
        and hilbert.size == 2 * graph.n_nodes
    ):
        if hilbert.n_fermions_per_spin is None or None in hilbert.n_fermions_per_spin:
            raise ValueError(
                "Hubbard sampling requires fixed particle numbers per spin."
            )
        move = HubbardRule(graph)
    elif (
        isinstance(hilbert, nk.hilbert.Spin)
        and hilbert.size == graph.n_nodes
        and hilbert.local_size == 2
    ):
        move = (
            UniformExchangeRule(graph=graph)
            if hilbert.constrained
            else nk.sampler.rules.LocalRule()
        )
    else:
        raise ValueError("Expected spin-1/2 or spinful fermions on the supplied graph.")
    kw = dict(n_chains=n_chains, sweep_size=sweep_size)
    q = nk.sampler.MetropolisSampler(
        nk.hilbert.DoubledHilbert(hilbert), rule=ReplicaRule(move), machine_pow=2, **kw
    )
    p = nk.sampler.MetropolisSampler(hilbert, rule=move, machine_pow=1, **kw)
    return q, p
