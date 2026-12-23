"""Symmetric proposals for NetKet's log-amplitude samplers (no private APIs)."""

import jax
import jax.numpy as jnp
import netket as nk


class UniformExchangeRule(nk.sampler.MetropolisRule):
    """Use all edges, including equal spins, so a joint swap is an involution."""

    edges: jax.Array
    involution = True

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
    involution = True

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


class FlipRule(nk.sampler.MetropolisRule):
    """Reflect the local state of one uniformly chosen site: a spin flip for spin 1/2.

    With d local states the map is k -> c - k mod d for a random c in 1, ..., d - 1.
    Every such map is an involution, and together they connect all local states.
    """

    involution = True

    def transition(self, sampler, machine, parameters, state, key, σ):
        hilbert = sampler.hilbert
        site_key, center_key = jax.random.split(key)
        i = jax.random.randint(site_key, (len(σ),), 0, σ.shape[1])
        center = jax.random.randint(center_key, (len(σ),), 1, hilbert.local_size)
        rows = jnp.arange(len(σ))
        k = hilbert.states_to_local_indices(σ)[rows, i]
        states = jnp.asarray(hilbert.local_states, dtype=σ.dtype)
        return σ.at[rows, i].set(states[(center - k) % hilbert.local_size]), None


class _Physical:
    """The sampler of the replicas as seen by a rule that acts on one of them."""

    def __init__(self, sampler, hilbert):
        self._sampler, self.hilbert = sampler, hilbert

    def __getattr__(self, name):
        return getattr(self._sampler, name)


class ReplicaRule(nk.sampler.MetropolisRule):
    """Lift moves of one configuration to ``replicas`` configurations.

    ``move`` changes one uniformly chosen replica. It may be any NetKet rule,
    including state-dependent ones: its Hastings correction is passed on.
    ``shared`` applies the same random map to every replica, which keeps chains
    mobile when the kernel is close to diagonal. A shared map must be an
    involution chosen independently of the configurations; a rule declares this
    with the class attribute ``involution = True``. By default ``move`` is
    shared if it qualifies, NetKet's ``LocalRule`` is paired with
    :class:`FlipRule`, and otherwise there are no shared moves.
    Chains start with equal replicas, where a density kernel is positive.
    """

    move: nk.sampler.MetropolisRule
    shared: nk.sampler.MetropolisRule | None
    replicas: int = nk.utils.struct.field(pytree_node=False)
    p_shared: float = nk.utils.struct.field(pytree_node=False)

    def __init__(self, move, *, shared=None, replicas=2, p_shared=0.5):
        if isinstance(move, nk.sampler.rules.LocalRule) and shared is None:
            shared = FlipRule()
        if shared is None and getattr(move, "involution", False):
            shared = move
        if shared is not None and not getattr(shared, "involution", False):
            raise TypeError(
                f"{type(shared).__name__} is not declared a state-independent "
                "involution, so it cannot move all replicas together."
            )
        if replicas < 2 or not 0 <= p_shared <= 1:
            raise ValueError("Use at least two replicas and a probability p_shared.")
        self.move, self.shared = move, shared
        self.replicas = replicas
        self.p_shared = 0.0 if shared is None else p_shared

    def _physical_space(self, hilbert):
        if isinstance(hilbert, nk.hilbert.DoubledHilbert):
            return hilbert.physical
        # NetKet flattens nested tensor products, so one replica can have several factors.
        factors = hilbert.subspaces[: len(hilbert.subspaces) // self.replicas]
        return factors[0] if len(factors) == 1 else nk.hilbert.TensorHilbert(*factors)

    def _on_parts(self, method, sampler, machine, params, state, *args):
        """Call ``method`` of ``move`` and ``shared``, each with its own rule state."""
        if state.rule_state is None:
            return None
        single = _Physical(sampler, self._physical_space(sampler.hilbert))
        return tuple(
            getattr(rule, method)(
                single, machine, params, state.replace(rule_state=own), *args
            )
            if rule is not None
            else None
            for rule, own in zip((self.move, self.shared), state.rule_state)
        )

    def init_state(self, sampler, machine, params, key):
        single = _Physical(sampler, self._physical_space(sampler.hilbert))
        parts = tuple(
            None if rule is None else rule.init_state(single, machine, params, k)
            for rule, k in zip((self.move, self.shared), jax.random.split(key))
        )
        # None if neither has a state, as in sampler states saved by earlier versions.
        return None if all(part is None for part in parts) else parts

    def reset(self, sampler, machine, params, sampler_state):
        return self._on_parts("reset", sampler, machine, params, sampler_state)

    def update_rule_state(self, sampler, machine, params, sampler_state, accepted):
        return self._on_parts(
            "update_rule_state", sampler, machine, params, sampler_state, accepted
        )

    def random_state(self, sampler, machine, params, sampler_state, key):
        x = self._physical_space(sampler.hilbert).random_state(
            key, size=sampler.n_batches, dtype=sampler.dtype
        )
        return jnp.tile(x, (1, self.replicas))

    def transition(self, sampler, machine, parameters, state, key, σ):
        single = _Physical(sampler, self._physical_space(sampler.hilbert))
        x = σ.reshape(len(σ), self.replicas, -1)
        move_key, shared_key, replica_key, kind_key = jax.random.split(key, 4)
        rows = jnp.arange(len(σ))
        r = jax.random.randint(replica_key, (len(σ),), 0, self.replicas)
        move_state = shared_state = state
        if state is not None and state.rule_state is not None:
            move_state, shared_state = (
                state.replace(rule_state=own) for own in state.rule_state
            )
        one, correction = self.move.transition(
            single, machine, parameters, move_state, move_key, x[rows, r]
        )
        out = x.at[rows, r].set(one)
        if self.shared is not None:
            # vmap broadcasts one random map; it does not draw one per replica.
            every = jax.vmap(
                lambda z: self.shared.transition(
                    single, machine, parameters, shared_state, shared_key, z
                )[0],
                in_axes=1,
                out_axes=1,
            )(x)
            together = jax.random.uniform(kind_key, (len(σ),)) < self.p_shared
            out = jnp.where(together[:, None, None], every, out)
            if correction is not None:
                correction = jnp.where(together, 0, correction)
        return out.reshape(σ.shape), correction


def _check_size(hilbert, graph):
    if hilbert.size != graph.n_nodes:
        raise ValueError(
            f"The graph has {graph.n_nodes} nodes for {hilbert.size} degrees of freedom."
        )


def _default_move(hilbert, graph):
    if isinstance(hilbert, nk.hilbert.SpinOrbitalFermions):
        if hilbert.size == 2 * graph.n_nodes:
            counts = hilbert.n_fermions_per_spin
            if counts is None or None in counts:
                raise ValueError(
                    "Hubbard sampling requires fixed particle numbers per spin."
                )
            return HubbardRule(graph)
        _check_size(hilbert, graph)
        if hilbert.n_fermions is not None:
            return UniformExchangeRule(graph)
        return FlipRule()
    _check_size(hilbert, graph)
    if hilbert.constrained:
        if getattr(hilbert, "local_size", None) != 2:
            raise ValueError(
                "Exchanges do not reach every configuration of a constrained space with "
                "more than two local states. Pass a rule that does."
            )
        return UniformExchangeRule(graph)
    return FlipRule() if hilbert.local_size == 2 else nk.sampler.rules.LocalRule()


def renyi_samplers(
    hilbert,
    graph=None,
    *,
    order=2,
    rule=None,
    shared=None,
    n_chains=16,
    sweep_size=None,
):
    """Return (Q, P) for a model returning log ρ̃(s, s').

    P draws configurations from the diagonal ρ̃(s, s). Q draws the ``order``
    replicas of tr ρ̃ⁿ: pairs with weight |ρ̃(s, s')|² for ``order=2``, and
    closed cycles s₁, …, sₙ with weight |ρ̃(s₁, s₂) ⋯ ρ̃(sₙ, s₁)| above, whose
    machine is :class:`netketx.vqs.mc_mixed_state.cycle.Cycle`. Pass any NetKet ``rule`` for the
    moves, or a ``graph`` to use the standard rule of the Hilbert space.
    """
    if rule is None:
        if graph is None:
            raise ValueError("Pass a graph or a transition rule.")
        rule = _default_move(hilbert, graph)
    kw = dict(n_chains=n_chains, sweep_size=sweep_size)
    lifted = ReplicaRule(rule, shared=shared, replicas=order)
    if order == 2:
        space, power = nk.hilbert.DoubledHilbert(hilbert), 2
    else:
        space, power = nk.hilbert.TensorHilbert(*[hilbert] * order), 1
    q = nk.sampler.MetropolisSampler(space, rule=lifted, machine_pow=power, **kw)
    p = nk.sampler.MetropolisSampler(hilbert, rule=rule, machine_pow=1, **kw)
    return q, p
