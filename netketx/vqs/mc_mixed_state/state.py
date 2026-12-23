from copy import copy

import jax
from flax import serialization
from flax.core.scope import CollectionFilter
from netket.jax import PRNGKey
from netket.operator import DiscreteOperator
from netket.stats import Stats
from netket.utils.dispatch import dispatch
from netket.utils.types import PyTree
from netket.vqs import MCMixedState as NetKetMixedState
from netket.vqs import MCState
from netket.vqs.mc.mc_state.state import deserialize_MCState, serialize_MCState

from .cycle import Cycle
from .free_energy_grad import estimate, to_grad


class MCMixedState(NetKetMixedState):
    """NetKet mixed state with separately chunked Rényi estimators.

    ``order`` selects the Rényi entropy Sₙ = log(tr ρⁿ)/(1 - n) of all entropy and
    free-energy methods. Orders above two need ``sampler_cycle``, the first
    sampler of ``renyi_samplers(..., order=n)``; ``n_samples_cycle`` defaults to
    ``n_samples``. The cycle chains use the ``n_discard_per_chain`` of this state.

    The methods with an operator return the statistics of its expectation value and
    a derivative with respect to the parameters. Give ``mutable`` to override the
    collections that the state lets its model update.
    """

    raw = False
    """Whether the model returns ρ̃(s, s') itself instead of its logarithm."""
    _cycle = None

    def __init__(
        self,
        sampler,
        model=None,
        *,
        chunk_size_grad=None,
        chunk_size_entropy=None,
        order=2,
        sampler_cycle=None,
        n_samples_cycle=None,
        **kwargs,
    ):
        if order < 2 or (order > 2) != (sampler_cycle is not None):
            raise ValueError("Pass sampler_cycle for a Rényi order above two only.")
        super().__init__(sampler, model, **kwargs)
        self.order = order
        if order > 2:
            seed = kwargs.get("sampler_seed", kwargs.get("seed"))
            self._cycle = MCState(
                sampler_cycle,
                Cycle(self.model, order),
                variables=self.variables,
                n_samples=n_samples_cycle or self.n_samples,
                sampler_seed=(
                    None if seed is None else jax.random.fold_in(PRNGKey(seed), order)
                ),
            )
        self.chunk_size_grad = chunk_size_grad
        self.chunk_size_entropy = chunk_size_entropy

    @property
    def cycle(self):
        """Monte Carlo state of the replicas of tr ρⁿ at the current parameters."""
        if self._cycle is None:
            raise ValueError("Order two samples the doubled state itself.")
        # Setting the variables drops the samples, so do it only after a change.
        new, old = map(jax.tree.leaves, (self.variables, self._cycle.variables))
        if any(x is not y for x, y in zip(new, old, strict=True)):
            self._cycle.variables = self.variables
        self._cycle.n_discard_per_chain = self.n_discard_per_chain
        return self._cycle

    def reset(self):
        super().reset()
        if self._cycle is not None:
            self._cycle.reset()

    def entropy(self) -> tuple[Stats, Stats]:
        """The Rényi entropy Sₙ in nats and tr ρⁿ, for the order n of this state."""
        return entropy(self, self.chunk_size_entropy)

    def purity(self) -> Stats:
        """tr ρ², for any order of this state."""
        return purity(self, self.chunk_size_entropy)

    def expect_and_forces_operator(
        self, Ô: DiscreteOperator, mutable: CollectionFilter | None = None
    ) -> tuple[Stats, PyTree]:
        """E = tr(ρ Ô) and its complex force, which contains both sides of ρ."""
        return estimate(self, Ô, mutable, entropy=False)

    def expect_and_grad_operator(
        self, Ô: DiscreteOperator, mutable: CollectionFilter | None = None
    ) -> tuple[Stats, PyTree]:
        """E = tr(ρ Ô) and its gradient."""
        energy, force = self.expect_and_forces_operator(Ô, mutable)
        return energy, to_grad(force, self.parameters)

    def entropy_grad(self, mutable: CollectionFilter | None = None) -> PyTree:
        """The gradient of -Sₙ, the loss of a maximization of the entropy."""
        return estimate(self, None, mutable, entropy=True)[1]

    def free_energy_and_grad(
        self,
        Ô: DiscreteOperator,
        beta: float | int,
        mutable: CollectionFilter | None = None,
    ) -> tuple[Stats, PyTree]:
        """E = tr(ρ Ô) and the gradient of beta * E - Sₙ."""
        return estimate(self, Ô, mutable, entropy=True, beta=beta)

    def finite_energy_and_grad(
        self,
        Ô: DiscreteOperator,
        E: float | int,
        lamda: float | int,
        mutable: CollectionFilter | None = None,
    ) -> tuple[Stats, PyTree]:
        """tr(ρ Ô) and the gradient of lamda² (tr(ρ Ô) - E)² / 2 - Sₙ."""
        return estimate(self, Ô, mutable, entropy=True, beta=lamda**2, target=E)

    def __repr__(self):
        base = super().__repr__().removesuffix(")")
        base = base.replace("MCMixedState", type(self).__name__, 1)
        return (
            f"{base},\n  chunk_size = {self.chunk_size},"
            f"\n  chunk_size_grad = {self.chunk_size_grad},"
            f"\n  chunk_size_entropy = {self.chunk_size_entropy})"
        )


def _serialize_mixed(state):
    # MCState saves the pre-draw sampler only for a cached batch. NetKet's
    # mixed serializer always saves pre-draw Q, even after a parameter update.
    data = serialize_MCState(state)
    diagonal = serialization.to_state_dict(state.diagonal)
    del diagonal["variables"]  # P and Q share the model.
    data["diagonal"] = diagonal
    streams = [(state, data), (state.diagonal, diagonal)]
    if state._cycle is not None:
        data["cycle"] = serialization.to_state_dict(state.cycle)
        del data["cycle"]["variables"]
        streams.append((state.cycle, data["cycle"]))
    data["chunk_size_grad"] = state.chunk_size_grad
    data["chunk_size_entropy"] = state.chunk_size_entropy
    for stream, saved in streams:
        saved["cached_length"] = (
            0 if stream._samples is None else stream._samples.shape[1]
        )
    return data


def _deserialize_mixed(state, data):
    # Detach P first: restoring Q resets both caches and assigns both models.
    target = copy(state)
    target._diagonal = serialization.from_state_dict(
        state.diagonal, {**data["diagonal"], "variables": data["variables"]}
    )
    cycle = data.get("cycle")
    target._cycle = None  # The copy must not reset the cycles of the original.
    restored = deserialize_MCState(
        target, {key: value for key, value in data.items() if key != "cycle"}
    )
    streams = [(restored, data), (restored.diagonal, data["diagonal"])]
    if cycle is not None:
        restored._cycle = serialization.from_state_dict(
            state._cycle, {**cycle, "variables": data["variables"]}
        )
        streams.append((restored.cycle, cycle))
    restored.chunk_size_grad = data["chunk_size_grad"]
    restored.chunk_size_entropy = data["chunk_size_entropy"]
    # Replay cached draws now: a driver can reset before reading either cache.
    for stream, saved in streams:
        if saved["cached_length"]:
            stream.sample(chain_length=saved["cached_length"])
    return restored


serialization.register_serialization_state(
    MCMixedState, _serialize_mixed, _deserialize_mixed
)


@dispatch.abstract
def entropy(state: MCMixedState, chunk_size: int | None):
    """Sₙ and tr ρⁿ; log and raw amplitudes have their own estimators."""


@dispatch.abstract
def purity(state: MCMixedState, chunk_size: int | None):
    """tr ρ²; log and raw amplitudes have their own estimators."""
