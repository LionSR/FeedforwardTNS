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


class MCMixedState(NetKetMixedState):
    """NetKet mixed state with separately chunked Rényi estimators.

    ``order`` selects the Rényi entropy Sₙ = log(tr ρⁿ)/(1 - n) of all entropy and
    free-energy methods. Orders above two need ``sampler_cycle``, the first
    sampler of ``renyi_samplers(..., order=n)``; ``n_samples_cycle`` defaults to
    ``n_samples``. The cycle chains use the ``n_discard_per_chain`` of this state.
    """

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
        self._cycle = None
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
        if getattr(self, "_cycle", None) is not None:
            self._cycle.reset()

    def entropy(self) -> tuple[Stats, Stats]:
        r"""An estimate of the Rényi entropy.
            For order n this is $\log(\mathrm{tr} \rho^n) / (1 - n)$

        Returns:
            An estimate of the entropy and of $\mathrm{tr} \rho^n$ (the purity for n = 2).
        """

        return entropy(self, self.chunk_size_entropy)

    def purity(self) -> Stats:
        r"""An estimate of the purity
            For a mixed state $\rho$, this is defined as the trace of the density matrix squared

        Returns:
            An estimation of the purity.
        """

        return purity(self, self.chunk_size_entropy)

    # override to use chunks
    def expect_and_grad_operator(
        self, Ô: DiscreteOperator, mutable: CollectionFilter | None = None
    ) -> tuple[Stats, PyTree]:
        r"""Estimates the quantum expectation value and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the quantum expectation value <O>.
        """
        if mutable is None:
            mutable = self.mutable

        return expect_and_grad_operator(self, Ô, self.chunk_size_grad, mutable=mutable)

    # override to use chunks
    def expect_and_forces_operator(
        self,
        Ô: DiscreteOperator,
        mutable: CollectionFilter | None = None,
    ) -> tuple[Stats, PyTree]:
        r"""Estimates the quantum expectation value and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the quantum expectation value <O>.
        """
        if mutable is None:
            mutable = self.mutable

        return expect_and_forces_operator(
            self, Ô, self.chunk_size_grad, mutable=mutable
        )

    # override to use chunks
    def entropy_grad(self, mutable: CollectionFilter | None = None) -> PyTree:
        r"""Estimates the gradients of the Rényi entropy

        Returns:
            An estimate of the gradient of the Rényi entropy.
        """
        if mutable is None:
            mutable = self.mutable

        return entropy_grad(self, self.chunk_size, mutable=mutable)

    # override to use chunks
    def free_energy_and_grad(
        self,
        Ô: DiscreteOperator,
        beta: float | int,
        mutable: CollectionFilter | None = None,
    ) -> tuple[Stats, PyTree]:
        r"""Estimates the free energy and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the free energy.
        """
        if mutable is None:
            mutable = self.mutable

        return free_energy_and_grad(
            self, Ô, beta, self.chunk_size_grad, mutable=mutable
        )

    # override to use chunks
    def finite_energy_and_grad(
        self,
        Ô: DiscreteOperator,
        E: float | int,
        lamda: float | int,
        mutable: CollectionFilter | None = None,
    ) -> tuple[Stats, PyTree]:
        r"""Estimates the finite energy and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the finite  energy.
        """
        if mutable is None:
            mutable = self.mutable

        return finite_energy_and_grad(
            self, Ô, E, lamda, self.chunk_size_grad, mutable=mutable
        )

    def __repr__(self):
        base = super().__repr__().removesuffix(")")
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
    if getattr(state, "_cycle", None) is not None:  # MCMixedStateRho has none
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
def purity(vstate: MCMixedState, *args, **kwargs):
    r"""An estimate of the purity
        For a mixed state $\rho$, this is defined as the trace of the density matrix squared

    Returns:
        An estimation of the purity.
    """


@dispatch.abstract
def entropy(vstate: MCMixedState, *args, **kwargs):
    r"""An estimate of the Rényi entropy.
        For order n this is $\log(\mathrm{tr} \rho^n) / (1 - n)$

    Returns:
        An estimate of the entropy and of $\mathrm{tr} \rho^n$ (the purity for n = 2).
    """


@dispatch.abstract
def expect_and_forces_operator(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the quantum expectation value and corresponding force vector for a given operator O.

    See `VariationalState.expect_and_forces` docstring for more information.

    Additional Information:
        To implement `vstate.expect` for a custom operator, implement
        the multiple-dispatch (plum-dispatc) based method according to the signature below.

        .. code:

            @nk.vqs.expect_and_forces.register
            expect_and_forces(vstate : VStateType, operator: OperatorType,
                              use_covariance : bool/Literal[True]/Literal[False], * mutable)
                return ...
    """


@dispatch.abstract
def expect_and_grad_operator(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the quantum expectation value and corresponding gradient vector for a given operator O.

    See `VariationalState.expect_and_grad_operator` docstring for more information.
    """


@dispatch.abstract
def entropy_grad(vstate: MCMixedState, *args, mutable: CollectionFilter, **kwargs):
    r"""Estimates the gradients of the Rényi entropy

    See `VariationalState.entropy_grad` docstring for more information.
    """


@dispatch.abstract
def free_energy_and_grad(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    beta: float | int,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the free energy and its gradient for a given operator O.

    See `VariationalState.free_energy_and_grad` docstring for more information.
    """


@dispatch.abstract
def finite_energy_and_grad(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    E: float | int,
    lamda: float | int,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the finite energy and its gradient for a given operator O.

    See `VariationalState.finite_energy_and_grad` docstring for more information.
    """
