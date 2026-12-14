from copy import copy

from flax import serialization
from flax.core.scope import CollectionFilter
from netket.operator import DiscreteOperator
from netket.stats import Stats
from netket.utils.dispatch import dispatch
from netket.utils.types import PyTree
from netket.vqs import MCMixedState as NetKetMixedState
from netket.vqs.mc.mc_state.state import deserialize_MCState, serialize_MCState


class MCMixedState(NetKetMixedState):
    """NetKet mixed state with separately chunked Rényi estimators."""

    def __init__(
        self,
        sampler,
        model=None,
        *,
        chunk_size_grad=None,
        chunk_size_entropy=None,
        **kwargs,
    ):
        super().__init__(sampler, model, **kwargs)
        self.chunk_size_grad = chunk_size_grad
        self.chunk_size_entropy = chunk_size_entropy

    def entropy(self) -> tuple[Stats, Stats]:
        r"""An estimate of the Renyi-2 entropy.
            For a mixed state $\rho$, this is defined as the negative logarithm of the purity

        Returns:
            An estimation of the Renyi-2 entropy and the purity.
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
        r"""Estimates the gradients of the Renyi-2 entropy

        Returns:
            An estimate of the gradient of the Renyi-2 entropy.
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
    data["chunk_size_grad"] = state.chunk_size_grad
    data["chunk_size_entropy"] = state.chunk_size_entropy
    for stream, saved in ((state, data), (state.diagonal, diagonal)):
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
    restored = deserialize_MCState(target, data)
    restored.chunk_size_grad = data["chunk_size_grad"]
    restored.chunk_size_entropy = data["chunk_size_entropy"]
    # Replay cached draws now: a driver can reset before reading either cache.
    for stream, saved in ((restored, data), (restored.diagonal, data["diagonal"])):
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
    r"""An estimate of the Renyi-2 entropy.
        For a mixed state $\rho$, this is defined as the negative logarithm of the purity

    Returns:
        An estimation of the Renyi-2 entropy and the purity.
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
    r"""Estimates the gradients of the Renyi-2 entropy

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
