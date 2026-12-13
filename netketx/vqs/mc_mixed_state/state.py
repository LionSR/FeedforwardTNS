from flax.core.scope import CollectionFilter
from netket.operator import DiscreteOperator
from netket.stats import Stats
from netket.utils.dispatch import dispatch
from netket.utils.types import PyTree
from netket.vqs import MCMixedState as NetKetMixedState


class MCMixedState(NetKetMixedState):
    """NetKet mixed state with separately chunked Rényi estimators."""

    def __init__(self, sampler, model=None, *, chunk_size_grad=None, chunk_size_entropy=None, **kwargs):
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
            An estimation of the the purity.
        """

        return purity(self, self.chunk_size_entropy)

    # override to use chunks
    def expect_and_grad_operator(self, Ô: DiscreteOperator, mutable: CollectionFilter | None = None) -> tuple[Stats, PyTree]:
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

        return expect_and_forces_operator(self, Ô, self.chunk_size_grad, mutable=mutable)

    # override to use chunks
    def entropy_grad(self, mutable: CollectionFilter | None = None) -> tuple[Stats, PyTree]:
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

        return free_energy_and_grad(self, Ô, beta, self.chunk_size_grad, mutable=mutable)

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

        return finite_energy_and_grad(self, Ô, E, lamda, self.chunk_size_grad, mutable=mutable)

    def __repr__(self):
        return (
            "MCMixedState("
            + f"\n  hilbert = {self.hilbert},"
            + f"\n  sampler = {self.sampler},"
            + f"\n  n_samples = {self.n_samples},"
            + f"\n  n_discard_per_chain = {self.n_discard_per_chain},"
            + f"\n  sampler_state = {self.sampler_state},"
            + f"\n  sampler_diag = {self.sampler_diag},"
            + f"\n  n_samples_diag = {self.n_samples_diag},"
            + f"\n  n_discard_per_chain_diag = {self.n_discard_per_chain_diag},"
            + f"\n  sampler_state_diag = {self.diagonal.sampler_state},"
            + f"\n  n_parameters = {self.n_parameters}),"
            + f"\n  chunk_size = {self.chunk_size}),"
            + f"\n  chunk_size_grad = {self.chunk_size_grad}),"
            + f"\n  chunk_size_entropy = {self.chunk_size_entropy})"
        )


@dispatch.abstract
def purity(vstate: MCMixedState, *args, **kwargs):
    r"""An estimate of the purity
        For a mixed state $\rho$, this is defined as the trace of the density matrix squared

    Returns:
        An estimation of the the purity.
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
